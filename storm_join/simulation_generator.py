"""The learned generators of the simulation study (storm_join/simulation_plan.md, "Generator arms").

This part holds G0, the maximum-likelihood generator, and the planning shared by every generator arm:

- ``CopulaGenerator``: per storm, u_i = log(f_i + 1e-4) = mu(x_i) + sigma(x_i) (sqrt(rho) z_s + sqrt(1 - rho) e_i),
  with mu and log sigma linear in the 13 storm-weight-standardized C3 linear features and rho = sigmoid(r): 29
  parameters. The log-likelihood is exact (the exchangeable correlation matrix has a closed-form determinant and
  inverse); each storm's joint log-density is divided by its county count and by the number of storms. Samples are
  reparameterized: f = clip(exp(u) - 1e-4, 0, 1), and crews = f N / 1000.
- ``fit_mle``: full-batch L-BFGS, at most 200 iterations with tolerance 1e-9, from the storm-weighted mean and log-SD
  of u, zero slopes and rho = 0.3.
- ``generator_plans``: each generator's expected-loss plan (``expected_loss_dispatch`` on the marginals of S_gen
  joint draws, by the vectorized dispatch) and CVaR90 plan (``mean_cvar_allocation`` plus the tie rule, with its own expected-loss plan as the
  reference), from base normals keyed per storm so that every arm plans on the same draws.

The Gen-DFL arms (G1, G2-s, G2-r, G2-p, G0q) and the Ban-Rudin rule come on Day 4.
"""

import math

import numpy as np
import torch

from . import regression
from .risk_allocation import cvar, mean_cvar_allocation, scenario_losses
from .rolling_evaluation import tie_broken
from .simulation_dispatch import fast_expected_loss_dispatch

FLOOR = 1e-4
S_GEN = 500
ALPHA = 0.9
MAX_ITERATIONS = 200
TOLERANCE = 1e-9
START_RHO = 0.3
DTYPE = torch.float64


def standardize(features, storm_ids):
    """Storm-weighted feature means and SDs (``regression.standardization``) and the standardized features."""
    mean, scale = regression.standardization(features, regression.storm_weights(list(storm_ids)))
    return (features - mean) / scale, (mean, scale)


class StormBatch:
    """Rows grouped by storm, as tensors: standardized features, u = log(f + 1e-4), storm index and weights."""

    def __init__(self, x, storm_ids, fraction=None):
        storms = list(dict.fromkeys(storm_ids))
        position = {storm: index for index, storm in enumerate(storms)}
        self.storms = storms
        self.index = torch.as_tensor(np.array([position[s] for s in storm_ids]), dtype=torch.long)
        self.counts = torch.bincount(self.index, minlength=len(storms)).to(DTYPE)
        self.x1 = torch.as_tensor(np.column_stack([np.ones(len(x)), x]), dtype=DTYPE)
        self.u = None if fraction is None else torch.as_tensor(np.log(np.asarray(fraction) + FLOOR), dtype=DTYPE)

    @property
    def size(self):
        return len(self.storms)


class CopulaGenerator(torch.nn.Module):
    """The 29-parameter log-scale Gaussian with an exchangeable Gaussian copula (see the module docstring)."""

    def __init__(self, features=13):
        super().__init__()
        self.mu = torch.nn.Parameter(torch.zeros(features + 1, dtype=DTYPE))
        self.log_sigma = torch.nn.Parameter(torch.zeros(features + 1, dtype=DTYPE))
        self.r = torch.nn.Parameter(torch.tensor(math.log(START_RHO / (1 - START_RHO)), dtype=DTYPE))

    @property
    def rho(self):
        return torch.sigmoid(self.r)

    def location_scale(self, x1):
        return x1 @ self.mu, torch.exp(x1 @ self.log_sigma)

    def storm_log_density(self, batch):
        """Each storm's joint log-density of u (exact)."""
        mu, sigma = self.location_scale(batch.x1)
        rho = self.rho
        z = (batch.u - mu) / sigma
        n = batch.counts
        s1 = torch.zeros(batch.size, dtype=DTYPE).index_add(0, batch.index, z)
        s2 = torch.zeros(batch.size, dtype=DTYPE).index_add(0, batch.index, z * z)
        log_sigma = torch.zeros(batch.size, dtype=DTYPE).index_add(0, batch.index, torch.log(sigma))
        c = rho / (1 + (n - 1) * rho)
        quadratic = (s2 - c * s1 ** 2) / (1 - rho)
        log_det = (n - 1) * torch.log(1 - rho) + torch.log(1 + (n - 1) * rho)
        return -0.5 * (n * math.log(2 * math.pi) + 2 * log_sigma + log_det + quadratic)

    def nll(self, batch):
        """Minus the storm-weighted log-likelihood: each storm's log-density over its county count and the number
        of storms."""
        return -(self.storm_log_density(batch) / (batch.counts * batch.size)).sum()

    def sample_fractions(self, x1, storm_normal, county_normal):
        """Reparameterized fractions out for one roster: (S, counties) from z_s (S,) and e_i (S, counties)."""
        mu, sigma = self.location_scale(x1)
        rho = self.rho
        u = mu + sigma * (torch.sqrt(rho) * storm_normal[:, None] + torch.sqrt(1 - rho) * county_normal)
        return torch.clamp(torch.exp(u) - FLOOR, 0.0, 1.0)

    def start_from(self, batch):
        """The storm-weighted mean and log-SD of u, zero slopes and rho = 0.3."""
        weights = 1.0 / (batch.counts[batch.index] * batch.size)
        level = float(weights @ batch.u)
        spread = math.sqrt(float(weights @ (batch.u - level) ** 2))
        with torch.no_grad():
            self.mu.zero_()
            self.log_sigma.zero_()
            self.mu[0] = level
            self.log_sigma[0] = math.log(max(spread, 1e-6))
            self.r.fill_(math.log(START_RHO / (1 - START_RHO)))
        return self

    def to_dict(self):
        return {"mu": self.mu.detach().tolist(), "log_sigma": self.log_sigma.detach().tolist(), "r": float(self.r.detach())}


def fit_mle(batch, model=None):
    """Full-batch L-BFGS (strong Wolfe line search), at most 200 iterations with tolerance 1e-9."""
    model = (model or CopulaGenerator(batch.x1.shape[1] - 1)).start_from(batch)
    optimizer = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=MAX_ITERATIONS, tolerance_grad=TOLERANCE,
                                  tolerance_change=TOLERANCE, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = model.nll(batch)
        loss.backward()
        return loss

    optimizer.step(closure)
    state = optimizer.state[optimizer._params[0]]
    return model, {"nll": float(model.nll(batch).detach()), "iterations": int(state.get("n_iter", 0))}


def storm_normals(rng, size, counties):
    """Base normals of one roster for generator sampling (stream 6): z_s (size,) and e_i (size, counties)."""
    return rng.standard_normal(size), rng.standard_normal((size, counties))


def sampled_crews(model, x1, customers, normals, customers_per_crew):
    with torch.no_grad():
        fractions = model.sample_fractions(x1, torch.as_tensor(normals[0], dtype=DTYPE),
                                           torch.as_tensor(normals[1], dtype=DTYPE)).numpy()
    return fractions * customers[None, :] / customers_per_crew


def storm_plans(demand, budget, setting, cvar_plan=True):
    """A generator's expected-loss plan and (optionally) its tie-broken CVaR90 plan from joint draws in crews."""
    mass = np.full(len(demand), 1.0 / len(demand))
    expected = fast_expected_loss_dispatch([(demand[:, c], mass) for c in range(demand.shape[1])], budget=budget,
                                           shortage=setting.shortage, idle=setting.idle)
    if not cvar_plan:
        return expected, None, None
    result = mean_cvar_allocation(demand, mass, budget, ALPHA, 1.0, setting.shortage, setting.idle)
    value = cvar(scenario_losses(expected, demand, setting.shortage, setting.idle), mass, ALPHA)
    ties = []
    return expected, np.asarray(tie_broken(result, expected, value, ties), dtype=float), {
        "tied": bool(ties[0]), "seconds": float(result.seconds), "status": result.status}


def fit_g0(block):
    """G0: the family fitted by maximum likelihood on all of a captured block's fitting storms (C3 linear design,
    storm-weighted standardization over the fitting rows)."""
    x, standardization = standardize(block.linear.fit_x, block.fit_storms)
    batch = StormBatch(x, list(block.fit_storms), block.fit_fraction)
    model, info = fit_mle(batch, CopulaGenerator(x.shape[1]))
    return model, standardization, info


def generator_plans(model, standardization, block, budgets, setting, normals_of, cvar_plan=True):
    """Expected-loss and CVaR90 plans for every query roster of a block, aligned with ``block.rows``.

    ``normals_of(storm_id, counties)`` returns that storm's base normals (stream 6, S_GEN draws), the same for every
    arm and setting.
    """
    from .baselines import storm_slices

    mean, scale = standardization
    x1 = np.column_stack([np.ones(len(block.linear.query_x)), (block.linear.query_x - mean) / scale])
    expected = np.zeros(len(block.customers))
    risky = np.zeros(len(block.customers)) if cvar_plan else None
    details = []
    for rows, budget in zip(storm_slices(block.sizes), budgets, strict=True):
        storm_id = block.rows[rows.start]["storm_id"]
        normals = normals_of(storm_id, rows.stop - rows.start)
        demand = sampled_crews(model, torch.as_tensor(x1[rows], dtype=DTYPE), block.customers[rows], normals,
                               setting.customers_per_crew)
        plan, risk_plan, info = storm_plans(demand, float(budget), setting, cvar_plan)
        expected[rows] = plan
        if cvar_plan:
            risky[rows] = risk_plan
        details.append({"storm_id": storm_id, **(info or {})})
    return expected, risky, details
