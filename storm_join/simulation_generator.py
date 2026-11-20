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

The Day-4 part holds the fixed-layout arms (the plan's Arms, Ban-Rudin arms and "G2-s at the 25% fleet"):

- ``common_quantile_plan``: the differentiable expected-loss layer. Each storm's samples are sorted once; the plan
  gives every county the sample of one common sorted position (linear in between), found by bisection on the sorted
  array, with the implicit-function correction that keeps sum(y) = fleet in the gradient. It stops where
  ``expected_loss_dispatch`` stops (each county's ceil(0.8 S)-th smallest sample), returns the zero plan at fleet 0
  and the dispatch's proportional plan below the sum of the counties' smallest samples, so it is the dispatch's plan
  at every fleet.
- ``contrastive_cvar_loss`` (G2-s, the official code's max over the pool of CVaR(target) - CVaR(plan)) and
  ``regret_tail_loss`` (G2-r, the paper's printed form, sign corrected and averaged over negative plans), with CVaR
  the mean of the worst 20 of 200 reparameterized sample losses (torch.topk).
- ``out_of_season_fleets``: training-storm fleets from 11-feature Ridge forecasts fitted on the other fitting
  seasons at the run's alpha; ``training_split``: the fixed random 80/20 split of the fitting storms.
- ``finetune_contrastive`` (G2-s, G2-r, G2-p) and ``finetune_task_loss`` (G1): Adam at lr 0.01, full batch,
  beta * decision term + NLL, holdout every 5 steps with patience 5, best iterate kept; ``fit_mle_on_draws`` (G0q).
- ``quantile_fleet_plans``: the fleet-consistent Ban-Rudin rule.
- ``gradient_probe``: G2-s's and G2-r's per-storm gradient norms at initialization (and G2-s's at alpha = 1).
- ``ArmContext`` and ``fixed_layout_arms``: the entry point the harness calls per (block, setting).
"""

import copy
import math
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from . import regression
from .allocation_backtest import CUSTOMERS_PER_CREW, group_rosters, ridge_fraction_forecast
from .baselines import QUANTILE_ALPHAS, fleet_budgets, quantile_fraction_forecast, select_quantile_alpha, storm_slices
from .joint_scenarios import storm_scenarios
from .regression import Design, capped_excess, exclusion_reason, exposure_array, fraction_out, modeling_arrays
from .risk_allocation import cvar, mean_cvar_allocation, scenario_losses
from .rolling_evaluation import all_settings, tie_broken
from .simulation_dispatch import fast_expected_loss_dispatch
from .simulation_mechanism import GENERATOR as GENERATOR_STREAM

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


# ---------------------------------------------------------------------------------------------------------------
# Day 4: the fixed-layout arms (G0-80, G2-s, G2-r, G1, G0q, G2-p), quantile_fleet and the gradient probe
# ---------------------------------------------------------------------------------------------------------------

TRAINING_SAMPLES = 200  # reparameterized samples per storm and step (Gen-DFL's 200)
TRAINING_SHARE = 0.8  # the fixed random share of the fitting storms (whole storms) the decision-focused arms train on
LEARNING_RATE = 0.01
CONTRASTIVE_STEPS = 60  # G2-s, G2-r and G2-p
TASK_STEPS = 150  # G1
EVALUATE_EVERY = 5
PATIENCE = 5
GAMMA = 1.0
TRUE_FIT_DRAWS = 100  # G0q: true-law draws per fitting storm
TRUE_TARGET_DRAWS = 1000  # G2-p: true-law draws behind each target and reference plan
QUANTILE_LEVELS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
POOL_TOLERANCE = 1e-7  # pool plans within this (times max(1, fleet)) of one another count as one plan
FIXED_FLEETS = ("primary", "fleet_50pct", "fleet_100pct")
ARM_PLANS = {
    "g0_80": ("gen_mle80_el", "gen_mle80_cvar_90"),
    "g2s": ("gendfl_scen_el", "gendfl_scen_cvar_90"),
    "g2r": ("gendfl_regret_el", "gendfl_regret_cvar_90"),
    "g1": ("gen_task_el", "gen_task_cvar_90"),
    "g0q": ("gen_mleq_el", "gen_mleq_cvar_90"),
    "g2p": ("gendfl_true_el", "gendfl_true_cvar_90"),
    "quantile_fleet": ("quantile_fleet",),
}
# The fleets (pipeline setting names) each arm runs at in the fixed layout. G2-s adds "primary" (the 25% fleet) only
# when the pilot's probe passes; the perfect-proxy pair runs in cells B0, TC and F+ only (the harness picks the arms).
ARM_FLEETS = {
    "g0_80": FIXED_FLEETS, "g2s": ("fleet_50pct", "fleet_100pct"), "g2r": FIXED_FLEETS, "g1": FIXED_FLEETS,
    "g0q": ("fleet_50pct", "fleet_100pct"), "g2p": ("fleet_50pct", "fleet_100pct"), "quantile_fleet": FIXED_FLEETS,
}
SEED_CODES = {"contrastive": 1, "task": 2}  # G2-s, G2-r and G2-p share their sampling draws at a fleet; G1 has its own


def derive_seed(seed, *key):
    """A 63-bit seed for one fit's torch generator: SeedSequence(seed, spawn_key=key)."""
    state = np.random.SeedSequence(int(seed), spawn_key=tuple(int(part) for part in key)).generate_state(1, np.uint64)
    return int(state[0] >> np.uint64(1))


def tail_count(size, alpha=ALPHA):
    """The samples in the upper tail at level alpha: ceil((1 - alpha) S), at least one (20 of 200 at 0.9)."""
    return max(1, math.ceil((1 - alpha) * size - 1e-9))


# --- The differentiable expected-loss layer (G1) ----------------------------------------------------------------

def dispatch_stop(size, shortage=4.0, idle=1.0):
    """The 0-based sorted position where ``expected_loss_dispatch`` stops on ``size`` equally weighted samples: the
    last j whose segment slope round(-shortage + (shortage + idle) j / size, 12) is negative, which is each county's
    ceil(0.8 size)-th smallest sample at 4:1 (-1 if no segment has a negative slope)."""
    slopes = np.round(-shortage + (shortage + idle) * np.arange(size) / size, 12)
    negative = np.flatnonzero(slopes < 0)
    return int(negative[-1]) if len(negative) else -1


def common_quantile_plan(samples, fleet, shortage=4.0, idle=1.0):
    """The separable expected-loss plan for an (S, n) tensor of equally weighted joint samples, differentiable in them.

    With equal weights, ``expected_loss_dispatch`` fills each county's segments between consecutive sorted samples in
    order of slope, and the k-th segments of all counties share one slope, so its plan gives every county the sample
    at one common sorted position, interpolated linearly inside the segment that exhausts the fleet (proportional
    sharing). Each county's samples are sorted once; the sums of the sorted rows over counties are nondecreasing, so
    the position is found by bisection on that array (``searchsorted``). The plan stops where the dispatch stops
    (``dispatch_stop``) and holds the rest of the fleet back. At fleet 0 it is the zero plan, and below the sum of the
    counties' smallest samples it is the dispatch's plan, those minima scaled to the fleet. In the binding segment the
    value is d_lower + share (d_upper - d_lower), and the implicit-function correction (fleet - sum value) w, with
    w = (d_upper - d_lower) / sum (d_upper - d_lower) held fixed, is zero in value and makes the gradient respect
    sum(y) = fleet. Gradients reach the samples through torch.sort.
    """
    samples = torch.as_tensor(samples, dtype=DTYPE)
    fleet = float(fleet)
    stop = dispatch_stop(samples.shape[0], shortage, idle)
    if fleet <= 0 or stop < 0:
        return samples[0] * 0.0
    ordered = torch.sort(samples, dim=0).values
    totals = ordered.detach().sum(dim=1).numpy()
    if fleet >= totals[stop]:
        return ordered[stop]
    if fleet <= totals[0]:
        return ordered[0] * (fleet / ordered[0].sum())
    upper = int(np.searchsorted(totals[:stop + 1], fleet, side="left"))
    lower = upper - 1
    step = ordered[upper] - ordered[lower]
    share = (fleet - totals[lower]) / (totals[upper] - totals[lower])
    value = ordered[lower] + share * step
    weight = step.detach() / step.detach().sum()
    return value + (fleet - value.sum()) * weight


# --- Gen-DFL's surrogates (G2-s, G2-r) ---------------------------------------------------------------------------

def plan_losses(plans, demand, shortage=4.0, idle=1.0):
    """Storm losses of P plans (P, n) on S demand samples (S, n), as a (P, S) tensor."""
    gap = demand.unsqueeze(0) - plans.unsqueeze(1)
    return (shortage * torch.clamp(gap, min=0) + idle * torch.clamp(-gap, min=0)).sum(dim=-1)


def tail_mean(values, tail):
    """The mean of the ``tail`` largest values along the last axis (torch.topk): CVaR at tail fraction tail / S."""
    return torch.topk(values, tail, dim=-1).values.mean(dim=-1)


def contrastive_cvar_loss(target, pool, demand, tail=None, shortage=4.0, idle=1.0):
    """G2-s, the official code's self-contrastive loss (contrastiveMAP, reimplemented): the maximum over pool plans y
    of CVaR(target) - CVaR(y), with CVaR the mean of the worst ``tail`` sample losses (20 of 200 by default, Gen-DFL's
    alpha = 0.1). The target always counts as a pool member, so the loss is never negative and is zero when the
    target is the best pool plan. Gradients reach ``demand`` only through the losses and torch.topk, and only through
    one maximizing plan, the first (the target itself when it attains the maximum), as torch.max along a dimension
    routes them in the official code: a full reduction would split them evenly among exact ties and leave round-off
    where the loss is flat."""
    target = torch.as_tensor(target, dtype=DTYPE)
    pool = torch.as_tensor(pool, dtype=DTYPE).reshape(-1, target.shape[0])
    tail = tail or tail_count(demand.shape[0])
    values = tail_mean(plan_losses(torch.vstack([target[None, :], pool]), demand, shortage, idle), tail)
    differences = values[0] - values
    return differences[int(torch.argmax(differences.detach()))]


def regret_tail_loss(target, negatives, demand, tail=None, shortage=4.0, idle=1.0):
    """G2-r, the paper's printed surrogate with the sign that favors the target and the sum over negative plans
    divided by their number: the mean over ``negatives`` (plans other than the target) of the mean of the worst
    ``tail`` per-sample differences L(target, d) - L(y, d). It has no floor; with no negative plan it is zero."""
    target = torch.as_tensor(target, dtype=DTYPE)
    negatives = torch.as_tensor(negatives, dtype=DTYPE).reshape(-1, target.shape[0])
    if not len(negatives):
        return demand.sum() * 0.0
    tail = tail or tail_count(demand.shape[0])
    losses = plan_losses(torch.vstack([target[None, :], negatives]), demand, shortage, idle)
    return tail_mean(losses[:1] - losses[1:], tail).mean()


# --- Training-storm fleets and the 80/20 split ---------------------------------------------------------------------

def ridge_parameters(ridge_alpha):
    """The Ridge parameters from a selection ({'alpha': a}) or a bare alpha."""
    return dict(ridge_alpha) if isinstance(ridge_alpha, dict) else {"alpha": float(ridge_alpha)}


def out_of_season_forecasts(rows, fitting_seasons, ridge_alpha, customers_per_crew=CUSTOMERS_PER_CREW):
    """Per fitting season: its storms (``group_rosters`` order), their roster sizes and the forecast crews of their
    full rosters (rows storm by storm), from the 11-feature Ridge refitted at ``ridge_alpha`` on the other fitting
    seasons' eligible rows with fresh storm weights (``regression.modeling_arrays``)."""
    parameters = ridge_parameters(ridge_alpha)
    seasons = sorted({int(season) for season in fitting_seasons})
    eligible = [row for row in rows if exclusion_reason(row) is None]
    forecasts = {}
    for season in seasons:
        rosters = group_rosters(rows, [season])
        if not rosters:
            continue
        fit_rows = [row for row in eligible if int(row["season"]) in seasons and int(row["season"]) != season]
        if not fit_rows:
            raise ValueError(f"No eligible rows outside season {season} to forecast its storms from")
        query_rows = [row for counties in rosters.values() for row in counties]
        fit_x, customers_out, weights = modeling_arrays(fit_rows)
        fraction = fraction_out(customers_out, exposure_array(fit_rows))
        forecast, _ = ridge_fraction_forecast(fit_x, fraction, weights, None, Design().matrix(query_rows), parameters)
        forecasts[season] = (list(rosters), [len(counties) for counties in rosters.values()],
                             forecast * exposure_array(query_rows) / customers_per_crew)
    return forecasts


def fleets_from_forecasts(forecasts, fleet_fraction):
    """{storm_id: fleet} from ``out_of_season_forecasts`` by ``baselines.fleet_budgets``."""
    fleets = {}
    for storms, sizes, crews in forecasts.values():
        fleets.update(zip(storms, (float(value) for value in fleet_budgets(crews, sizes, fleet_fraction))))
    return fleets


def out_of_season_fleets(rows, fitting_seasons, ridge_alpha, fleet_fraction, customers_per_crew=CUSTOMERS_PER_CREW):
    """Training-storm fleets (the plan's "Training-storm fleets"): {storm_id: fleet} for every storm of the fitting
    seasons, each the setting's fraction of its full roster's forecast crews from the 11-feature Ridge fitted on the
    other fitting seasons' eligible rows at the run's alpha (``selections[year]['ridge']``). ``rows`` are the table's
    rows; their ``season`` column assigns seasons, and neither ``block.fit_prior`` nor ``forecast_design`` is used."""
    return fleets_from_forecasts(out_of_season_forecasts(rows, fitting_seasons, ridge_alpha, customers_per_crew),
                                 fleet_fraction)


def training_split(storms, rng, share=TRAINING_SHARE):
    """A fixed random ``share`` of the fitting storms (whole storms) for training and the rest for early stopping:
    one permutation of the storms in sorted order from ``rng``, whose first round((1 - share) n) storms (at least one)
    are held out. Returns (training, holdout), each in the given order."""
    storms = list(dict.fromkeys(storms))
    if len(storms) < 2:
        return storms, []
    canonical = sorted(storms)
    order = rng.permutation(len(canonical))
    count = min(len(canonical) - 1, max(1, math.floor((1 - share) * len(canonical) + 0.5)))
    held = {canonical[position] for position in order[:count]}
    return [storm for storm in storms if storm not in held], [storm for storm in storms if storm in held]


@dataclass(frozen=True)
class FittingData:
    """A block's fitting rows (table rows aligned with ``block.fit_*``), each fitting storm's row indices in block
    order, customers served per row and the fitting seasons."""

    rows: list
    storms: tuple
    index: dict
    customers: np.ndarray
    seasons: tuple


def fitting_data(rows, block):
    """The block's fitting rows rebuilt from the table rows: the eligible rows of the seasons before the test season,
    in table order, checked against the block's fitting storms and fractions."""
    season = int(block.rows[0]["season"])
    fit = [row for row in rows if exclusion_reason(row) is None and int(row["season"]) < season]
    if [row["storm_id"] for row in fit] != [str(storm) for storm in block.fit_storms]:
        raise ValueError("The table rows do not reproduce the block's fitting rows")
    customers = exposure_array(fit)
    fraction = fraction_out(np.array([capped_excess(row) for row in fit], dtype=float), customers)
    if not np.allclose(fraction, block.fit_fraction, rtol=0, atol=1e-12):
        raise ValueError("The table rows' fractions out differ from the block's")
    storms = tuple(dict.fromkeys(str(storm) for storm in block.fit_storms))
    index = {storm: np.flatnonzero(block.fit_storms == storm) for storm in storms}
    return FittingData(fit, storms, index, customers, tuple(sorted({int(row["season"]) for row in fit})))


# --- Decision problems and plans on generator samples --------------------------------------------------------------

class Problem:
    """One fitting storm's decision problem at one fleet: its features for a generator (intercept first), crews per
    unit fraction (customers / customers per crew), the fleet B_s and the normalizer of its loss, and either a proxy's
    target and expected-loss plans (the contrastive arms, which keep a pool of plans per fit) or the observed outcome
    in crews (G1)."""

    def __init__(self, storm_id, x1, scale, fleet, normalizer, target=None, reference=None, observed=None):
        self.storm_id, self.x1, self.scale = storm_id, x1, scale
        self.fleet, self.normalizer = float(fleet), float(normalizer)
        self.target = None if target is None else np.asarray(target, dtype=float)
        self.reference = None if reference is None else np.asarray(reference, dtype=float)
        self.observed = None if observed is None else torch.as_tensor(np.asarray(observed, dtype=float), dtype=DTYPE)
        self.target_tensor = None if target is None else torch.as_tensor(self.target, dtype=DTYPE)
        self.pool, self._pool_tensor = [], None

    @property
    def counties(self):
        return int(self.x1.shape[0])

    def crews(self, model, normals):
        """Reparameterized demand samples in crews (S, n) from base normals (z_s, e_i)."""
        return model.sample_fractions(self.x1, *normals) * self.scale

    def reset_pool(self):
        """A fit's starting pool: the target first, then the proxy's expected-loss plan."""
        self.pool, self._pool_tensor = [], None
        self.add(self.target)
        self.add(self.reference)

    def add(self, plan):
        """Add a plan unless the pool already holds it (within POOL_TOLERANCE); the target stays first."""
        plan = np.asarray(plan, dtype=float)
        tolerance = POOL_TOLERANCE * max(1.0, self.fleet)
        if any(np.max(np.abs(plan - other)) <= tolerance for other in self.pool):
            return False
        self.pool.append(plan)
        self._pool_tensor = None
        return True

    @property
    def pool_tensor(self):
        if self._pool_tensor is None:
            self._pool_tensor = torch.as_tensor(np.vstack(self.pool), dtype=DTYPE)
        return self._pool_tensor


def proxy_plans(demand, probabilities, fleet, setting, marginals=None):
    """A proxy's target and reference plans at one fleet, as ``rolling_evaluation.Season.cvar_plan`` builds them: the
    CVaR90 plan (``mean_cvar_allocation`` at risk weight 1) passed through ``tie_broken`` against the proxy's
    expected-loss plan (the dispatch on ``marginals``, the scenarios' collapsed marginals for the scenario proxy). Also
    returns the proxy's expected total demand and the tie flag and LP seconds. A zero fleet gives zero plans."""
    demand = np.asarray(demand, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    expected_total = float(probabilities @ demand.sum(axis=1))
    if fleet <= 0:
        zero = np.zeros(demand.shape[1])
        return zero, zero.copy(), expected_total, {"tied": True, "seconds": 0.0}
    marginals = list(marginals) if marginals is not None else [(demand[:, county], probabilities)
                                                                for county in range(demand.shape[1])]
    reference = np.asarray(fast_expected_loss_dispatch(marginals, budget=fleet, shortage=setting.shortage,
                                                       idle=setting.idle), dtype=float)
    result = mean_cvar_allocation(demand, probabilities, fleet, ALPHA, 1.0, setting.shortage, setting.idle)
    value = cvar(scenario_losses(reference, demand, setting.shortage, setting.idle), probabilities, ALPHA)
    ties = []
    target = np.asarray(tie_broken(result, reference, value, ties), dtype=float)
    return target, reference, expected_total, {"tied": bool(ties[0]), "seconds": float(result.seconds)}


def generator_cvar_plan(demand, fleet, setting):
    """The CVaR90 plan (``mean_cvar_allocation`` plus the tie rule against the expected-loss plan) on equally
    weighted generator samples in crews (S, n), and its LP seconds."""
    if fleet <= 0:
        return np.zeros(demand.shape[1]), {"seconds": 0.0, "tied": True}
    _, plan, info = storm_plans(np.asarray(demand, dtype=float), float(fleet), setting)
    return plan, info


def draw_normals(generator, size, counties):
    """Base normals (z_s (S,), e_i (S, n)) from a seeded torch generator."""
    return (torch.randn(size, generator=generator, dtype=DTYPE),
            torch.randn(size, counties, generator=generator, dtype=DTYPE))


def parameter_state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def gradient_norm(model):
    grads = [parameter.grad.reshape(-1) for parameter in model.parameters() if parameter.grad is not None]
    return float(torch.cat(grads).norm()) if grads else 0.0


class EarlyStopping:
    """Best-iterate retention with a patience stop on a holdout loss evaluated every EVALUATE_EVERY steps. Without a
    holdout value (no holdout storm with a positive fleet) it never stops and the last iterate is kept."""

    def __init__(self, patience=PATIENCE):
        self.patience, self.since = patience, 0
        self.start = self.best = self.best_step = self.state = None

    def update(self, value, step, model):
        """Record one evaluation; True when the last ``patience`` evaluations did not improve on the best."""
        if value is None:
            return False
        if self.start is None:
            self.start = value
        if self.best is None or value < self.best:
            self.best, self.best_step, self.state, self.since = value, step, parameter_state(model), 0
        else:
            self.since += 1
        return self.since >= self.patience

    def summary(self):
        improved = self.best is not None and self.best < self.start
        return {"start_holdout": self.start, "best_holdout": self.best, "best_step": self.best_step,
                "improved": bool(improved),
                "relative_improvement": (None if self.best is None or not self.start else
                                         float((self.start - self.best) / abs(self.start)))}


# --- Fine-tuning ----------------------------------------------------------------------------------------------------

def finetune_contrastive(model, training, holdout, nll_batch, setting, beta, seed, form="contrastive",
                         steps=CONTRASTIVE_STEPS, samples=TRAINING_SAMPLES, gamma=GAMMA):
    """Fine-tune a copy of ``model`` with Gen-DFL's surrogate: G2-s (``form='contrastive'``, the official code's max
    over the pool of CVaR(target) - CVaR(y)) or G2-r (``form='regret'``, the mean over negative plans of the tail of
    L(target) - L(y)); G2-p is G2-s with the true law's targets.

    Objective: beta * mean_s [loss_s / max(B_s, E_q D_s)] + gamma * NLL(theta) over the training problems with a
    positive fleet (storms with B_s = 0 carry no decision signal and stay only in ``nll_batch``). Each step draws 200
    fresh reparameterized samples per storm from a seeded torch generator; every 5 steps each storm's pool gains the
    CVaR90 plan (tie rule) solved on that step's detached samples. Adam at lr 0.01, full batch, at most ``steps``
    updates. The holdout surrogate (the same loss on the holdout problems, with their own targets and pools, on fixed
    base normals, the pools growing with the plan solved on those samples) is evaluated every 5 steps; patience 5 and
    the best iterate is kept. Returns (model, per-step rows, fit summary).
    """
    if form not in ("contrastive", "regret"):
        raise ValueError(f"Unknown surrogate {form!r}")
    model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    active = [problem for problem in training if problem.fleet > 0]
    checked = [problem for problem in holdout if problem.fleet > 0]
    tail = tail_count(samples)
    train_generator = torch.Generator().manual_seed(derive_seed(seed, 0))
    holdout_generator = torch.Generator().manual_seed(derive_seed(seed, 1))
    holdout_normals = [draw_normals(holdout_generator, samples, problem.counties) for problem in checked]
    for problem in active + checked:
        problem.reset_pool()
    solver = {"seconds": 0.0, "solves": 0}

    def grow(problem, demand):
        plan, info = generator_cvar_plan(demand, problem.fleet, setting)
        solver["seconds"] += info["seconds"]
        solver["solves"] += 1
        problem.add(plan)

    def surrogate(problem, demand):
        if form == "contrastive":
            return contrastive_cvar_loss(problem.target_tensor, problem.pool_tensor, demand, tail, setting.shortage,
                                         setting.idle)
        return regret_tail_loss(problem.target_tensor, problem.pool_tensor[1:], demand, tail, setting.shortage,
                                setting.idle)

    stopping, rows, updates = EarlyStopping(), [], 0
    for step in range(steps + 1):
        row = {"step": step}
        stop = False
        if step % EVALUATE_EVERY == 0 or step == steps:
            with torch.no_grad():
                values = []
                for problem, normals in zip(checked, holdout_normals):
                    demand = problem.crews(model, normals)
                    # G2-s and G2-p take a maximum over the pool, which equals the target's in-sample gap whatever
                    # plans came before, so their holdout pools grow as the plan says. G2-r averages over its pool, so
                    # a growing holdout pool would make successive holdout values average over different plans
                    # (the Day-4 review's finding A-1): its holdout pool stays at its step-0 members, the same for
                    # every beta, while its training pools keep growing. A recorded deviation from "their own pools".
                    if form == "contrastive" or step == 0:
                        grow(problem, demand.numpy())
                    values.append(float(surrogate(problem, demand)) / problem.normalizer)
            row["holdout_loss"] = float(np.mean(values)) if values else None
            stop = stopping.update(row["holdout_loss"], step, model)
        if stop or step == steps:
            rows.append(row)
            break
        normals = [draw_normals(train_generator, samples, problem.counties) for problem in active]
        demands = [problem.crews(model, draw) for problem, draw in zip(active, normals)]
        if step % EVALUATE_EVERY == 0:
            for problem, demand in zip(active, demands):
                grow(problem, demand.detach().numpy())
        decision = (torch.stack([surrogate(problem, demand) / problem.normalizer
                                 for problem, demand in zip(active, demands)]).mean()
                    if active else torch.zeros((), dtype=DTYPE))
        nll = model.nll(nll_batch)
        objective = beta * decision + gamma * nll
        optimizer.zero_grad()
        objective.backward()
        row.update({"training_loss": float(decision.detach()), "nll": float(nll.detach()),
                    "gradient_norm": gradient_norm(model),
                    "pool_size": float(np.mean([len(problem.pool) for problem in active])) if active else 0.0})
        optimizer.step()
        updates += 1
        rows.append(row)
    if stopping.state is not None:
        model.load_state_dict(stopping.state)
    info = {"form": form, "training_storms": len(training), "holdout_storms": len(holdout),
            "zero_fleet_training": len(training) - len(active), "zero_fleet_holdout": len(holdout) - len(checked),
            "updates": updates, "lp_seconds": solver["seconds"], "lp_solves": solver["solves"],
            "target_only_pools": int(sum(len(problem.pool) == 1 for problem in active)),
            **stopping.summary()}
    return model, rows, info


def task_loss(problem, demand, shortage=4.0, idle=1.0):
    """G1's per-storm loss: the realized loss of the common-quantile plan from ``demand`` on the storm's observed
    outcome, over max(B_s, D_s)."""
    plan = common_quantile_plan(demand, problem.fleet, shortage, idle)
    gap = problem.observed - plan
    return (shortage * torch.clamp(gap, min=0) + idle * torch.clamp(-gap, min=0)).sum() / problem.normalizer


def finetune_task_loss(model, training, holdout, nll_batch, setting, beta, seed, steps=TASK_STEPS,
                       samples=TRAINING_SAMPLES, gamma=GAMMA):
    """G1: fine-tune a copy of ``model`` on the realized task loss, beta * mean_s [L(y_theta(x_s; B_s), d_s) /
    max(B_s, D_s)] + gamma * NLL(theta), with y_theta the common-quantile plan from 200 fresh reparameterized samples
    per storm and step (exact gradients through the layer). Storms with B_s = 0 are left out of the decision term and
    of the holdout task loss. Adam at lr 0.01, full batch, at most ``steps`` updates; the holdout task loss (fixed base
    normals) every 5 steps, patience 5, best iterate kept. Returns (model, per-step rows, fit summary)."""
    model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    active = [problem for problem in training if problem.fleet > 0]
    checked = [problem for problem in holdout if problem.fleet > 0]
    train_generator = torch.Generator().manual_seed(derive_seed(seed, 0))
    holdout_generator = torch.Generator().manual_seed(derive_seed(seed, 1))
    holdout_normals = [draw_normals(holdout_generator, samples, problem.counties) for problem in checked]
    stopping, rows, updates = EarlyStopping(), [], 0
    for step in range(steps + 1):
        row = {"step": step}
        stop = False
        if step % EVALUATE_EVERY == 0 or step == steps:
            with torch.no_grad():
                values = [float(task_loss(problem, problem.crews(model, normals), setting.shortage, setting.idle))
                          for problem, normals in zip(checked, holdout_normals)]
            row["holdout_loss"] = float(np.mean(values)) if values else None
            stop = stopping.update(row["holdout_loss"], step, model)
        if stop or step == steps:
            rows.append(row)
            break
        normals = [draw_normals(train_generator, samples, problem.counties) for problem in active]
        decision = (torch.stack([task_loss(problem, problem.crews(model, draw), setting.shortage, setting.idle)
                                 for problem, draw in zip(active, normals)]).mean()
                    if active else torch.zeros((), dtype=DTYPE))
        nll = model.nll(nll_batch)
        objective = beta * decision + gamma * nll
        optimizer.zero_grad()
        objective.backward()
        row.update({"training_loss": float(decision.detach()), "nll": float(nll.detach()),
                    "gradient_norm": gradient_norm(model)})
        optimizer.step()
        updates += 1
        rows.append(row)
    if stopping.state is not None:
        model.load_state_dict(stopping.state)
    info = {"training_storms": len(training), "holdout_storms": len(holdout),
            "zero_fleet_training": len(training) - len(active), "zero_fleet_holdout": len(holdout) - len(checked),
            "updates": updates, **stopping.summary()}
    return model, rows, info


def fit_mle_on_draws(features, fractions):
    """G0q: the family fitted by maximum likelihood on true-law draws. ``features`` holds each fitting storm's
    standardized features (n_s, 13) and ``fractions`` its draws of fractions out (K, n_s). Every (storm, draw) is a
    pseudo-storm, so each storm's draws share one storm weight. Returns (model, info, the pseudo-storm batch)."""
    xs, ids, values = [], [], []
    for number, (x, fraction) in enumerate(zip(features, fractions)):
        fraction = np.asarray(fraction, dtype=float)
        draws, counties = fraction.shape
        xs.append(np.tile(np.asarray(x, dtype=float), (draws, 1)))
        values.append(fraction.reshape(-1))
        ids.append(np.repeat(number * 1_000_000 + np.arange(draws), counties))
    x = np.vstack(xs)
    batch = StormBatch(x, np.concatenate(ids).tolist(), np.concatenate(values))
    model, info = fit_mle(batch, CopulaGenerator(x.shape[1]))
    return model, info, batch


# --- quantile_fleet, the fleet-consistent Ban-Rudin rule -----------------------------------------------------------

def customer_weighted_quantiles(fit_x, fit_fraction, fit_prior, fit_customers, query_x, levels, alpha):
    """Linear quantile regressions of the fraction out at each level, weighted by storm weight x customers served
    (ERM in crews, the pinball loss being positively homogeneous), then sorted across levels per county (monotone
    rearrangement): an array (levels, query rows) of fractions."""
    weights = np.asarray(fit_prior, dtype=float) * np.asarray(fit_customers, dtype=float)
    fractions = np.vstack([quantile_fraction_forecast(fit_x, fit_fraction, weights, query_x, level, alpha)
                           for level in levels])
    return np.sort(fractions, axis=0)


def quantile_fleet_fits(rows, block, fitting=None, levels=QUANTILE_LEVELS, alphas=QUANTILE_ALPHAS):
    """quantile_fleet's fits for a block's query rosters.

    Its L1 penalty is re-selected from ``quantile``'s grid by ``select_quantile_alpha`` (storm-balanced validation
    pinball loss in customers out at 0.8) applied to the customer-weighted fit, on the pipeline's selection split
    rebuilt from the table rows: fitted on the eligible rows of the seasons before the validation season (the season
    before the test season), validated on that season's scored rows, on the block's linear design with its fills
    fixed on those fitting rows. The same split with the pipeline's own weights gives ``pipeline_alpha``, which must
    equal the run's ``selections['quantile_alpha']`` (a check of the rebuild). The final fits use the block's linear
    design, fitting fractions and storm weights times customers served.
    """
    season = int(block.rows[0]["season"])
    extras = block.linear.design.extras
    eligible = [row for row in rows if exclusion_reason(row) is None]
    selection_fit = [row for row in eligible if int(row["season"]) < season - 1]
    validation_rows = [row for row in rows if exclusion_reason(row) in (None, "censored_peak")
                       and int(row["season"]) == season - 1]
    design = Design.fit(selection_fit, extras)
    fit_x, fit_out, prior = modeling_arrays(selection_fit, design)
    fit_customers = exposure_array(selection_fit)
    fraction = fraction_out(fit_out, fit_customers)
    val_x, val_out, val_weights = modeling_arrays(validation_rows, design)
    validation = (val_x, val_out, exposure_array(validation_rows), val_weights)
    top = levels[-1]
    alpha = select_quantile_alpha(fit_x, fraction, prior * fit_customers, validation, top, alphas)
    pipeline_alpha = select_quantile_alpha(fit_x, fraction, prior, validation, top, alphas)
    fitting = fitting or fitting_data(rows, block)
    fractions = customer_weighted_quantiles(block.linear.fit_x, block.fit_fraction, block.fit_prior, fitting.customers,
                                            block.linear.query_x, levels, alpha)
    return {"alpha": alpha, "pipeline_alpha": pipeline_alpha, "levels": tuple(levels), "fractions": fractions}


def quantile_fleet_allocation(level_crews, budget):
    """One storm's quantile_fleet plan from its rearranged level plans (levels, n) in crews: the top level's plan if it
    fits the fleet (the rest held back); otherwise the plan at the level, interpolated linearly between grid levels,
    that uses the whole fleet; below the lowest level, the lowest level's plan scaled to the fleet."""
    level_crews = np.asarray(level_crews, dtype=float)
    budget = float(budget)
    totals = level_crews.sum(axis=1)
    if budget <= 0:
        return np.zeros(level_crews.shape[1])
    if totals[-1] <= budget:
        return level_crews[-1].copy()
    if budget < totals[0]:
        return level_crews[0] * (budget / totals[0])
    lower = int(np.searchsorted(totals, budget, side="right")) - 1
    share = (budget - totals[lower]) / (totals[lower + 1] - totals[lower])
    return level_crews[lower] + share * (level_crews[lower + 1] - level_crews[lower])


def quantile_fleet_plans(rows, block, fleets, setting, fits=None):
    """quantile_fleet's plans for every query roster of a block (aligned with ``block.rows``) at ``fleets``, and the
    fits behind them (``quantile_fleet_fits``, computed when not given)."""
    if abs(setting.fractile - QUANTILE_LEVELS[-1]) > 1e-12:
        raise ValueError(f"quantile_fleet's grid tops out at the 4:1 fractile, not {setting.fractile}")
    fits = fits or quantile_fleet_fits(rows, block)
    crews = fits["fractions"] * block.customers[None, :] / setting.customers_per_crew
    plan = np.zeros(len(block.rows))
    for rows_slice, budget in zip(storm_slices(block.sizes), fleets, strict=True):
        plan[rows_slice] = quantile_fleet_allocation(crews[:, rows_slice], budget)
    return plan, fits


# --- The context, the shared per-block state and the entry point ----------------------------------------------------

@dataclass
class ArmContext:
    """What the fixed-layout arms need from the harness for one replication.

    ``rows``: the simulated table's rows as the pipeline read them (``regression.read_table(table, features)``).
    ``split_rng``: the 80/20 split's generator, used once per block (stream 5, keyed by replication).
    ``torch_seed``: the integer every fit's torch generators are derived from (with the arm family and the setting).
    ``storm_rng(stream, storm_id)``: a storm's per-storm generator; stream 6 gives the planning draws every arm shares.
    ``true_sampler(storm_id, size)``: whole customers out (size, counties) of a fitting storm drawn from its true law,
    columns in the storm's table-row order (the perfect-proxy pair only; None elsewhere).
    ``arm_fleets``: the setting names each arm runs at (ARM_FLEETS, with "primary" added for G2-s when the probe
    passes). The remaining fields are the plan's values; tests shorten them.
    """

    rows: list
    split_rng: np.random.Generator
    torch_seed: int
    storm_rng: Callable
    true_sampler: Callable | None = None
    arm_fleets: dict = field(default_factory=lambda: dict(ARM_FLEETS))
    s_gen: int = S_GEN
    training_samples: int = TRAINING_SAMPLES
    contrastive_steps: int = CONTRASTIVE_STEPS
    task_steps: int = TASK_STEPS
    true_fit_draws: int = TRUE_FIT_DRAWS
    true_target_draws: int = TRUE_TARGET_DRAWS
    states: dict = field(default_factory=dict, repr=False)


class BlockState:
    """What the arms share within one captured season block, built lazily once and cached in the context: the
    fitting rows, the 80/20 split (drawn when the state is created), the 80% maximum-likelihood start (G0-80) and its
    NLL batch, the out-of-season forecasts, the scenario proxies, the true-law draws, G0q, quantile_fleet's fits and
    each setting's decision problems. ``seconds`` records the time each shared piece took."""

    def __init__(self, context, block, selections):
        self.context, self.block, self.selections = context, block, selections
        self.season = int(block.rows[0]["season"])
        self.fitting = fitting_data(context.rows, block)
        self.training, self.holdout = training_split(self.fitting.storms, context.split_rng)
        self.memo, self.seconds, self.reported = {}, {}, set()

    def cached(self, key, build):
        if key not in self.memo:
            began = time.perf_counter()
            self.memo[key] = build()
            name = key if isinstance(key, str) else ":".join(str(part) for part in key[:2])
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - began
        return self.memo[key]

    def rows_of(self, storms):
        return np.flatnonzero(np.isin(self.block.fit_storms, list(storms)))

    def start(self):
        """G0-80: (model, standardization, info, NLL batch), maximum likelihood on the training storms with fresh
        storm weights and the training rows' storm-weighted standardization."""
        def build():
            rows = self.rows_of(self.training)
            x, standardization = standardize(self.block.linear.fit_x[rows], self.block.fit_storms[rows])
            batch = StormBatch(x, [str(storm) for storm in self.block.fit_storms[rows]], self.block.fit_fraction[rows])
            model, info = fit_mle(batch, CopulaGenerator(x.shape[1]))
            return model, standardization, info, batch
        return self.cached("start", build)

    def fleets(self, setting):
        """{storm_id: B_s} of every fitting-season storm under ``setting`` (``out_of_season_fleets``)."""
        if setting.fleet_fraction is None:
            return {storm: float(setting.fixed_fleet) for storm in self.fitting.storms}
        forecasts = self.cached(("forecasts", setting.customers_per_crew), lambda: out_of_season_forecasts(
            self.context.rows, self.fitting.seasons, self.selections["ridge"], setting.customers_per_crew))
        return fleets_from_forecasts(forecasts, setting.fleet_fraction)

    def proxy(self, storm):
        """The scenario proxy of a fitting storm (at 1,000 customers per crew): the pipeline's joint storm scenarios
        from the other training storms (leave one storm out) for a training storm and from the training storms for a
        holdout storm, on the neighbor design, at the run's bandwidth."""
        def build():
            sources = self.rows_of([other for other in self.training if other != storm])
            rows = self.fitting.index[storm]
            neighbor = self.block.neighbor
            return storm_scenarios(self.block.fit_storms[sources], neighbor.fit_x[sources],
                                   self.block.fit_fraction[sources], neighbor.fit_x[rows], self.fitting.customers[rows],
                                   bandwidth=self.selections["bandwidth"])
        return self.cached(("proxy", storm), build)

    def true_draws(self, storm):
        """TRUE_TARGET_DRAWS whole-customer draws of a fitting storm's true law (columns in its row order)."""
        def build():
            if self.context.true_sampler is None:
                raise ValueError("The perfect-proxy arms need the context's true-law sampler")
            customers = self.fitting.customers[self.fitting.index[storm]]
            draws = np.asarray(self.context.true_sampler(storm, self.context.true_target_draws), dtype=float)
            if draws.shape != (self.context.true_target_draws, len(customers)):
                raise ValueError(f"The true-law sampler gave {draws.shape} for {storm}, expected "
                                 f"{(self.context.true_target_draws, len(customers))}")
            if not np.isfinite(draws).all() or np.any(draws < 0) or np.any(draws > customers[None, :]):
                raise ValueError(f"The true-law draws of {storm} must be customers out between 0 and customers served")
            return draws
        return self.cached(("true", storm), build)

    def mleq(self):
        """G0q: (model, standardization, info, pseudo-storm batch), maximum likelihood on the first TRUE_FIT_DRAWS
        true-law draws of every fitting storm, on G0's standardization (all fitting rows)."""
        def build():
            x, standardization = standardize(self.block.linear.fit_x, self.block.fit_storms)
            features, fractions = [], []
            for storm in self.fitting.storms:
                rows = self.fitting.index[storm]
                draws = self.true_draws(storm)[:self.context.true_fit_draws]
                features.append(x[rows])
                fractions.append(fraction_out(draws, self.fitting.customers[rows][None, :]))
            model, info, batch = fit_mle_on_draws(features, fractions)
            return model, standardization, info, batch
        return self.cached("mleq", build)

    def features(self, storm, standardization):
        mean, scale = standardization
        rows = self.fitting.index[storm]
        return torch.as_tensor(np.column_stack([np.ones(len(rows)), (self.block.linear.fit_x[rows] - mean) / scale]),
                               dtype=DTYPE)

    def problems(self, kind, setting):
        """(training, holdout) decision problems of one setting: 'scenario' (G2-s and G2-r: the scenario proxy's
        targets; the 80% start's features), 'true' (G2-p: targets from TRUE_TARGET_DRAWS true draws; G0q's features)
        or 'task' (G1: observed outcomes; the 80% start's features)."""
        def build():
            fleets = self.fleets(setting)
            standardization = self.mleq()[1] if kind == "true" else self.start()[1]
            groups = []
            for storms in (self.training, self.holdout):
                problems = []
                for storm in storms:
                    rows = self.fitting.index[storm]
                    scale = torch.as_tensor(self.fitting.customers[rows] / setting.customers_per_crew, dtype=DTYPE)
                    fleet, x1 = fleets[storm], self.features(storm, standardization)
                    if kind == "task":
                        observed = self.block.fit_excess[rows] / setting.customers_per_crew
                        problems.append(Problem(storm, x1, scale, fleet, max(fleet, float(observed.sum())),
                                                observed=observed))
                        continue
                    if kind == "scenario":
                        scenarios = self.proxy(storm)
                        scenarios = replace(scenarios,
                                            demand=scenarios.demand * (CUSTOMERS_PER_CREW / setting.customers_per_crew))
                        target, reference, expected_total, _ = proxy_plans(
                            scenarios.demand, scenarios.probabilities, fleet, setting, scenarios.marginals())
                    elif kind == "true":
                        demand = self.true_draws(storm) / setting.customers_per_crew
                        target, reference, expected_total, _ = proxy_plans(
                            demand, np.full(len(demand), 1.0 / len(demand)), fleet, setting)
                    else:
                        raise ValueError(f"Unknown problem kind {kind!r}")
                    problems.append(Problem(storm, x1, scale, fleet, max(fleet, expected_total), target=target,
                                            reference=reference))
                groups.append(problems)
            return tuple(groups)
        return self.cached(("problems", kind, setting.name), build)

    def seed(self, family, setting):
        """The seed of one fit's torch generators: the context's torch seed, the arm family and the setting."""
        index = [candidate.name for candidate in all_settings()].index(setting.name)
        return derive_seed(self.context.torch_seed, SEED_CODES[family], index)

    def plan(self, model, standardization, fleets, setting):
        """A generator's expected-loss and CVaR90 plans for the block's query rosters from the shared stream-6 draws,
        and the share of CVaR plans tied with the expected-loss plan."""
        def normals_of(storm_id, counties):
            return storm_normals(self.context.storm_rng(GENERATOR_STREAM, storm_id), self.context.s_gen, counties)

        expected, risky, details = generator_plans(model, standardization, self.block, fleets, setting, normals_of)
        ties = float(np.mean([detail.get("tied", False) for detail in details])) if details else 0.0
        return expected, risky, ties

    def quantile_fits(self):
        return self.cached("quantile_fleet", lambda: quantile_fleet_fits(self.context.rows, self.block, self.fitting))

    def report_once(self, fit, info):
        """A maximum-likelihood fit's one training row, the first time it is reported for the block."""
        if fit in self.reported:
            return []
        self.reported.add(fit)
        return [{"fit": fit, "season": self.season, "step": info["iterations"], "nll": info["nll"]}]


def block_state(context, block, selections):
    """The block's shared state, created on first use (which draws its 80/20 split) and cached in the context."""
    state = context.states.get(id(block))
    if state is None or state.block is not block:
        state = BlockState(context, block, selections)
        context.states[id(block)] = state
    return state


def _maximum_likelihood_arm(arm):
    def run(state, setting, fleets, betas):
        model, standardization, info, _ = state.start() if arm == "g0_80" else state.mleq()
        expected, risky, ties = state.plan(model, standardization, fleets, setting)
        names = ARM_PLANS[arm]
        return {"plans": {names[0]: expected, names[1]: risky}, "cvar_ties": ties,
                "training": state.report_once(arm, info), "fits": [{"fit": arm, "season": state.season, **info}]}
    return run


def _finetuned_arm(arm):
    def run(state, setting, fleets, betas):
        context = state.context
        if arm == "g2p":
            model, standardization, _, batch = state.mleq()
            beta = betas["g2p"] if "g2p" in betas else betas["g2s"]
        else:
            model, standardization, _, batch = state.start()
            beta = betas[arm]
        began = time.perf_counter()
        if arm == "g1":
            training, holdout = state.problems("task", setting)
            tuned, rows, fit = finetune_task_loss(model, training, holdout, batch, setting, beta,
                                                  state.seed("task", setting), context.task_steps,
                                                  context.training_samples)
        else:
            training, holdout = state.problems("true" if arm == "g2p" else "scenario", setting)
            tuned, rows, fit = finetune_contrastive(model, training, holdout, batch, setting, beta,
                                                    state.seed("contrastive", setting),
                                                    "regret" if arm == "g2r" else "contrastive",
                                                    context.contrastive_steps, context.training_samples)
        fit.update({"fit": arm, "season": state.season, "setting": setting.name, "beta": beta,
                    "seconds": time.perf_counter() - began})
        expected, risky, ties = state.plan(tuned, standardization, fleets, setting)
        names = ARM_PLANS[arm]
        return {"plans": {names[0]: expected, names[1]: risky}, "cvar_ties": ties,
                "training": [{"fit": arm, "season": state.season, **row} for row in rows], "fits": [fit]}
    return run


def _quantile_fleet_arm(state, setting, fleets, betas):
    fits = state.quantile_fits()
    plan, _ = quantile_fleet_plans(state.context.rows, state.block, fleets, setting, fits)
    return {"plans": {"quantile_fleet": plan}, "training": [],
            "fits": [{"fit": "quantile_fleet", "season": state.season, "alpha": fits["alpha"],
                      "pipeline_alpha": fits["pipeline_alpha"],
                      "pipeline_alpha_matches_run": fits["pipeline_alpha"] == state.selections.get("quantile_alpha")}]}


ARM_RUNNERS = {
    "g0_80": _maximum_likelihood_arm("g0_80"), "g2s": _finetuned_arm("g2s"), "g2r": _finetuned_arm("g2r"),
    "g1": _finetuned_arm("g1"), "g0q": _maximum_likelihood_arm("g0q"), "g2p": _finetuned_arm("g2p"),
    "quantile_fleet": _quantile_fleet_arm,
}


def fixed_layout_arms(context, block, setting, fleets, selections, arms, betas):
    """The fixed-layout arms' plans for one captured season block and setting.

    ``fleets`` are the block's captured fleets under ``setting``, ``selections`` the run's choices for the block's
    season (``summary['selections'][season]``: the Ridge alpha, the bandwidth and the quantile alpha are read),
    ``arms`` names from ARM_RUNNERS and ``betas`` the frozen beta per fine-tuned arm (G2-p takes G2-s's unless given).
    Returns {arm: {"plans": {plan name: crews aligned with block.rows}, "training": [per-fit, per-step rows], "fits":
    [per-fit summaries], "seconds": float}}; an arm that does not run at this setting (``context.arm_fleets``) gives
    {"plans": {}, "training": [], "skipped": reason}, and a failed arm {"error": message, "traceback": text}: each
    arm runs in its own try/except. Shared pieces (the split, G0-80, G0q, proxies, fleets, quantile_fleet's fits) are
    built once per block and cached in the context; the fine-tuned arms are fitted per setting.
    """
    torch.set_num_threads(1)
    fleets = np.asarray(fleets, dtype=float)
    out, state = {}, None
    for arm in arms:
        began = time.perf_counter()
        try:
            if arm not in ARM_RUNNERS:
                raise ValueError(f"Unknown fixed-layout arm {arm!r}; choose from {list(ARM_RUNNERS)}")
            if setting.name not in context.arm_fleets.get(arm, ()):
                out[arm] = {"plans": {}, "training": [], "skipped": f"{arm} does not run at {setting.name}"}
                continue
            state = state or block_state(context, block, selections)
            out[arm] = ARM_RUNNERS[arm](state, setting, fleets, betas)
        except Exception as error:  # noqa: BLE001 - recorded, and the other arms keep running
            out[arm] = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(limit=5)}
        else:
            out[arm]["seconds"] = time.perf_counter() - began
    return out


# --- The gradient probe ---------------------------------------------------------------------------------------------

def gradient_probe(context, block, setting, selections):
    """G2-s's and G2-r's gradient norms at initialization for every training storm at one setting (the plan's
    "G2-s at the 25% fleet"), and as a diagnostic G2-s's at the code's alpha = 1 (the mean of all 200 samples).

    Initialization is the G2-s fit's own: the 80% start, its step-0 samples (the same seeds), and the pool of the
    target, the proxy's expected-loss plan and the generator's CVaR90 plan on those samples. Each norm is that of the
    gradient of the storm's unnormalized loss with respect to the 29 parameters. Storms with B_s = 0 have identical
    pool plans and a zero gradient; single-county rosters are counted as zero whatever their norm. Returns {"rows":
    one per training storm, "summary": per loss, the storms, exactly-zero counts and shares (as counted)}.
    """
    torch.set_num_threads(1)
    state = block_state(context, block, selections)
    model = state.start()[0]
    training, _ = state.problems("scenario", setting)
    samples = context.training_samples
    active = [problem for problem in training if problem.fleet > 0]
    generator = torch.Generator().manual_seed(derive_seed(state.seed("contrastive", setting), 0))
    normals = {problem.storm_id: draw_normals(generator, samples, problem.counties) for problem in active}
    parameters = list(model.parameters())
    names = ("g2s", "g2r", "g2s_alpha_1")
    rows = []
    for problem in training:
        row = {"storm_id": problem.storm_id, "season": state.season, "setting": setting.name,
               "counties": problem.counties, "fleet": problem.fleet, "single_county": problem.counties == 1,
               "zero_fleet": problem.fleet <= 0}
        if problem.fleet <= 0:
            row.update({key: 0.0 for name in names for key in (name, f"{name}_loss")}, pool_size=1)
        else:
            demand = problem.crews(model, normals[problem.storm_id])
            problem.reset_pool()
            problem.add(generator_cvar_plan(demand.detach().numpy(), problem.fleet, setting)[0])
            losses = {
                "g2s": contrastive_cvar_loss(problem.target_tensor, problem.pool_tensor, demand, tail_count(samples),
                                             setting.shortage, setting.idle),
                "g2r": regret_tail_loss(problem.target_tensor, problem.pool_tensor[1:], demand, tail_count(samples),
                                        setting.shortage, setting.idle),
                "g2s_alpha_1": contrastive_cvar_loss(problem.target_tensor, problem.pool_tensor, demand, samples,
                                                     setting.shortage, setting.idle),
            }
            for name, value in losses.items():
                grads = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
                present = [grad.reshape(-1) for grad in grads if grad is not None]
                row[name] = float(torch.cat(present).norm()) if present else 0.0
                row[f"{name}_loss"] = float(value.detach())
            row["pool_size"] = len(problem.pool)
        for name in names:
            row[f"{name}_counted"] = 0.0 if row["single_county"] else row[name]
        rows.append(row)
    summary = {"storms": len(rows), "single_county": int(sum(row["single_county"] for row in rows)),
               "zero_fleet": int(sum(row["zero_fleet"] for row in rows))}
    for name in names:
        zero = int(sum(row[f"{name}_counted"] == 0.0 for row in rows))
        summary[name] = {"zero": zero, "nonzero": len(rows) - zero, "zero_share": zero / len(rows) if rows else None}
    return {"rows": rows, "summary": summary}
