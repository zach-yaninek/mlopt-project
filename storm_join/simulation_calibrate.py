"""Calibration of the simulation study's declared mechanism (storm_join/simulation_plan.md, "Calibration").

It fits beta0, the slope multiplier lambda, tau, rho and gamma0 to the seven fitted real summaries by Nelder-Mead
from two declared starts (both always run; the lower objective is kept), with common random numbers on the real
layout. It then derives every cell's parameters: the tail cells' tau and beta0 in closed form, beta0 for the
forecast-noise and shift cells by bisection, the correlation levels from the calibrated rho, and the in-family
control's parameters by maximum likelihood, with I0's censoring report. Ten full rolling runs on the pilot seed root
check the pipeline's own binding share, storm-total errors and within-storm Spearman; only their fleets, realized
demand and forecasts are read.

usage: python -m storm_join.simulation_calibrate [--output-dir DIR] [--check-runs 10] [--workers 4]

It writes calibration.json and calibration_targets.csv (default storm_join/results/simulation/). The output is
frozen, committed and hashed before any method is scored on simulated data.
"""

import argparse
import csv
import importlib.metadata
import json
import math
import multiprocessing
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr
from threadpoolctl import threadpool_limits

from . import regression, rolling_evaluation, simulation_mechanism as sm
from .regression import CANDIDATE_FEATURES, RESULTS, capped_excess, exclusion_reason, storm_weights

SIMULATION_RESULTS = RESULTS / "simulation"
PLAN = Path(__file__).resolve().parent / "simulation_plan.md"
REPO = Path(__file__).resolve().parents[1]
GUARDED = ("storm_join/simulation_calibrate.py", "storm_join/simulation_mechanism.py", "storm_join/simulation_run.py",
           "storm_join/simulation_dispatch.py")
PACKAGES = ("numpy", "scipy", "scikit-learn", "threadpoolctl")
TABLES = 10
STEPS = np.array([0.5, 0.3, 0.3, 1.0, 0.5])  # (beta0, log lambda, log tau, logit rho, gamma0)
STARTS = {"a": {"lam": 1.0, "tau": 2.5, "rho": 0.3, "gamma0": -1.5},
          "b": {"lam": 1.0, "tau": 3.0, "rho": 0.7, "gamma0": -1.5}}
MAX_EVALUATIONS = 2000
RESTART_GAIN = 0.01
RESOLVE_TABLES, CENSORING_TABLES = 40, 40
FITTED_TOLERANCE, CHECK_TOLERANCE = 0.20, 0.30
R_PLUS_LIMIT = 0.95
# Keys under the calibration root, so no two calibration tasks share draws.
SEARCH_KEY, RESOLVE_KEY, ICC_KEY, CENSORING_KEY = 0, 1, 2, 3
FORECAST_CHECKS = ("binding_25_pipeline", "storm_total_male", "storm_total_mean_log_ratio", "spearman_median",
                   "spearman_size_weighted", "spearman_pooled")


# ---------------------------------------------------------------------------------------------------------------
# The real table
# ---------------------------------------------------------------------------------------------------------------

class Real:
    """The real table, its eligible rows and labels, the C3 linear design, drivers and summary operators."""

    def __init__(self, table=RESULTS / "county_storm.csv", features=CANDIDATE_FEATURES):
        self.table, self.features = Path(table), Path(features)
        self.rows = regression.read_table(self.table, self.features)
        self.eligible = np.array([exclusion_reason(row) is None for row in self.rows])
        self.design, self.standardization = sm.linear_design(self.rows)
        self.drivers = sm.Drivers.from_rows(self.rows, self.design, self.standardization)
        self.labels = np.array([capped_excess(row) if keep else 0 for row, keep in zip(self.rows, self.eligible)],
                               dtype=float)
        self.real_summaries = sm.Summaries(self.rows, self.design, self.eligible)
        self.simulated_summaries = sm.Summaries(self.rows, self.design)  # every simulated row is scored
        self.weak_share = float(self.drivers.weak.mean())

    def targets(self):
        values = self.real_summaries.evaluate(self.labels, checks=True)
        return {name: float(value[0]) for name, value in values.items()}

    def variates(self, key, tables):
        return sm.table_variates(self.drivers, tables,
                                 lambda position: sm.stream_rng(sm.CALIBRATION_SEED, key, sm.LABELS, position, 0))


def anchor_fit(real):
    """Storm-weighted least squares of logit(clip(f, 0.001, 0.999)) on (W from the observed PW, O50, log(1 + A), H,
    log N) over the eligible real rows: the intercept and the frozen anchor slopes."""
    e, d = real.eligible, real.drivers
    clipped = np.clip(real.labels[e] / d.customers[e], 1e-3, 0.999)
    response = np.log(clipped / (1 - clipped))
    design = np.column_stack([np.ones(e.sum()), np.maximum(d.pw[e] - 34.0, 0.0) ** 2 / 100.0, d.o50[e],
                              d.log1p_a[e], d.h[e], d.log_n[e]])
    root = np.sqrt(storm_weights([row["storm_id"] for row, keep in zip(real.rows, e) if keep]))
    coefficients = np.linalg.lstsq(design * root[:, None], response * root, rcond=None)[0]
    return float(coefficients[0]), tuple(float(value) for value in coefficients[1:])


# ---------------------------------------------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------------------------------------------

def unpack(x, slopes):
    return sm.Mechanism(beta0=float(x[0]), lam=float(np.exp(x[1])), tau=float(np.exp(x[2])),
                        rho=float(sm.logistic(x[3])), gamma0=float(x[4]), slopes=slopes)


def pack(mechanism):
    return np.array([mechanism.beta0, math.log(mechanism.lam), math.log(mechanism.tau),
                     math.log(mechanism.rho / (1 - mechanism.rho)), mechanism.gamma0])


def simulated_summaries(real, mechanism, variates, checks=False):
    labels = sm.labels_from_fractions(sm.fractions(mechanism, real.drivers, variates), real.drivers.customers)
    return real.simulated_summaries.evaluate(labels, checks=checks)


def discrepancy(values, targets):
    """sum_k ((mean_k - real_k) / max(0.1 |real_k|, SD_k))^2 over the fitted targets."""
    total = 0.0
    for name in sm.FITTED:
        draws = values[name]
        if not np.all(np.isfinite(draws)):
            return 1e9
        scale = max(0.1 * abs(targets[name]), float(np.std(draws, ddof=1)))
        total += ((float(np.mean(draws)) - targets[name]) / scale) ** 2
    return total


class Objective:
    def __init__(self, real, variates, targets, slopes):
        self.real, self.variates, self.targets, self.slopes = real, variates, targets, slopes
        self.evaluations = 0

    def __call__(self, x):
        self.evaluations += 1
        return discrepancy(simulated_summaries(self.real, unpack(x, self.slopes), self.variates), self.targets)


def search(objective, x0):
    """Nelder-Mead from x0 with an explicit initial simplex, restarted from its best point with half the steps
    until a restart improves the objective by less than 1%, within MAX_EVALUATIONS evaluations."""
    first = objective.evaluations
    x = np.asarray(x0, dtype=float)
    best = objective(x)
    steps, restarts = STEPS.copy(), []
    while True:
        remaining = MAX_EVALUATIONS - (objective.evaluations - first)
        if remaining <= len(x) + 1:
            break
        simplex = np.vstack([x] + [x + np.eye(len(x))[k] * steps[k] for k in range(len(x))])
        result = minimize(objective, x, method="Nelder-Mead",
                          options={"initial_simplex": simplex, "maxfev": remaining, "xatol": 1e-3, "fatol": 1e-4})
        gain = best - float(result.fun)
        if result.fun < best:
            x, best = np.asarray(result.x, dtype=float), float(result.fun)
        restarts.append({"objective": float(result.fun), "steps": steps.tolist(), "evaluations": int(result.nfev)})
        steps = steps / 2
        if len(restarts) > 1 and gain < RESTART_GAIN * (best + gain):
            break
    return x, best, restarts, objective.evaluations - first


def status(draws, target, tolerance):
    """'matches' when the simulated mean is within the tolerance of the real value or the real value lies inside
    the 5-95% band of the simulated tables; otherwise 'differs'."""
    mean = float(np.mean(draws))
    low, high = np.quantile(draws, [0.05, 0.95])
    close = abs(mean - target) <= tolerance * abs(target) if target != 0 else abs(mean) <= tolerance
    return "matches" if close or low <= target <= high else "differs"


def summary_table(values, targets):
    rows = {}
    for name, draws in values.items():
        role = "fitted" if name in sm.FITTED else "check"
        tolerance = FITTED_TOLERANCE if role == "fitted" else CHECK_TOLERANCE
        rows[name] = {"role": role, "real": targets[name], "mean": float(np.mean(draws)),
                      "sd": float(np.std(draws, ddof=1)), "band": np.quantile(draws, [0.05, 0.95]).tolist(),
                      "status": status(draws, targets[name], tolerance)}
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------------------------

def surge_moments(mechanism, weak_share, pi_s, pi_u):
    """Pooled mean and variance of the surge terms over the real rows (the Student-t shocks have unit variance)."""
    m = pi_u * mechanism.q_u * weak_share
    mean = mechanism.delta_s * pi_s + mechanism.delta_u * m
    variance = mechanism.delta_s ** 2 * pi_s * (1 - pi_s) + mechanism.delta_u ** 2 * m * (1 - m)
    return mean, variance


def tail_cell_parameters(base, weak_share, pi_s, pi_u, nu):
    """tau and beta0 in closed form, so the pooled mean and variance of the non-forecast noise equal the base's:
    tau^2 = tau_B0^2 + V_B0 - V and beta0 = beta0_B0 + M_B0 - M."""
    base_mean, base_variance = surge_moments(base, weak_share, base.pi_s, base.pi_u)
    mean, variance = surge_moments(base, weak_share, pi_s, pi_u)
    tau_squared = base.tau ** 2 + base_variance - variance
    if tau_squared <= 0:
        raise ValueError("The tail cell's surge variance exceeds the base's total non-forecast variance")
    return replace(base, tau=math.sqrt(tau_squared), beta0=base.beta0 + base_mean - mean, pi_s=pi_s, pi_u=pi_u,
                   nu=nu)


def surprise_created_share(real, mechanism, variates):
    """Share of simulated weak-and-half-out rows that surprise surges create: weak rows at least half out that fall
    below half out with the surprise surges off (pi_U = 0) on the same variates."""
    d = real.drivers

    def weak_half_out(m):
        labels = sm.labels_from_fractions(sm.fractions(m, d, variates), d.customers)
        return d.weak & (labels / d.customers >= 0.5)

    hit = weak_half_out(mechanism)
    return float((hit & ~weak_half_out(replace(mechanism, pi_u=0.0))).sum() / hit.sum()) if hit.any() else float("nan")


def mean_fraction(real, mechanism, variates):
    return float(sm.fractions(mechanism, real.drivers, variates).mean())


def solve_beta0(real, base, variates, **changes):
    """beta0 of a changed mechanism such that the mean fraction out over all real rows equals the base's, by
    bisection with common random numbers."""
    target = mean_fraction(real, base, variates)
    cell = replace(base, **changes)
    low, high = base.beta0 - 10.0, base.beta0 + 10.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        if mean_fraction(real, replace(cell, beta0=middle), variates) < target:
            low = middle
        else:
            high = middle
    return replace(cell, beta0=0.5 * (low + high)), target


# ---------------------------------------------------------------------------------------------------------------
# The in-family control (I0)
# ---------------------------------------------------------------------------------------------------------------

def copula_objective(theta, x1, u, storm, storms):
    """Minus the storm-weighted log-likelihood of the learned family (each storm's joint log-density divided by its
    county count and by the number of storms), and its gradient. x1 holds a leading column of ones."""
    p = x1.shape[1]
    a, b, r = theta[:p], theta[p:2 * p], theta[2 * p]
    mu, log_sigma = x1 @ a, x1 @ b
    sigma, rho = np.exp(log_sigma), float(sm.logistic(r))
    log_one_minus_rho = -float(np.logaddexp(0.0, r))  # log(1 - sigmoid(r)), stable for large r
    inverse = 1.0 + math.exp(min(r, 700.0))  # 1 / (1 - rho)
    z = (u - mu) / sigma
    n = np.bincount(storm, minlength=storms).astype(float)
    s1, s2 = np.bincount(storm, z, storms), np.bincount(storm, z * z, storms)
    c = rho / (1 + (n - 1) * rho)
    quadratic = (s2 - c * s1 ** 2) * inverse
    log_det = (n - 1) * log_one_minus_rho + np.log(1 + (n - 1) * rho)
    log_density = -0.5 * (n * math.log(2 * math.pi) + 2 * np.bincount(storm, log_sigma, storms) + log_det + quadratic)
    weight = 1.0 / (storms * n)
    value = -float(weight @ log_density)
    d_mu = (z - c[storm] * s1[storm]) * inverse / sigma
    d_log_sigma = -1 + (z * z - c[storm] * s1[storm] * z) * inverse
    d_quadratic = -(s1 ** 2) / (1 + (n - 1) * rho) ** 2 * inverse + (s2 - c * s1 ** 2) * inverse ** 2
    d_rho = -0.5 * (-(n - 1) * inverse + (n - 1) / (1 + (n - 1) * rho) + d_quadratic)
    row_weight = weight[storm]
    gradient = np.concatenate([-(x1.T @ (row_weight * d_mu)), -(x1.T @ (row_weight * d_log_sigma)),
                               [-float(weight @ d_rho) * rho * (1 - rho)]])
    return value, gradient


def fit_family(x, fraction, storm):
    """Maximum-likelihood fit of the learned family on u = log(f + 1e-4), from the storm-weighted mean and log-SD of
    u with zero slopes and rho = 0.3."""
    _, storm = np.unique(storm, return_inverse=True)
    storms = int(storm.max()) + 1
    u = np.log(fraction + sm.FLOOR)
    weights = (1.0 / np.bincount(storm)[storm]) / storms
    level = float(weights @ u)
    spread = math.sqrt(float(weights @ (u - level) ** 2))
    x1 = np.column_stack([np.ones(len(u)), x])
    p = x1.shape[1]
    start = np.zeros(2 * p + 1)
    start[0], start[p], start[2 * p] = level, math.log(spread), math.log(0.3 / 0.7)
    result = minimize(copula_objective, start, args=(x1, u, storm, storms), jac=True, method="L-BFGS-B",
                      options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-9})
    theta = result.x
    return sm.InFamily(tuple(theta[:p]), tuple(theta[p:2 * p]), float(theta[2 * p])), result


def fit_in_family(real):
    """The learned family fitted by maximum likelihood to the eligible real rows on the standardized C3 design."""
    e = real.eligible
    family, result = fit_family(real.drivers.x[e], real.labels[e] / real.drivers.customers[e],
                                real.drivers.storm[e])
    return family, {"converged": bool(result.success), "iterations": int(result.nit),
                    "objective": float(result.fun), "message": str(result.message)}


def family_quantile(family, x, level):
    """Each row's quantile of the fraction out under the family (clipped at zero and at full outage)."""
    mu = family.mu[0] + x @ np.asarray(family.mu[1:])
    sigma = np.exp(family.log_sigma[0] + x @ np.asarray(family.log_sigma[1:]))
    return np.clip(np.exp(mu + sigma * norm.ppf(level)) - sm.FLOOR, 0.0, 1.0), sigma


def censoring_report(real, family):
    """Censored shares of I0 draws, and how far a maximum-likelihood fit to 40 pooled I0 tables lands from I0."""
    variates = real.variates(CENSORING_KEY, CENSORING_TABLES)
    d = real.drivers
    mu = family.mu[0] + d.x @ np.asarray(family.mu[1:])
    sigma = np.exp(family.log_sigma[0] + d.x @ np.asarray(family.log_sigma[1:]))
    rho = family.rho
    u = mu + sigma * (np.sqrt(rho) * variates["zs"][:, d.storm] + np.sqrt(1 - rho) * variates["zi"])
    raw = np.exp(u) - sm.FLOOR
    fraction = np.clip(raw, 0.0, 1.0)
    labels = sm.labels_from_fractions(fraction, d.customers)
    interior = (raw > 0) & (raw < 1)
    pooled_fraction = (labels / d.customers).ravel()
    pooled_storm = (np.arange(CENSORING_TABLES)[:, None] * len(d.storms) + d.storm[None, :]).ravel()
    pooled_x = np.tile(d.x, (CENSORING_TABLES, 1))
    fitted, result = fit_family(pooled_x, pooled_fraction, pooled_storm)
    true_q, true_sigma = family_quantile(family, d.x, 0.8)
    fit_q, fit_sigma = family_quantile(fitted, d.x, 0.8)
    positive = true_q > 0
    weights = storm_weights(list(np.array(d.storms)[d.storm]))
    return {
        "tables": CENSORING_TABLES,
        "clipped_at_zero": float((raw <= 0).mean()),
        "rounded_to_zero_label": float((interior & (labels == 0)).mean()),
        "at_full_outage": float((raw >= 1).mean()),
        "censored": float(((raw <= 0) | (raw >= 1) | (interior & (labels == 0))).mean()),
        "zero_share": float((labels == 0).mean()),
        "median_fraction": float(np.median(fraction)),
        "fitted_sigma_ratio": float(weights @ (fit_sigma / true_sigma)),
        "fitted_q80_ratio_median": float(np.median(fit_q[positive] / true_q[positive])),
        "fitted_rho": fitted.rho,
        "fit_converged": bool(result.success),
    }


# ---------------------------------------------------------------------------------------------------------------
# Check runs: ten full rolling runs on the pilot seed root
# ---------------------------------------------------------------------------------------------------------------

def forecast_checks(storms_path, forecasts_path, setting="primary"):
    """The pipeline's binding share at the 25% fleet, the 11-feature Ridge storm-total errors and the within-storm
    Spearman of the C3 Ridge forecast, from a rolling run's storm and forecast files."""
    with Path(storms_path).open(newline="") as stream:
        storms = [row for row in csv.DictReader(stream) if row["setting"] == setting and int(row["scored_counties"])]
    binding = float(np.mean([float(row["realized_demand"]) > float(row["fleet"]) for row in storms]))
    with Path(forecasts_path).open(newline="") as stream:
        forecasts = [row for row in csv.DictReader(stream) if row["scored"] in ("1", "True", "true")]
    by_storm = {}
    for row in forecasts:
        by_storm.setdefault(row["storm_id"], []).append(row)
    log_ratio, rank, sizes, pooled_forecast, pooled_realized = [], [], [], [], []
    for items in by_storm.values():
        observed = np.array([float(row["observed_excess_customers_out"]) for row in items])
        served = np.array([float(row["customers_served"]) for row in items])
        current = np.array([float(row["current_fraction"]) for row in items])
        candidate = np.array([float(row["candidate_fraction"]) for row in items])
        log_ratio.append(math.log((current @ served / 1000 + 1) / (observed.sum() / 1000 + 1)))
        realized = observed / served
        if len(items) >= 3 and np.ptp(realized) > 0 and np.ptp(candidate) > 0:
            rank.append(float(spearmanr(candidate, realized).statistic))
            sizes.append(len(items))
            pooled_forecast.extend(candidate)
            pooled_realized.extend(realized)
    return {
        "binding_25_pipeline": binding,
        "storm_total_male": float(np.mean(np.abs(log_ratio))),
        "storm_total_mean_log_ratio": float(np.mean(log_ratio)),
        "spearman_median": float(np.median(rank)),
        "spearman_size_weighted": float(np.average(rank, weights=sizes)),
        "spearman_pooled": float(spearmanr(pooled_forecast, pooled_realized).statistic),
        "spearman_storms": len(rank),
    }


def check_run(job):
    """One full rolling run (primary setting) on a B0 table drawn on the pilot root; returns its forecast checks."""
    replication, mechanism_dict, folder = job
    from . import simulation_run

    refuse_censored_switch(RuntimeError)  # an Exception, so pool.map propagates it
    with threadpool_limits(limits=1):
        return _check_run(replication, mechanism_dict, folder, simulation_run)


def _check_run(replication, mechanism_dict, folder, simulation_run):
    real = Real()
    mechanism = sm.Mechanism.from_dict(mechanism_dict)
    layout = sm.make_layout(real.rows, "rolling", sm.stream_rng(sm.PILOT_SEED, replication, sm.LAYOUT))
    placeholder = sm.simulated_rows(real.rows, layout, np.zeros(len(sm.layout_rows(real.rows, layout)[0]), dtype=int))
    drivers = sm.Drivers.from_rows(placeholder, real.design, real.standardization)
    labels = sm.draw_labels(mechanism, drivers, sm.PILOT_SEED, replication, [e.roster for e in layout],
                            [e.copy for e in layout])
    rows = sm.simulated_rows(real.rows, layout, labels)
    folder = Path(folder) / f"check_{replication:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    sm.write_table(folder / "county_storm.csv", rows, sm.table_fields(real.table))
    sm.write_features(folder / "features.csv", rows)
    start = time.time()
    with simulation_run.apply_patches():
        rolling_evaluation.run(folder / "county_storm.csv", folder / "out", setting_names=["primary"],
                               features_path=folder / "features.csv")
    values = forecast_checks(folder / "out" / "rolling_storms.csv", folder / "out" / "rolling_forecasts.csv")
    values["seconds"] = time.time() - start
    return values


def run_checks(mechanism, count, workers, folder):
    jobs = [(replication, mechanism.to_dict(), str(folder)) for replication in range(count)]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, maxtasksperchild=1) as pool:
        return pool.map(check_run, jobs)


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def within(path, folder):
    return path == folder or folder in path.parents


def provenance():
    """HEAD, the calibration sources' SHA-256 and package versions. It refuses a tree whose storm_join code differs
    from HEAD, so the frozen file can always be reproduced from its recorded commit."""
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout

    dirty = (git("status", "--porcelain", "--untracked-files=all", "--", *GUARDED)
             + git("status", "--porcelain", "--untracked-files=no", "--", "storm_join/*.py"))
    if dirty.strip():
        raise SystemExit(f"Calibrate from a clean checkout of committed code; these files differ from HEAD:\n{dirty}")
    return {"commit": git("rev-parse", "HEAD").strip(),
            "sources_sha256": {path: regression.sha256(REPO / path) for path in GUARDED},
            "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
            "blas_threads": 1}


def refuse_censored_switch(error=SystemExit):
    if regression.EXCLUDE_CENSORED:
        raise error("Unset STORM_JOIN_EXCLUDE_CENSORED: the calibration uses the plan's 1,589 eligible rows")


def calibrate(real, log=print):
    """The search from both starts; returns the base mechanism and the search record."""
    intercept, slopes = anchor_fit(real)
    targets = real.targets()
    variates = real.variates(SEARCH_KEY, TABLES)
    record = {"anchor": {"intercept": intercept, "slopes": list(slopes)}, "starts": {}}
    best = None
    for name, start in STARTS.items():
        objective = Objective(real, variates, targets, slopes)
        x0 = pack(sm.Mechanism(beta0=intercept, slopes=slopes, **start))
        began = time.time()
        x, value, restarts, evaluations = search(objective, x0)
        mechanism = unpack(x, slopes)
        record["starts"][name] = {"start": {"beta0": intercept, **start}, "endpoint": mechanism.to_dict(),
                                  "objective": value, "restarts": restarts, "evaluations": evaluations,
                                  "seconds": time.time() - began}
        log(f"start {name}: objective {value:.4f} after {evaluations} evaluations ({time.time() - began:.0f} s): "
            f"beta0 {mechanism.beta0:.3f} lambda {mechanism.lam:.3f} tau {mechanism.tau:.3f} "
            f"rho {mechanism.rho:.3f} gamma0 {mechanism.gamma0:.3f}")
        if best is None or value < best[1]:
            best = (name, value, mechanism)
    record["kept"] = best[0]
    return best[2], record, targets, variates


def cells(real, base, variates):
    """Every cell's mechanism, with its simulated marginals."""
    resolve = real.variates(RESOLVE_KEY, RESOLVE_TABLES)
    mechanisms = {
        "B0": base,
        "T0": tail_cell_parameters(base, real.weak_share, 0.0, 0.0, math.inf),
        "TC": tail_cell_parameters(base, real.weak_share, base.pi_s, 0.15, base.nu),
        "TS": tail_cell_parameters(base, real.weak_share, 0.20, base.pi_u, base.nu),
    }
    targets = {}
    for name, changes in {"F-": {"kappa": 0.5}, "F+": {"kappa": 2.0}, "S_shifted": {"kappa": 2.0, "pi_u": 0.15}}.items():
        mechanisms[name], targets[name] = solve_beta0(real, base, resolve, **changes)
    rho_minus, rho_plus = base.rho / 4, (1 + base.rho) / 2
    mechanisms["R-"] = replace(base, rho=rho_minus)
    if base.rho <= R_PLUS_LIMIT:
        mechanisms["R+"] = replace(base, rho=rho_plus)
    marginals = {}
    for name, mechanism in mechanisms.items():
        values = simulated_summaries(real, mechanism, variates)
        marginals[name] = {key: float(np.mean(value)) for key, value in values.items()}
        marginals[name]["mean_fraction"] = mean_fraction(real, mechanism, resolve)
        marginals[name]["surprise_created_share"] = surprise_created_share(real, mechanism, variates)
    return mechanisms, marginals, {"rho_minus": rho_minus, "rho_plus": rho_plus,
                                   "r_plus_runs": base.rho <= R_PLUS_LIMIT}, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_RESULTS)
    parser.add_argument("--check-runs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if within(output, RESULTS.resolve()) and not within(output, SIMULATION_RESULTS.resolve()):
        raise SystemExit(f"Calibration writes to {SIMULATION_RESULTS} or outside storm_join/results")
    refuse_censored_switch()
    source = provenance() if within(output, SIMULATION_RESULTS.resolve()) else {"commit": None, "uncommitted": True}
    output.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with threadpool_limits(limits=1):
        payload = compute(args)
    if source.get("sources_sha256") and provenance()["sources_sha256"] != source["sources_sha256"]:
        raise SystemExit("A calibration source changed during the run; nothing was written")
    payload = {"plan": "storm_join/simulation_plan.md", "plan_sha256": regression.sha256(PLAN), **source, **payload,
               "seconds": time.time() - began}
    write_outputs(output, payload)
    print(f"wrote {output / 'calibration.json'} ({time.time() - began:.0f} s)")


def compute(args):
    """Every calibration result except provenance and timing."""
    real = Real()
    base, search_record, targets, variates = calibrate(real)
    values = simulated_summaries(real, base, variates, checks=True)
    table = summary_table(values, targets)
    mechanisms, marginals, rho_levels, level_targets = cells(real, base, variates)
    icc_variates = real.variates(ICC_KEY, TABLES)
    icc = {name: float(np.mean(simulated_summaries(real, mechanisms[name], icc_variates)["icc"]))
           for name in ("B0", "R-", "R+") if name in mechanisms}
    family, family_fit = fit_in_family(real)
    family_values = real.simulated_summaries.evaluate(sm.labels_from_fractions(
        sm.fractions(family, real.drivers, variates), real.drivers.customers))
    marginals["I0"] = {key: float(np.mean(value)) for key, value in family_values.items()}
    censoring = censoring_report(real, family)
    checks = {}
    if args.check_runs:
        real_checks = forecast_checks(RESULTS / "rolling_storms.csv", RESULTS / "rolling_forecasts.csv")
        with tempfile.TemporaryDirectory() as folder:
            runs = run_checks(base, args.check_runs, args.workers, folder)
        for name in FORECAST_CHECKS:
            draws = np.array([run[name] for run in runs])
            checks[name] = {"role": "check (pipeline)", "real": real_checks[name], "mean": float(draws.mean()),
                            "sd": float(draws.std(ddof=1)), "band": np.quantile(draws, [0.05, 0.95]).tolist(),
                            "status": status(draws, real_checks[name], CHECK_TOLERANCE), "runs": draws.tolist()}
        checks["spearman_storms"] = {"real": real_checks["spearman_storms"],
                                     "runs": [run["spearman_storms"] for run in runs]}
        checks["seconds_per_run"] = [run["seconds"] for run in runs]
    return {
        "inputs": {"table_sha256": regression.sha256(real.table), "features_sha256": regression.sha256(real.features)},
        "eligible_rows": int(real.eligible.sum()),
        "seeds": {"main": sm.ROOT_SEED, "pilot": sm.PILOT_SEED, "calibration": sm.CALIBRATION_SEED,
                  "calibration_keys": {"search": SEARCH_KEY, "resolve": RESOLVE_KEY, "icc": ICC_KEY,
                                       "censoring": CENSORING_KEY}},
        "weak_share": real.weak_share,
        "linear_design": {"extras": list(real.design.extras), "fills": [list(f) for f in real.design.fills],
                          "mean": real.standardization[0].tolist(), "scale": real.standardization[1].tolist()},
        "search": search_record,
        "base": base.to_dict(),
        "targets": table,
        "surprise_created_share": marginals["B0"]["surprise_created_share"],
        "pipeline_checks": checks,
        "cells": {name: mechanism.to_dict() for name, mechanism in mechanisms.items()},
        "cell_marginals": marginals,
        "beta0_resolve_targets": level_targets,
        "rho_levels": {**rho_levels, "simulated_icc": icc},
        "in_family": {**family.to_dict(), "fit": family_fit, "censoring": censoring},
    }


def write_outputs(output, payload):
    (output / "calibration.json").write_text(json.dumps(payload, indent=2) + "\n")
    checks = payload["pipeline_checks"]
    with (output / "calibration_targets.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["summary", "role", "real", "simulated_mean", "simulated_sd", "band_5", "band_95", "status"])
        rows = {**payload["targets"], **{k: v for k, v in checks.items() if isinstance(v, dict) and "mean" in v}}
        for name, row in rows.items():
            writer.writerow([name, row["role"], row["real"], row["mean"], row["sd"], row["band"][0], row["band"][1],
                             row["status"]])


if __name__ == "__main__":
    main()
