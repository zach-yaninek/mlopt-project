"""Tests of the simulation study's mechanism, layouts, calibration helpers and vectorized dispatch
(storm_join/simulation_plan.md, "Tests", items 1, 2 and 4)."""

import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from conftest import FIELDS
from storm_join import allocation_backtest, regression, simulation_calibrate as sc, simulation_mechanism as sm
from storm_join.simulation_dispatch import fast_expected_loss_dispatch


@pytest.fixture(scope="module")
def real():
    return sc.Real()


@pytest.fixture(scope="module")
def base(real):
    intercept, slopes = sc.anchor_fit(real)
    return sm.Mechanism(beta0=intercept - 2.0, lam=1.0, tau=2.5, rho=0.6, gamma0=-1.5, slopes=slopes)


def layout_drivers(real, layout):
    rows = sm.simulated_rows(real.rows, layout, np.zeros(len(sm.layout_rows(real.rows, layout)[0]), dtype=int))
    return rows, sm.Drivers.from_rows(rows, real.design, real.standardization)


# --- 1. Mechanism ---------------------------------------------------------------------------------------------

def test_fractions_labels_and_reproducibility(real, base):
    position = max(range(len(real.drivers.storms)), key=lambda p: len(real.drivers.rows_of(p)))
    first = sm.sample_storm(base, real.drivers, position, 500, sm.storm_rng(1, 0, sm.SCORING, position))
    again = sm.sample_storm(base, real.drivers, position, 500, sm.storm_rng(1, 0, sm.SCORING, position))
    index = real.drivers.rows_of(position)
    assert first.shape == (500, len(index))
    assert np.all((first >= 0) & (first <= 1))
    assert np.array_equal(first, again)
    labels = sm.labels_from_fractions(first, real.drivers.customers[index])
    assert labels.dtype.kind == "i" and np.all(labels >= 0) and np.all(labels <= real.drivers.customers[index])


def test_gaussian_noise_has_correlation_rho(real, base):
    """With nu = infinity, no surges, no zeros and no forecast error, logit(f) - eta is the shock with correlation rho."""
    mechanism = replace(base, nu=math.inf, pi_s=0.0, pi_u=0.0, gamma0=-60.0, kappa=0.0, rho=0.4)
    position = next(p for p in range(len(real.drivers.storms)) if len(real.drivers.rows_of(p)) >= 5)
    draws = sm.sample_storm(mechanism, real.drivers, position, 20000, sm.storm_rng(2, 0, sm.SCORING, position))
    logit = np.log(draws / (1 - draws))
    correlation = np.corrcoef(logit[:, :5].T)[np.triu_indices(5, 1)]
    assert np.allclose(correlation, 0.4, atol=0.03)
    assert np.allclose(logit.std(axis=0), mechanism.tau, rtol=0.03)


def test_zero_share_rises_with_gamma0(real, base):
    variates = real.variates(9, 4)
    shares = [float((sm.fractions(replace(base, gamma0=g), real.drivers, variates) == 0).mean()) for g in (-3, -1, 1)]
    assert shares[0] < shares[1] < shares[2]


def test_no_forecast_error_at_kappa_zero(real, base):
    """kappa_F = 0 gives PW* = PW: with no shocks, surges or zeros, f is the logistic of the index at observed PW."""
    mechanism = replace(base, kappa=0.0, tau=0.0, pi_s=0.0, pi_u=0.0, gamma0=-60.0)
    f = sm.fractions(mechanism, real.drivers, real.variates(9, 2))
    d = real.drivers
    b_w, b_o, b_a, b_h, b_n = mechanism.slopes
    eta = mechanism.beta0 + mechanism.lam * (b_w * np.maximum(d.pw - 34, 0) ** 2 / 100 + b_o * d.o50
                                             + b_a * d.log1p_a + b_h * d.h + b_n * d.log_n)
    assert np.allclose(f, sm.logistic(eta)[None, :], rtol=0, atol=1e-12)


def test_surges_are_coupled_monotonically(real, base):
    """A cell with more surprise surges contains the base's surge rows (U < pi on shared uniforms)."""
    variates = real.variates(9, 50)
    big = replace(base, delta_u=40.0, tau=0.0, gamma0=-60.0, pi_s=0.0)
    hit_base = sm.fractions(replace(big, pi_u=0.05), real.drivers, variates) > 0.999
    hit_more = sm.fractions(replace(big, pi_u=0.15), real.drivers, variates) > 0.999
    assert hit_base.any() and np.all(hit_more[hit_base]) and hit_more.sum() > hit_base.sum()
    wide = replace(base, delta_s=40.0, tau=0.0, gamma0=-60.0, pi_u=0.0)
    low = sm.fractions(replace(wide, pi_s=0.05), real.drivers, variates) > 0.999
    high = sm.fractions(replace(wide, pi_s=0.20), real.drivers, variates) > 0.999
    assert low.any() and np.all(high[low]) and high.sum() > low.sum()


def test_tail_cells_hold_noise_mean_and_variance(real, base):
    """The closed-form tau and beta0 hold the pooled mean and variance of beta0 + the non-forecast noise (shocks and
    surges, over all real rows), checked by simulation within Monte Carlo error."""
    variates = real.variates(8, 1500)
    d = real.drivers

    def level_and_noise(cell):
        shock = cell.tau * (np.sqrt(cell.rho) * sm.t_unit(variates["zs"], variates["vs"], cell.nu)[:, d.storm]
                            + np.sqrt(1 - cell.rho) * sm.t_unit(variates["zi"], variates["vi"], cell.nu))
        surge = (cell.delta_s * (variates["uj"][:, d.storm] < cell.pi_s)
                 + cell.delta_u * ((variates["uk"][:, d.storm] < cell.pi_u) & (variates["ug"] < cell.q_u) & d.weak))
        total = cell.beta0 + shock + surge
        return float(total.mean()), float(total.var())

    reference = level_and_noise(base)
    closed = base.beta0 + sc.surge_moments(base, real.weak_share, base.pi_s, base.pi_u)[0]
    assert abs(reference[0] - closed) < 0.02
    for pi_s, pi_u, nu in ((0.0, 0.0, math.inf), (base.pi_s, 0.15, base.nu), (0.20, base.pi_u, base.nu)):
        cell = sc.tail_cell_parameters(base, real.weak_share, pi_s, pi_u, nu)
        mean, variance = level_and_noise(cell)
        assert abs(mean - reference[0]) < 0.03
        assert abs(variance / reference[1] - 1) < 0.03


def test_storm_draws_are_shared_across_cells(real, base):
    """A storm's labels are identical in B0, N- (kept storms) and N+ (originals) for the same replication."""
    root, replication = 7, 3
    layout = sm.make_layout(real.rows, "rolling", sm.stream_rng(root, replication, sm.LAYOUT))
    half = sm.make_layout(real.rows, "rolling", sm.stream_rng(root, replication, sm.LAYOUT),
                          halving_rng=sm.stream_rng(root, replication, sm.LAYOUT, sm.HALVING))
    double = sm.make_layout(real.rows, "rolling", sm.stream_rng(root, replication, sm.LAYOUT), twins=True)
    found, scoring = {}, {}
    for name, current in (("B0", layout), ("N-", half), ("N+", double)):
        _, drivers = layout_drivers(real, current)
        labels = sm.draw_labels(base, drivers, root, replication, [e.roster for e in current],
                                [e.copy for e in current])
        found[name] = {(e.roster, e.copy): labels[drivers.rows_of(p)] for p, e in enumerate(current)}
        scoring[name] = {(e.roster, e.copy): sm.sample_storm(base, drivers, p, 50, sm.storm_rng(
            root, replication, sm.SCORING, e.roster, e.copy)) for p, e in enumerate(current)}
    for name in ("N-", "N+"):
        shared = [key for key in found[name] if key in found["B0"]]
        assert shared and all(np.array_equal(found[name][key], found["B0"][key]) for key in shared)
        assert all(np.array_equal(scoring[name][key], scoring["B0"][key]) for key in shared)
    twins = [key for key in found["N+"] if key[1] == 1]
    assert twins and any(not np.array_equal(found["N+"][(r, 1)], found["N+"][(r, 0)]) for r, _ in twins)


# --- 2. Layout ------------------------------------------------------------------------------------------------

def test_permuted_table_reads_and_every_row_is_eligible(real, base, tmp_path):
    layout = sm.make_layout(real.rows, "rolling", sm.stream_rng(5, 0, sm.LAYOUT))
    _, drivers = layout_drivers(real, layout)
    labels = sm.draw_labels(base, drivers, 5, 0, [e.roster for e in layout], [e.copy for e in layout])
    rows = sm.simulated_rows(real.rows, layout, labels)
    sm.write_table(tmp_path / "t.csv", rows, sm.table_fields())
    sm.write_features(tmp_path / "f.csv", rows)
    read = regression.read_table(tmp_path / "t.csv", tmp_path / "f.csv")
    assert len(read) == len(real.rows) and all(regression.exclusion_reason(row) is None for row in read)
    assert sm.table_fields() == FIELDS and len(FIELDS) == 61
    assert list(read[0])[:61] == FIELDS
    ids = [e.storm_id for e in layout]
    assert len(set(ids)) == len(ids) == 68
    decisions = {(row["storm_id"], row["decision_issued_utc"]) for row in read}
    assert len(decisions) == len(ids)
    real_counts = Counter(int(row["season"]) for row in {r["storm_id"]: r for r in real.rows}.values())
    assert Counter(e.season for e in layout) == real_counts
    assert_season_blocks(read, range(min(sm.TEST_SEASONS) - 1, max(sm.TEST_SEASONS) + 1))


def assert_season_blocks(rows, years):
    """group_rosters and forecast_design's chronology guard pass for every query season block."""
    for year in years:
        fit = [row for row in rows if int(row["season"]) < year]
        allocation_backtest.forecast_design(fit, allocation_backtest.group_rosters(rows, {year}))


def test_season_blocks_in_every_layout(real):
    rng = lambda: sm.stream_rng(13, 4, sm.LAYOUT)  # noqa: E731
    layouts = {
        "rolling": (sm.make_layout(real.rows, "rolling", rng()), range(2017, 2026)),
        "N-": (sm.make_layout(real.rows, "rolling", rng(), halving_rng=sm.stream_rng(13, 4, sm.LAYOUT, sm.HALVING)),
               range(2017, 2026)),
        "N+": (sm.make_layout(real.rows, "rolling", rng(), twins=True), range(2017, 2026)),
        "fixed": (sm.make_layout(real.rows, "fixed", rng()), (2022, 2023)),
    }
    for layout, years in layouts.values():
        rows = sm.simulated_rows(real.rows, layout, np.zeros(len(sm.layout_rows(real.rows, layout)[0]), dtype=int))
        assert_season_blocks(rows, years)


def test_twins_halving_and_fixed_sizes(real):
    rng = lambda: sm.stream_rng(11, 2, sm.LAYOUT)  # noqa: E731
    base_layout = sm.make_layout(real.rows, "rolling", rng())
    half = sm.make_layout(real.rows, "rolling", rng(), halving_rng=sm.stream_rng(11, 2, sm.LAYOUT, sm.HALVING))
    double = sm.make_layout(real.rows, "rolling", rng(), twins=True)
    seasons = Counter(e.season for e in base_layout)
    assert Counter(e.season for e in half) == {s: math.ceil(c / 2) for s, c in seasons.items()}
    assert sum(1 for _ in half) == 37
    originals = {e.roster: e.season for e in double if e.copy == 0}
    assert all(originals[e.roster] == e.season for e in double if e.copy == 1) and len(double) == 136
    rows, drivers = layout_drivers(real, double)
    by_storm = {}
    for row in rows:
        by_storm.setdefault(row["storm_id"], []).append((row["fips_code"], row["pw_peak_kt"]))
    for entry in double:
        if entry.copy == 1:
            twin = next(e for e in double if e.roster == entry.roster and e.copy == 0)
            assert by_storm[entry.storm_id] == by_storm[twin.storm_id]
    fixed = sm.make_layout(real.rows, "fixed", rng())
    counts = Counter(e.season for e in fixed)
    assert sum(counts[s] for s in sm.FIXED_TRAINING) == 39 and counts[2022] == 14 and counts[2023] == 15


# --- 4. Vectorized dispatch -----------------------------------------------------------------------------------

def test_vectorized_dispatch_matches_original():
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(300):
        counties = int(rng.integers(1, 30))
        distributions = []
        for _ in range(counties):
            k = int(rng.integers(1, 40))
            if trial % 3 == 0:
                distributions.append((rng.choice(np.r_[0.0, rng.exponential(5, 6)], size=k), np.full(k, 1 / k)))
            else:
                distributions.append((rng.exponential(rng.uniform(0.5, 20), size=k) * (rng.uniform(size=k) > 0.2),
                                      rng.dirichlet(np.ones(k))))
        budget = float(rng.uniform(0, 3) * sum(np.mean(d) for d, _ in distributions))
        shortage = float(rng.choice([2.0, 4.0, 9.0]))
        a = allocation_backtest.expected_loss_dispatch(distributions, budget=budget, shortage=shortage, idle=1.0)
        b = fast_expected_loss_dispatch(distributions, budget=budget, shortage=shortage, idle=1.0)
        worst = max(worst, float(np.max(np.abs(a - b))))
    assert worst < 1e-12


# --- Calibration helpers --------------------------------------------------------------------------------------

def test_real_targets_match_the_plan(real):
    targets = real.targets()
    assert targets["binding_25"] == pytest.approx(29 / 51)
    assert [round(targets[f"binding_{k}"] * 51) for k in (10, 50, 100)] == [39, 20, 18]
    expected = {"zero_share": 0.179, "median_fraction": 0.0255, "p90_fraction": 0.635, "icc": 0.325, "r2": 0.31,
                "surprise_share": 0.047}
    for name, value in expected.items():
        assert targets[name] == pytest.approx(value, abs=0.0051 if name != "median_fraction" else 0.0005)


def test_ridge_replica_matches_the_pipeline(real):
    rows = real.rows
    x = regression.Design().matrix(rows)
    select = np.arange(len(rows)) < 900
    weights = regression.storm_weights([row["storm_id"] for row, keep in zip(rows, select) if keep])
    target = np.random.default_rng(1).uniform(size=select.sum()) * 0.3
    for alpha in regression.ALPHAS:
        expected, _ = allocation_backtest.ridge_fraction_forecast(x[select], target, weights, None, x[~select],
                                                                 {"alpha": alpha})
        got = sm.RidgeSplit(x[select], weights, (alpha,)).predict(target[None, :], x[~select], alpha)[0]
        assert np.max(np.abs(expected - got)) < 1e-12


def test_copula_likelihood_and_gradient():
    rng = np.random.default_rng(3)
    theta = np.r_[0.1, 0.2, -0.1, 0.3, -0.2, 0.1, 0.05, -0.1, 0.4]
    for n in (1, 2, 7):
        x1 = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
        u = rng.standard_normal(n)
        value, gradient = sc.copula_objective(theta, x1, u, np.zeros(n, dtype=int), 1)
        rho = 1 / (1 + math.exp(-theta[8]))
        sigma = np.exp(x1 @ theta[4:8])
        covariance = np.diag(sigma) @ ((1 - rho) * np.eye(n) + rho) @ np.diag(sigma)
        assert -value * n == pytest.approx(multivariate_normal(x1 @ theta[:4], covariance).logpdf(u), abs=1e-10)
        numeric = [(sc.copula_objective(theta + e, x1, u, np.zeros(n, dtype=int), 1)[0]
                    - sc.copula_objective(theta - e, x1, u, np.zeros(n, dtype=int), 1)[0]) / 2e-6
                   for e in np.eye(9) * 1e-6]
        assert np.max(np.abs(np.array(numeric) - gradient)) < 1e-6


def test_constant_tables_have_no_icc_or_r2(real):
    values = real.simulated_summaries.evaluate(np.zeros((1, len(real.rows))))
    assert np.isnan(values["icc"][0]) and np.isnan(values["r2"][0])


def test_copula_objective_is_finite_at_extreme_correlation():
    x1 = np.column_stack([np.ones(5), np.arange(5.0)])
    theta = np.r_[0.0, 0.1, -0.5, 0.0, 40.0]
    value, gradient = sc.copula_objective(theta, x1, np.linspace(-1, 1, 5), np.zeros(5, dtype=int), 1)
    assert np.isfinite(value) and np.all(np.isfinite(gradient))


def test_surprise_created_share(real, base):
    variates = real.variates(8, 20)
    share = sc.surprise_created_share(real, base, variates)
    assert 0 < share < 1
    assert sc.surprise_created_share(real, replace(base, pi_u=0.0), variates) == 0
