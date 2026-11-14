"""Forecast models and allocation code on a synthetic table in the rebuilt schema."""

import csv
import json

import numpy as np
import pytest
from scipy.optimize import linprog

from storm_join import allocation_backtest, neighbor_prediction, regression


def test_exclusions_and_fraction_target(county_storm_csv):
    eligible, audit, outside = regression.load_splits(county_storm_csv)
    assert outside == 0
    assert all(audit[split]["excluded_rows"]["untracked_county"] > 0 for split in audit)
    rows = eligible["train"]
    _, customers, weights = regression.modeling_arrays(rows)
    fraction = regression.fraction_out(customers, regression.exposure_array(rows))
    assert np.all((0 <= fraction) & (fraction <= 1))
    assert np.isclose(weights.sum(), 1)


def test_regression_learns_and_reports_both_scales(county_storm_csv, tmp_path):
    metrics = regression.run(county_storm_csv, tmp_path)
    test = metrics["test"]
    assert set(test["fraction"]["storm_balanced"]) == {"ridge", "lasso", "elastic_net", "intercept_only"}
    assert test["fraction"]["storm_balanced"]["ridge"]["rmse"] < test["fraction"]["storm_balanced"]["intercept_only"]["rmse"]
    with (tmp_path / "regression_predictions.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["ridge_predicted_peak_customers_out"]) == pytest.approx(
        float(row["ridge_predicted_fraction_out"]) * float(row["customers_served"]))


def test_neighbor_scenarios_rescale_to_query_customers(county_storm_csv, tmp_path):
    metrics = neighbor_prediction.run(county_storm_csv, tmp_path)
    assert metrics["test"]["fraction"]["storm_balanced"]["rf"]["rmse"] < 0.2
    predictions = {}
    with (tmp_path / "neighbor_predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            predictions[row["split"], row["storm_id"], row["fips_code"]] = row
    totals = {}
    with (tmp_path / "neighbor_weights.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = (row["split"], row["query_storm_id"], row["query_fips_code"], row["model"])
            weight = float(row["weight"])
            served = float(predictions[key[:3]]["customers_served"])
            assert float(row["scenario_peak_customers_out"]) == pytest.approx(float(row["scenario_fraction_out"]) * served)
            mass, mean = totals.get(key, (0.0, 0.0))
            totals[key] = (mass + weight, mean + weight * float(row["scenario_peak_customers_out"]))
    for (split, storm, fips, model), (mass, mean) in totals.items():
        assert mass == pytest.approx(1)
        assert mean == pytest.approx(float(predictions[split, storm, fips][f"{model}_predicted_peak_customers_out"]))


def reference_dispatch(distributions, budget, shortage=4, idle=1):
    """Solve the expected-loss LP with HiGHS for comparison."""
    n = len(distributions)
    sizes = [len(demand) for demand, _ in distributions]
    m = sum(sizes)
    cost = np.zeros(n + 2 * m)
    rows, rhs = [], []
    offset = n
    for county, (demand, probability) in enumerate(distributions):
        for j, (d, p) in enumerate(zip(demand, probability)):
            u, v = offset + j, offset + m + j
            cost[u], cost[v] = shortage * p, idle * p
            short = np.zeros(n + 2 * m); short[county] = -1; short[u] = -1
            rows.append(short); rhs.append(-d)  # u >= d - z
            spare = np.zeros(n + 2 * m); spare[county] = 1; spare[v] = -1
            rows.append(spare); rhs.append(d)  # v >= z - d
        offset += len(demand)
    fleet = np.zeros(n + 2 * m); fleet[:n] = 1
    rows.append(fleet); rhs.append(budget)
    result = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(0, None)] * (n + 2 * m), method="highs")
    assert result.success
    return result.fun


def expected_loss(allocation, distributions, shortage=4, idle=1):
    return sum(
        probability @ (shortage * np.maximum(demand - z, 0) + idle * np.maximum(z - demand, 0))
        for z, (demand, probability) in zip(allocation, distributions)
    )


@pytest.mark.parametrize("seed", range(40))
def test_expected_loss_dispatch_is_exact(seed):
    rng = np.random.default_rng(seed)
    distributions = []
    for _ in range(rng.integers(1, 6)):
        support = rng.integers(1, 7)
        demand = np.round(rng.choice([rng.uniform(0, 20, support), rng.integers(0, 6, support).astype(float)]), 3)
        probability = rng.dirichlet(np.ones(support))
        distributions.append((demand, probability))
    budget = float(rng.choice([0.0, 2.5, 10.0, 25.0, 200.0]))
    allocation = allocation_backtest.expected_loss_dispatch(distributions, budget=budget)
    assert allocation.sum() <= budget + 1e-9 and np.all(allocation >= 0)
    assert expected_loss(allocation, distributions) == pytest.approx(reference_dispatch(distributions, budget), abs=1e-7)


def test_expected_loss_ties_prefer_larger_expected_demand():
    small = (np.array([100.0]), np.array([1.0]))
    large = (np.array([500.0]), np.array([1.0]))
    allocation = allocation_backtest.expected_loss_dispatch([small, large], budget=25)
    assert allocation.tolist() == [0.0, 25.0]


def test_allocation_backtest_runs_with_python_solver(county_storm_csv, tmp_path):
    allocation_backtest.run(county_storm_csv, tmp_path, solver="python")
    summary = json.loads((tmp_path / "expected_allocation_summary.json").read_text())
    assert summary["assumptions"]["solver"] == "python"
    test = summary["benchmarks"]["test"]
    assert test["unconditional_loss"] >= test["oracle_loss"]
    with (tmp_path / "expected_allocation_counties.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for policy in ("knn", "tree", "rf", "ridge", "unconditional", "oracle"):
        per_storm = {}
        for row in rows:
            per_storm[row["storm_id"]] = per_storm.get(row["storm_id"], 0) + float(row[f"{policy}_crews"])
        assert max(per_storm.values()) <= allocation_backtest.FLEET_BUDGET + 1e-8
