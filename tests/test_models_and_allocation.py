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


def test_regression_learns_and_reports_both_scales(county_storm_csv, candidate_features_csv, tmp_path):
    metrics = regression.run(county_storm_csv, tmp_path, features_path=candidate_features_csv)  # the adopted design
    assert metrics["feature_names"] == [*regression.FEATURE_NAMES, *regression.CANDIDATES["C3"].linear]
    test = metrics["test"]
    assert set(test["fraction"]["storm_balanced"]) == {"ridge", "lasso", "elastic_net", "intercept_only"}
    assert test["fraction"]["storm_balanced"]["ridge"]["rmse"] < test["fraction"]["storm_balanced"]["intercept_only"]["rmse"]
    with (tmp_path / "regression_predictions.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["ridge_predicted_excess_customers_out"]) == pytest.approx(
        float(row["ridge_predicted_fraction_out"]) * float(row["customers_served"]))
    grid = metrics["validation_penalty_grid"]["ridge"]
    chosen = min(grid, key=lambda item: item["storm_balanced_rmse"])
    assert metrics["selected_parameters"]["ridge"] == chosen["parameters"]  # selection is in customers out
    assert set(metrics["capped_fraction_rows"]) == {"train", "validation", "test"}


def test_neighbor_scenarios_rescale_to_query_customers(county_storm_csv, candidate_features_csv, tmp_path):
    metrics = neighbor_prediction.run(county_storm_csv, tmp_path, features_path=candidate_features_csv)
    assert metrics["feature_names"] == [*regression.FEATURE_NAMES, *regression.CANDIDATES["C3"].neighbor]
    assert metrics["design"]["neighbor_weights_written"] is True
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
            assert float(row["scenario_excess_customers_out"]) == pytest.approx(float(row["scenario_fraction_out"]) * served)
            mass, mean = totals.get(key, (0.0, 0.0))
            totals[key] = (mass + weight, mean + weight * float(row["scenario_excess_customers_out"]))
    for (split, storm, fips, model), (mass, mean) in totals.items():
        assert mass == pytest.approx(1)
        assert mean == pytest.approx(float(predictions[split, storm, fips][f"{model}_predicted_excess_customers_out"]))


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


def test_expected_loss_ties_share_the_fleet_in_proportion():
    small = (np.array([100.0]), np.array([1.0]))
    large = (np.array([500.0]), np.array([1.0]))
    allocation = allocation_backtest.expected_loss_dispatch([small, large], budget=24)
    assert allocation.tolist() == pytest.approx([4.0, 20.0])
    same = (np.array([0.0, 10.0]), np.array([0.1, 0.9]))
    equal = allocation_backtest.expected_loss_dispatch([same, same, same], budget=6)
    assert equal.tolist() == pytest.approx([2.0, 2.0, 2.0])  # identical counties get identical crews
    reordered = allocation_backtest.expected_loss_dispatch([large, small], budget=24)
    assert reordered.tolist() == pytest.approx([20.0, 4.0])


def test_benchmarks_are_covariate_free_and_size_only():
    rosters = {"AL01": [{}, {}], "AL02": [{}]}
    crews, prior = np.array([0.0, 2.0, 8.0]), np.array([0.2, 0.3, 0.5])
    plan = allocation_backtest.unconditional_dispatch(crews, prior, rosters)
    assert plan.tolist() == pytest.approx([8.0, 8.0, 8.0])  # every county plans for the 0.8 quantile
    fractions = np.array([0.0, 0.01, 0.04])
    customers = np.array([100_000.0, 1_000_000.0, 50_000.0])
    sized = allocation_backtest.size_only_dispatch(fractions, prior, rosters, customers)
    assert sized.tolist() == pytest.approx([25 * 4 / 44, 25 * 40 / 44, 2.0])


@pytest.mark.parametrize("design", ["adopted", "original"])
def test_allocation_backtest_runs_with_python_solver(county_storm_csv, candidate_features_csv, tmp_path, design):
    allocation_backtest.run(county_storm_csv, tmp_path, solver="python", design=design,
                            features_path=candidate_features_csv)
    summary = json.loads((tmp_path / "expected_allocation_summary.json").read_text())
    assert summary["assumptions"]["solver"] == "python"
    assert ("design" in summary) == ("provenance" in summary) == (design == "adopted")
    test = summary["benchmarks"]["test"]
    assert test["unconditional_loss"] >= test["oracle_loss"]
    with (tmp_path / "expected_allocation_counties.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(summary["models"]) == {"knn", "tree", "rf", "ridge", "size_only"}
    for policy in ("knn", "tree", "rf", "ridge", "size_only", "unconditional", "oracle"):
        per_storm = {}
        for row in rows:
            per_storm[row["storm_id"]] = per_storm.get(row["storm_id"], 0) + float(row[f"{policy}_crews"])
        assert max(per_storm.values()) <= allocation_backtest.FLEET_BUDGET + 1e-8


def test_customers_served_is_the_median_of_three_estimates(tmp_path):
    import gzip

    from storm_join.build import read_customers

    mcc = {"10001": 50_000, "10002": 5_000, "10003": 20_000,  # agreeing counties: 0.5 customers per person
           "37129": 2_544, "37141": 30_000, "48201": 1_827_686, "51530": 1}
    totals = {"10001": 50_000, "10002": 5_000, "10003": 20_000,
              "37129": 95_000, "37141": 281_637, "48201": 1_344_930, "12086": 1_809_376}
    population = {"10001": 100_000, "10002": 10_000, "10003": 40_000, "37129": 200_000, "37141": 52_217,
                  "48201": 4_092_459, "12086": 2_496_435, "51530": 6_650, "13121": 920_581}
    (tmp_path / "aux").mkdir()
    (tmp_path / "aux" / "MCC.csv").write_text("County_FIPS,Customers\n" + "".join(f"{f},{v}\n" for f, v in mcc.items()))
    with gzip.open(tmp_path / "county_day_2024.csv.gz", "wt") as stream:
        stream.write("fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers\n")
        stream.write("".join(f"{f},2024-07-01,96,0,0,10,{v}\n" for f, v in totals.items()))
    customers, source = read_customers(tmp_path, population, population)
    assert customers["37129"] == 95_000 and source["37129"] == "eaglei_total_customers_2024_2025"  # MCC far too low
    assert customers["37141"] == 30_000 and source["37141"] == "eaglei_aux:MCC.csv"  # 2024 total far too high
    assert customers["48201"] == 1_827_686  # both counts below the population estimate: the larger count
    assert customers["12086"] == 1_809_376  # a lone count within a factor of 3 of the estimate stands
    assert customers["51530"] == 3_325 and source["51530"] == "population_2010_x_0.500"  # a lone count of 1 does not
    assert customers["13121"] == 460_290 and source["13121"] == "population_2010_x_0.500"  # no count at all


def test_labels_are_capped_at_customers_served():
    from storm_join.regression import capped_excess

    row = {"peak_excess_customers_out": "1774213", "customers_served": "951391"}
    assert capped_excess(row) == 951_391
    assert capped_excess({**row, "peak_excess_customers_out": "5000"}) == 5_000
