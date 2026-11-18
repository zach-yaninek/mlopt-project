"""Fast end-to-end runs of both SPO+ experiments on the synthetic rebuilt schema."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyepo")

from storm_join import regression, spo_continuous, spo_plus  # noqa: E402
from storm_join.spo_oracle import CrewGridOracle, marginal_costs  # noqa: E402


def test_expected_marginal_costs_match_expected_loss_increments():
    rng = np.random.default_rng(0)
    fractions = rng.uniform(0, 0.2, 30)
    weights = rng.dirichlet(np.ones(30), size=3)
    customers = np.array([20_000.0, 150_000.0, 900.0])
    costs = spo_plus.expected_marginal_costs(weights, fractions, customers)
    grid = np.arange(costs.shape[1] + 1) * spo_plus.STEP
    for row, served in enumerate(customers):
        demand = fractions * served / spo_plus.CUSTOMERS_PER_CREW
        loss = np.array([weights[row] @ (4 * np.maximum(demand - z, 0) + np.maximum(z - demand, 0)) for z in grid])
        np.testing.assert_allclose(np.cumsum(costs[row]), loss[1:] - loss[0], atol=1e-9)
    assert costs.shape == (3, int(spo_plus.FLEET_BUDGET / spo_plus.STEP))
    np.testing.assert_allclose(costs[1], weights[1] @ marginal_costs(fractions * 150.0))


C3 = regression.CANDIDATES[regression.ADOPTED_CANDIDATE]


@pytest.mark.parametrize("design", [None, regression.ORIGINAL])
def test_spo_plus_grid_experiment_runs(county_storm_csv, candidate_features_csv, tmp_path, monkeypatch, design):
    monkeypatch.setattr(spo_plus, "MAX_EPOCHS", 3)
    monkeypatch.setattr(spo_plus, "REPORTED_CHECKPOINTS", (2,))
    spo_plus.run(county_storm_csv, tmp_path, design=design, features_path=candidate_features_csv)
    summary = json.loads((tmp_path / "spo_plus_summary.json").read_text())
    assert set(summary["models"]) == {"knn", "tree", "rf", "ridge", "least_squares", "spo_plus", "size_only"}
    parameters = summary["models"]["spo_plus"]["parameters"]
    assert parameters["steps_taken"] == 3 and 0 <= parameters["best_steps"] <= 3 and parameters["stopped_by"] == "cap"
    assert set(summary["by_fleet_regime"]["test"]) == {"binding", "slack"}
    test = summary["benchmarks"]["test"]
    assert test["unconditional_loss"] >= test["oracle_loss"] - 1e-9
    if design is None:
        # The adopted design, as in the fixed-split backtest: Ridge, least squares and SPO+ take its linear extras,
        # the neighbor comparators its neighbor extras, and the subtitle no longer calls the test held out.
        linear = [*regression.FEATURE_NAMES, *C3.linear]
        assert summary["linear_model"]["feature_names"] == linear
        assert len(summary["linear_model"]["coefficients"][0]) == len(linear) == 13
        assert summary["design"]["feature_names"] == {"linear": linear,
                                                      "neighbor": [*regression.FEATURE_NAMES, *C3.neighbor]}
        assert {summary["design"]["forecast_policies"][name] for name in ("ridge", "least_squares", "spo_plus")} == {
            "linear"}
        assert summary["provenance"]["features_read"] and "held-out" not in summary["plot_subtitle"]
    else:
        # The pre-adoption run keeps its format: the 11 base features, no design block, a held-out test.
        assert summary["linear_model"]["feature_names"] == list(regression.FEATURE_NAMES)
        assert len(summary["linear_model"]["coefficients"][0]) == len(regression.FEATURE_NAMES) == 11
        assert "design" not in summary and "provenance" not in summary
        assert summary["plot_subtitle"].endswith("· held-out test")


@pytest.mark.parametrize("design", [None, regression.ORIGINAL])
def test_spo_continuous_experiment_runs(county_storm_csv, candidate_features_csv, monkeypatch, design):
    pytest.importorskip("numba")
    monkeypatch.setattr(spo_continuous, "CHECKPOINTS", (2, 4))
    monkeypatch.setattr(spo_continuous, "LEARNING_RATES", (0.001,))
    report, grid, history, storms = spo_continuous.compare(county_storm_csv, design=design,
                                                           features_path=candidate_features_csv)
    assert set(report["models"]) == {"mse", "spo_plus"}
    features = list(regression.FEATURE_NAMES) + ([] if design else list(C3.linear))
    assert report["linear_model"]["feature_names"] == features
    assert len(report["linear_model"]["estimates"]["spo_plus"]["coefficients"][0]) == len(features)
    assert ("design" in report) == ("provenance" in report) == (design is None)
    assert report["benchmarks"]["test"]["unconditional_loss"] >= report["benchmarks"]["test"]["oracle_loss"] - 1e-9
    for split in ("validation", "test"):
        regimes = report["by_fleet_regime"][split]
        assert set(regimes) == {"binding", "slack"}
        scored = [row for row in storms if row["split"] == split and row["scored_counties"]]
        assert regimes["binding"]["storms"] == sum(row["oracle_loss"] > 0 for row in scored)
        assert regimes["binding"]["storms"] + regimes["slack"]["storms"] == len(scored)


def test_grid_oracle_ties_survive_rounding_noise():
    """Mathematically tied plans follow the documented rule even when float sums differ by an ulp."""
    oracle = CrewGridOracle(2, budget=0.75, step=0.25)
    oracle.setObj(np.array([-1.0, -1.0 + 3e-16, 0.25, -1.0, -1.0, 0.25]))
    solution, objective = oracle.solve()
    assert solution.reshape(2, 3).sum(axis=1).tolist() == [2, 1]  # later counties get the fewest blocks
    assert objective == pytest.approx(-3.0)


def test_training_history_labels_losses_by_completed_steps(county_storm_csv, candidate_features_csv, tmp_path,
                                                          monkeypatch):
    monkeypatch.setattr(spo_plus, "MAX_EPOCHS", 3)
    monkeypatch.setattr(spo_plus, "REPORTED_CHECKPOINTS", ())
    spo_plus.run(county_storm_csv, tmp_path, features_path=candidate_features_csv)
    import csv
    with (tmp_path / "spo_plus_training.csv").open() as stream:
        refit = [row for row in csv.DictReader(stream) if row["phase"] == "refit"]
    assert [int(row["steps"]) for row in refit] == [0, 1, 2, 3]


def test_untrained_spo_plus_reproduces_the_unconditional_plan(tmp_path):
    """An untrained model scores P = 0 even when tied crews decide most of the plan."""
    import csv

    from conftest import FIELDS, synthetic_rows
    from storm_join import regression
    from storm_join.allocation_backtest import forecast_design, forecast_rosters

    path = tmp_path / "county_storm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(synthetic_rows(seed=3, counties_per_storm=30))
    eligible, _, _ = regression.load_splits(path)
    rosters = forecast_rosters(path, regression.SPLIT_YEARS["validation"])
    block = spo_plus.DecisionBlock.build(rosters, eligible["validation"])
    (_, _, prior, crews), _ = forecast_design(eligible["train"], rosters)
    model = spo_plus.initialize_linear(eligible["train"], block.features.shape[1])
    untrained = spo_plus.linear_dispatch(model, spo_plus.fit_scaler(block), block)
    benchmark = spo_plus.unconditional_grid_dispatch(prior, crews, block)
    np.testing.assert_array_equal(untrained, benchmark)
    per_storm = np.add.reduceat(benchmark, block.offsets[:-1])
    assert np.any(np.isclose(per_storm, spo_plus.FLEET_BUDGET))  # the fleet binds, so ties matter
    assert len(set(np.round(benchmark, 6))) > 1  # and identical counties receive different crews


def test_training_stops_once_the_surrogate_plateaus(monkeypatch):
    monkeypatch.setattr(spo_plus, "PATIENCE", 3)
    falling = [{"spo_plus_loss": value} for value in (5.0, 4.0, 3.0, 2.0, 1.0)]
    flat = [{"spo_plus_loss": value} for value in (5.0, 4.0, 3.0, 3.0, 3.0, 2.9999)]
    transient = [{"spo_plus_loss": value} for value in (1.0, 1.4, 1.3, 1.35, 1.32, 1.31)]
    zero = [{"spo_plus_loss": value} for value in (1.0, 0.5, 0.0, 0.0, 0.0, 0.0)]
    assert not spo_plus.converged(falling) and spo_plus.converged(flat)
    assert not spo_plus.converged(transient)  # still above its start: Adam's transient, not convergence
    assert spo_plus.converged(zero)


def test_least_squares_costs_solve_the_weighted_normal_equations(county_storm_csv):
    from storm_join import regression
    from storm_join.allocation_backtest import forecast_rosters

    eligible, _, _ = regression.load_splits(county_storm_csv)
    rosters = forecast_rosters(county_storm_csv, regression.SPLIT_YEARS["train"])
    block = spo_plus.DecisionBlock.build(rosters, eligible["train"])
    scaler, coefficients = spo_plus.least_squares_costs(block)
    rows = block.labeled
    design = np.column_stack([np.ones(int(rows.sum())), scaler.transform(block.features[rows])])
    storms = [storm for storm, counties in block.rosters.items() for _ in counties]
    weights = regression.storm_weights(np.array(storms)[rows].tolist())
    residual = np.vstack(block.costs)[rows] - design @ coefficients
    np.testing.assert_allclose(design.T @ (weights[:, None] * residual), 0, atol=1e-9)
    assert coefficients.shape == (design.shape[1], int(spo_plus.FLEET_BUDGET / spo_plus.STEP))


def test_unconverged_spo_plus_checkpoints_are_not_selected():
    trained = ([{"steps": 0, "training_loss": 1.0}, {"steps": 2, "training_loss": 0.95}, {"steps": 4, "training_loss": 0.9}],
               [({"epochs": 2, "mean_realized_storm_loss": 8.0}, "slow2"), ({"epochs": 4, "mean_realized_storm_loss": 7.5}, "slow4")])
    transient = ([{"steps": 0, "training_loss": 1.0}, {"steps": 2, "training_loss": 1.6}, {"steps": 4, "training_loss": 1.3}],
                 [({"epochs": 2, "mean_realized_storm_loss": 9.0}, "fast2"), ({"epochs": 4, "mean_realized_storm_loss": 7.0}, "fast4")])
    kept = spo_continuous.trained_checkpoints("spo_plus", [trained, transient])
    assert [plan for _, plan in kept] == ["slow2", "slow4"]  # the untrained run cannot win on validation
    assert all(row["surrogate_not_below_start"] is False for row, _ in kept)
    mse = spo_continuous.trained_checkpoints("mse", [transient])
    assert [plan for _, plan in mse] == ["fast2", "fast4"] and all("surrogate_not_below_start" in row for row, _ in mse)
    fallback = spo_continuous.trained_checkpoints("spo_plus", [transient])
    assert [plan for _, plan in fallback] == ["fast4"] and fallback[0][0]["surrogate_not_below_start"] is True
