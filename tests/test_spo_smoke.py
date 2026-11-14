"""Fast end-to-end runs of both SPO+ experiments on the synthetic rebuilt schema."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyepo")

from storm_join import spo_continuous, spo_plus  # noqa: E402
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


def test_spo_plus_grid_experiment_runs(county_storm_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(spo_plus, "EPOCHS", (3,))
    monkeypatch.setattr(spo_plus, "LEARNING_RATES", (0.01,))
    monkeypatch.setattr(spo_plus, "L2_PENALTIES", (0.0,))
    spo_plus.run(county_storm_csv, tmp_path)
    summary = json.loads((tmp_path / "spo_plus_summary.json").read_text())
    assert set(summary["models"]) == {"knn", "tree", "rf", "ridge", "spo_plus", "size_only"}
    test = summary["benchmarks"]["test"]
    assert test["unconditional_loss"] >= test["oracle_loss"] - 1e-9


def test_spo_continuous_experiment_runs(county_storm_csv, monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.setattr(spo_continuous, "CHECKPOINTS", (2,))
    monkeypatch.setattr(spo_continuous, "LEARNING_RATES", (0.01,))
    monkeypatch.setattr(spo_continuous, "L2_PENALTIES", (0.0,))
    report, grid, history, storms = spo_continuous.compare(county_storm_csv)
    assert set(report["models"]) == {"mse", "spo_plus"}
    assert report["benchmarks"]["test"]["unconditional_loss"] >= report["benchmarks"]["test"]["oracle_loss"] - 1e-9


def test_grid_oracle_ties_survive_rounding_noise():
    """Mathematically tied plans follow the documented rule even when float sums differ by an ulp."""
    oracle = CrewGridOracle(2, budget=0.75, step=0.25)
    oracle.setObj(np.array([-1.0, -1.0 + 3e-16, 0.25, -1.0, -1.0, 0.25]))
    solution, objective = oracle.solve()
    assert solution.reshape(2, 3).sum(axis=1).tolist() == [2, 1]  # later counties get the fewest blocks
    assert objective == pytest.approx(-3.0)


def test_training_history_labels_losses_by_completed_steps(county_storm_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(spo_plus, "EPOCHS", (3,))
    monkeypatch.setattr(spo_plus, "LEARNING_RATES", (0.01,))
    monkeypatch.setattr(spo_plus, "L2_PENALTIES", (0.0,))
    spo_plus.run(county_storm_csv, tmp_path)
    import csv
    with (tmp_path / "spo_plus_training.csv").open() as stream:
        refit = [row for row in csv.DictReader(stream) if row["phase"] == "refit"]
    assert [int(row["steps"]) for row in refit] == [0, 1, 2, 3]
