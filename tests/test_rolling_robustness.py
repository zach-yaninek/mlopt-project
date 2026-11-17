import csv
import json

import numpy as np
import pytest

from storm_join import rolling_robustness as rr
from storm_join.rolling_evaluation import POLICIES


def write_storms(path, storms, setting="primary"):
    """Write a rolling_storms.csv with every policy's loss; ``storms`` maps ids to (losses, oracle, fleet, demand)."""
    fields = ["setting", "storm_id", "storm_name", "season", "scored_counties", "fleet", "realized_demand",
              "oracle_loss", *(f"{name}_loss" for name in POLICIES)]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for storm_id, (losses, oracle, fleet, demand) in storms.items():
            writer.writerow({"setting": setting, "storm_id": storm_id, "storm_name": storm_id.lower(),
                             "season": 2020, "scored_counties": 3, "fleet": fleet, "realized_demand": demand,
                             "oracle_loss": oracle, **{f"{name}_loss": value for name, value in zip(POLICIES, losses)}})


def losses_for(anchor, others):
    """A loss row: the covariate-free loss first, then one value for every other policy."""
    row = np.full(len(POLICIES), float(others))
    row[POLICIES.index("unconditional")] = anchor
    return row


def test_prescriptiveness_pools_mean_losses_and_weights_storms():
    losses = np.array([losses_for(10, 4), losses_for(2, 3)])
    oracle = np.array([0.0, 1.0])
    p = rr.prescriptiveness(losses, oracle)
    # Mean covariate-free loss 6, policy 3.5, oracle 0.5: P = (6 - 3.5) / (6 - 0.5).
    assert p[POLICIES.index("ridge")] == pytest.approx(2.5 / 5.5)
    assert p[POLICIES.index("unconditional")] == 0
    weighted = rr.prescriptiveness(losses, oracle, weights=[1, 0])
    assert weighted[POLICIES.index("ridge")] == pytest.approx(0.6)
    assert np.isnan(rr.prescriptiveness(np.array([losses_for(1, 1)]), np.array([1.0]))).all()


def test_storm_scale_normalization_bounds_each_storm():
    # Equal scales leave pooled P unchanged; a storm with no fleet and no demand gets no weight.
    losses = np.array([losses_for(10, 4), losses_for(2, 3), losses_for(0, 0)])
    oracle = np.array([0.0, 1.0, 0.0])
    fleet, demand = np.array([5.0, 5.0, 0.0]), np.array([2.0, 5.0, 0.0])
    report = rr.normalized_report(losses, oracle, fleet, demand)
    pooled = rr.prescriptiveness(losses[:2], oracle[:2])[POLICIES.index("ridge")]
    assert report["by_storm_scale"]["policies"]["ridge"]["value"] == pytest.approx(pooled)
    assert report["by_storm_scale"]["storms_without_weight"] == 1
    # By covariate-free loss, the second storm (L0 = 2) weighs five times the first (L0 = 10).
    by_anchor = report["by_covariate_free_loss"]["policies"]["ridge"]["value"]
    assert by_anchor == pytest.approx((6 / 10 - 1 / 2) / (10 / 10 + 1 / 2))
    assert report["binding_storms"] == 0
    assert report["against_covariate_free"]["all"]["ridge"] == {"wins": 1, "ties": 1, "losses": 1}


def test_leave_one_out_matches_direct_recomputation_and_finds_sign_flips():
    rng = np.random.default_rng(3)
    losses = rng.uniform(1, 10, size=(6, len(POLICIES)))
    losses[:, POLICIES.index("unconditional")] += 5
    oracle = rng.uniform(0, 1, size=6)
    # One storm decides quantile against Ridge.
    losses[0, POLICIES.index("quantile")] = 0.5
    losses[0, POLICIES.index("ridge")] = 9.0
    losses[1:, POLICIES.index("quantile")] = losses[1:, POLICIES.index("ridge")] + 0.2
    storms = [{"storm_id": f"AL0{i}2020", "storm_name": f"s{i}", "season": 2020} for i in range(6)]
    summary, rows = rr.leave_one_out(storms, losses, oracle)
    for i, row in enumerate(rows):
        keep = np.arange(6) != i
        expected = rr.prescriptiveness(losses[keep], oracle[keep])
        assert row["ridge"] == pytest.approx(expected[POLICIES.index("ridge")])
    assert summary["pairs"]["quantile-ridge"]["full"] > 0
    assert summary["pairs"]["quantile-ridge"]["sign_flips"] == ["s0"]


def test_report_end_to_end_with_a_saved_refit(tmp_path):
    rng = np.random.default_rng(7)
    storms = {}
    for i in range(5):
        row = rng.uniform(2, 8, size=len(POLICIES))
        row[POLICIES.index("unconditional")] = 12 + i
        storms[f"AL0{i}2020"] = (row, float(i) / 2, 6.0, 4.0 + 3 * i)
    write_storms(tmp_path / "rolling_storms.csv", storms)
    data = rr.load_storms(tmp_path / "rolling_storms.csv")
    setting, rows = rr.setting_report(data["primary"])
    assert setting["test_storms"] == 5 and len(rows) == 5
    assert len(setting["without_most_influential"]) == rr.INFLUENTIAL + 1
    # A refit that scores one storm fewer is read back; one that scores a different set is refused.
    refit = tmp_path / "leave_out" / "AL042020"
    refit.mkdir(parents=True)
    write_storms(refit / "rolling_storms.csv", {k: v for k, v in storms.items() if k != "AL042020"})
    report = rr.refit_report(data["primary"], tmp_path / "leave_out")
    assert report["AL042020"]["scoring_only"]["policies"]["ridge"]["value"] == pytest.approx(
        report["AL042020"]["refit"]["policies"]["ridge"]["value"])
    write_storms(refit / "rolling_storms.csv", {k: v for k, v in storms.items() if k != "AL002020"})
    with pytest.raises(ValueError, match="scored different storms"):
        rr.refit_report(data["primary"], tmp_path / "leave_out")


def test_finite_makes_reports_valid_json():
    assert json.loads(json.dumps(rr.finite({"a": [float("nan"), 1.0], "b": float("inf")}))) == {"a": [None, 1.0],
                                                                                                 "b": None}
