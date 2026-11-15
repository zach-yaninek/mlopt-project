"""Rolling-origin evaluation on the synthetic rebuilt-schema table."""

import csv
import json
from collections import defaultdict

import numpy as np
import pytest

pytest.importorskip("scipy")
from storm_join import rolling_evaluation  # noqa: E402


@pytest.fixture
def evaluated(county_storm_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "GRIDS", {
        "knn": [{"k": 5}, {"k": 10}],
        "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
        "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
    })
    monkeypatch.setattr(rolling_evaluation, "SCENARIO_STORMS", (3, None))
    monkeypatch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1, 2))
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 40)
    summary = rolling_evaluation.run(county_storm_csv, tmp_path, seasons=(2023, 2024))
    return summary, tmp_path


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_every_setting_and_policy_is_scored(evaluated):
    summary, output = evaluated
    assert summary["test_seasons"] == [2023, 2024]
    names = [setting.name for setting in rolling_evaluation.all_settings()]
    assert list(summary["settings_results"]) == names
    for name in names:
        result = summary["settings_results"][name]
        assert result["test_storms"] == 6
        assert set(result["policies"]) == set(rolling_evaluation.POLICIES)
        assert result["policies"]["unconditional"]["prescriptiveness"] == pytest.approx(0)
    assert json.loads((output / "rolling_summary.json").read_text())["test_seasons"] == [2023, 2024]
    for season, choices in summary["selections"].items():
        assert choices["storms"] in (3, None) and choices["gamma"] in (1, 2)


def test_losses_respect_the_oracle_and_fleets_are_feasible(evaluated):
    _, output = evaluated
    storms = read(output / "rolling_storms.csv")
    for row in storms:
        if int(row["scored_counties"]):
            for name in rolling_evaluation.POLICIES:
                assert float(row[f"{name}_loss"]) >= float(row["oracle_loss"]) - 1e-6
    fleets = {(row["season"], row["storm_id"]): float(row["fleet"]) for row in storms if row["setting"] == "primary"}
    totals = defaultdict(lambda: defaultdict(float))
    for row in read(output / "rolling_counties.csv"):
        for name in rolling_evaluation.POLICIES:
            totals[row["season"], row["storm_id"]][name] += float(row[f"{name}_crews"])
    for key, sums in totals.items():
        for name, total in sums.items():
            assert total <= fleets[key] + 1e-6, (key, name)
    fixed = [row for row in storms if row["setting"].startswith("fixed_25")]
    assert {float(row["fleet"]) for row in fixed} == {25.0}


def test_frontier_and_integer_versions(evaluated):
    summary, output = evaluated
    frontier = summary["frontier"]
    assert [point["risk_weight"] for point in frontier] == list(rolling_evaluation.RISK_WEIGHTS)
    cvars = [point["mean_predicted_cvar90"] for point in frontier]
    assert all(later <= earlier + 1e-6 for earlier, later in zip(cvars, cvars[1:]))
    means = [point["mean_predicted_loss"] for point in frontier]
    assert all(later >= earlier - 1e-6 for earlier, later in zip(means, means[1:]))
    integer = summary["integer"]
    assert integer["storms"] == 6 and integer["median_integer_cvar_90_seconds"] >= 0
    assert (output / "rolling_integer.csv").exists() and (output / "rolling_frontier.csv").exists()


def test_scaled_fleets_follow_the_ridge_forecast(evaluated):
    _, output = evaluated
    storms = read(output / "rolling_storms.csv")
    by_setting = defaultdict(dict)
    for row in storms:
        by_setting[row["setting"]][row["season"], row["storm_id"]] = float(row["fleet"])
    for key, fleet in by_setting["primary"].items():
        assert by_setting["fleet_10pct"][key] == pytest.approx(0.4 * fleet)
        assert by_setting["fleet_100pct"][key] == pytest.approx(4 * fleet)
    assert np.all(np.array(list(by_setting["primary"].values())) >= 0)
