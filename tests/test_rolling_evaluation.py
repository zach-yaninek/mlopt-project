"""Rolling-origin evaluation on the synthetic rebuilt-schema table."""

import csv
import json
from collections import defaultdict

import numpy as np
import pytest

pytest.importorskip("scipy")
from storm_join import rolling_evaluation  # noqa: E402


@pytest.fixture
def evaluated(county_storm_csv, candidate_features_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "GRIDS", {
        "knn": [{"k": 5}, {"k": 10}],
        "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
        "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
    })
    monkeypatch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None, 1.0))
    monkeypatch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1, 2))
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 40)
    # The adopted design, as the main run uses; its forecasts read the synthetic candidate features.
    output = tmp_path / "rolling"
    summary = rolling_evaluation.run(county_storm_csv, output, seasons=(2023, 2024),
                                     features_path=candidate_features_csv)
    return summary, output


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
        assert choices["bandwidth"] in (None, 1.0) and choices["gamma"] in (1, 2)
    assert summary["skipped_seasons"] == {}
    tied = summary["risk_plans_tied_with_expected_loss"]["primary"]
    assert set(tied) == {"cvar_80", "cvar_90", "cvar_95", "robust"}
    assert all(0 <= share <= 1 for share in tied.values())
    policy = summary["settings_results"]["primary"]["policies"]["cvar_90"]
    assert {"tail_minus_unconditional_95ci", "tail_regret_cvar80", "tail_regret_minus_unconditional_95ci"} <= set(policy)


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
    assert integer["integer_cvar_90_time_limited"] == 0 and integer["integer_time_limit_seconds"] > 0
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


def test_risk_ties_fall_back_to_the_expected_loss_plan():
    from storm_join.risk_allocation import Allocation

    risky = Allocation(np.array([3.0, 0.0]), 10.0, 0.0, "optimal")
    reference = np.array([1.5, 1.5])
    ties = []
    np.testing.assert_array_equal(rolling_evaluation.tie_broken(risky, reference, 10.0 + 1e-9, ties), reference)
    np.testing.assert_array_equal(rolling_evaluation.tie_broken(risky, reference, 10.5, ties), risky.crews)
    assert ties == [True, False]


def test_robust_worst_case_matches_enumeration():
    from itertools import combinations

    rng = np.random.default_rng(4)
    for _ in range(20):
        nominal, deviation, crews = rng.uniform(0, 5, 4), rng.uniform(0, 3, 4), rng.uniform(0, 6, 4)
        for gamma in (0, 1, 2, 4):
            worst = max(
                float(np.sum(4 * np.maximum(nominal + deviation * np.isin(np.arange(4), chosen) - crews, 0)
                             + np.maximum(crews - nominal - deviation * np.isin(np.arange(4), chosen), 0)))
                for size in range(gamma + 1) for chosen in combinations(range(4), size))
            assert rolling_evaluation.robust_worst_case(crews, nominal, deviation, gamma, 4.0, 1.0) == pytest.approx(worst)


def test_skipped_seasons_are_recorded(county_storm_csv, candidate_features_csv, tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "GRIDS", {"knn": [{"k": 5}], "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
                                                      "rf": [{"max_depth": 2, "min_samples_leaf": 5, "max_features": 0.8,
                                                              "n_estimators": 10}]})
    monkeypatch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None,))
    monkeypatch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1,))
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 10)
    summary = rolling_evaluation.run(county_storm_csv, tmp_path / "run", seasons=(2016, 2023, 2030),
                                     features_path=candidate_features_csv)
    assert set(summary["skipped_seasons"]) == {"2016", "2030"} and summary["test_seasons"] == [2023]
    assert summary["skipped_seasons"]["2030"]["reason"] == "no storm triggered"


def test_summary_records_eligibility_and_settings_can_be_restricted(county_storm_csv, candidate_features_csv, tmp_path,
                                                                   monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "GRIDS", {
        "knn": [{"k": 5}], "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
        "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
    })
    monkeypatch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None,))
    monkeypatch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1,))
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 20)
    summary = rolling_evaluation.run(county_storm_csv, tmp_path / "primary_only", seasons=(2023,),
                                     setting_names=["primary"], features_path=candidate_features_csv)
    assert list(summary["settings_results"]) == ["primary"]
    eligibility = summary["eligibility"]
    assert eligibility["exclude_censored_from_fitting"] is False
    assert eligibility["rows"] >= eligibility["scored_rows"] == eligibility["fit_rows"] > 0
    assert sum(eligibility["excluded"].values()) == eligibility["rows"] - eligibility["fit_rows"]
    with pytest.raises(ValueError):
        rolling_evaluation.run(county_storm_csv, tmp_path / "none", seasons=(2023,), setting_names=["no_such_setting"],
                               features_path=candidate_features_csv)


def test_censored_labels_leave_fitting_but_stay_scored_under_the_switch(county_storm_csv, candidate_features_csv,
                                                                        tmp_path, monkeypatch):
    from storm_join import regression

    rows = read(county_storm_csv)
    censored = [index for index, row in enumerate(rows) if row["season"] == "2022" and row["county_tracked"] == "1"][:3]
    for index in censored:
        rows[index]["peak_censored"] = "1"
    path = tmp_path / "censored.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(rolling_evaluation, "GRIDS", {
        "knn": [{"k": 5}], "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
        "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
    })
    monkeypatch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None,))
    monkeypatch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1,))
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 20)
    monkeypatch.setattr(regression, "EXCLUDE_CENSORED", True)
    summary = rolling_evaluation.run(path, tmp_path / "sensitivity", seasons=(2022, 2023), setting_names=["primary"],
                                     features_path=candidate_features_csv)
    eligibility = summary["eligibility"]
    assert eligibility["exclude_censored_from_fitting"] is True and eligibility["excluded"]["censored_peak"] == 3
    assert eligibility["scored_rows"] == eligibility["fit_rows"] + 3
    scored_2022 = {(row["storm_id"], row["fips_code"]) for row in read(tmp_path / "sensitivity" / "rolling_counties.csv")
                   if row["season"] == "2022" and row["scored"] == "True"}
    assert {(rows[index]["storm_id"], rows[index]["fips_code"]) for index in censored} <= scored_2022
    with pytest.raises(SystemExit):
        regression.guard_output_dir(regression.RESULTS)
