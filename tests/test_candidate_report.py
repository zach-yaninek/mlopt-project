"""The pre-registered candidate report (storm_join/candidate_report.py) on synthetic run folders.

Each test writes a synthetic no-candidate run into tmp_path (storm losses computed from county crews in all nine
settings, rolling forecasts, fixed-split predictions and a county table), then candidate folders that copy it and
change columns. No real candidate run is read.
"""

import copy
import csv
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import spearmanr

from storm_join import candidate_report as report
from storm_join.regression import CANDIDATES, FEATURE_NAMES, sha256
from storm_join.risk_allocation import cvar
from storm_join.rolling_evaluation import POLICIES, REFERENCE_POLICIES, all_settings


FORECAST_POLICIES = POLICIES[3:]
STORMS_PER_SEASON = {2018: 3, 2019: 4, 2020: 6, 2021: 5, 2022: 4, 2023: 4, 2024: 5, 2025: 3}
UNSCORED_STORM = "AL042022"
REGRESSION_MODELS = ("ridge", "lasso", "elastic_net", "intercept_only")
NEIGHBOR_MODELS = ("knn", "tree", "rf", "intercept_only")
FIXED_SPLIT_FILES = (*report.PREDICTION_FILES.values(), *report.METRIC_FILES.values())
UNDETERMINED = "not adopted, decision-neutral label undetermined"


# ------------------------------------------------------------------------------------------ synthetic runs

def synthetic_run(seed=0):
    """A no-candidate run whose storm losses follow from county crews, as rolling_evaluation scores them."""
    rng = np.random.default_rng(seed)
    storms, counties, forecasts, regression, neighbor, table, references = [], [], [], [], [], [], []
    for season, count in STORMS_PER_SEASON.items():
        for number in range(1, count + 1):
            storm_id, name = f"AL{number:02d}{season}", f"S{season}{number}"
            size, strength = int(rng.integers(4, 9)), rng.uniform(0.01, 0.3)
            bias = 6.0 if number == 3 else 1.0  # over-forecast storms, slack under a 25% fleet
            roster = []
            for index in range(size):
                customers = int(rng.lognormal(10.5, 0.7)) + 2000
                fraction = float(np.clip(strength * rng.lognormal(0, 0.9), 0, 1))
                heavy = number == 2 and index == 0  # looked weak, lost most customers: diagnostic 4(c)
                if heavy:
                    fraction = 0.6
                scored = storm_id != UNSCORED_STORM and not (number == 1 and index == 0)
                current = float(np.clip(bias * fraction * rng.lognormal(0, 0.5) + 0.02, 0, 1))
                roster.append({
                    "fips": f"{12 + index % 3:02d}{(number * 37 + index * 11 + season) % 900 + 1:03d}",
                    "customers": customers, "observed": min(int(round(fraction * customers)), customers),
                    "scored": scored, "current": current,
                    "rf": float(np.clip(fraction * rng.lognormal(0, 0.6), 0, 1)),
                    "noise": rng.lognormal(0, 0.4, size=len(POLICIES)), "overlap": rng.uniform(0.05, 1),
                    "w50": 0.0 if heavy else float(rng.choice([0.0, 0.3])),
                    "wind": 45.0 if heavy else float(rng.uniform(40, 120)),
                })
            for county in roster:
                table.append({"storm_id": storm_id, "fips_code": county["fips"],
                              "customers_served": county["customers"], "max_50kt_overlap_share": county["w50"],
                              "max_overlapping_forecast_wind_kt": county["wind"]})
                forecasts.append({
                    "season": season, "storm_id": storm_id, "fips_code": county["fips"],
                    "scored": int(county["scored"]), "customers_served": county["customers"],
                    "observed_excess_customers_out": county["observed"] if county["scored"] else "",
                    "current_fraction": county["current"], "candidate_fraction": county["current"],
                    "rf_fraction": county["rf"],
                })
                split = "validation" if season in (2021, 2022) else "test" if season >= 2023 else None
                if split and county["scored"]:
                    base = {"split": split, "storm_id": storm_id, "season": season, "fips_code": county["fips"],
                            "county": "C", "customers_served": county["customers"],
                            "actual_excess_customers_out": county["observed"],
                            "actual_fraction_out": county["observed"] / county["customers"]}
                    for rows, models in ((regression, REGRESSION_MODELS), (neighbor, NEIGHBOR_MODELS)):
                        values = {model: (0.1 if model == "intercept_only" else
                                          float(np.clip(county["current"] * rng.lognormal(0, 0.3), 0, 1)))
                                  for model in models}
                        rows.append({**base, **prediction_columns(values, county["customers"])})
            for setting in all_settings():
                storms.append(storm_row(setting, season, storm_id, name, roster, counties, references))
    return {"storms": storms, "counties": counties, "forecasts": forecasts, "references": references,
            "regression": regression, "neighbor": neighbor}, table


def prediction_columns(values, customers):
    return {field: value for model, fraction in values.items()
            for field, value in ((f"{model}_predicted_fraction_out", fraction),
                                 (f"{model}_predicted_excess_customers_out", fraction * customers))}


def storm_row(setting, season, storm_id, name, roster, county_rows, reference_rows):
    """One rolling_storms.csv row; the reference plans' crews go to rolling_reference_crews.csv in every setting, and
    every plan's crews to rolling_counties.csv in the primary setting."""
    customers = np.array([county["customers"] for county in roster], dtype=float)
    scored = np.array([county["scored"] for county in roster])
    demand = np.array([county["observed"] for county in roster], dtype=float) / setting.customers_per_crew
    forecast = np.array([county["current"] for county in roster]) * customers / setting.customers_per_crew
    fleet = setting.fixed_fleet if setting.fixed_fleet is not None else setting.fleet_fraction * forecast.sum()
    plans = {}
    for column, policy in enumerate(POLICIES):
        if policy in ("unconditional", "size_only", "practitioner"):
            weights = {"unconditional": np.ones(len(roster)), "size_only": customers,
                       "practitioner": customers * np.array([county["overlap"] for county in roster])}[policy]
            plans[policy] = fleet * weights / weights.sum()
        else:
            stock = forecast * np.array([county["noise"][column] for county in roster])
            plans[policy] = stock * min(1.0, fleet / stock.sum())
    realized = demand[scored]
    row = {"setting": setting.name, "storm_id": storm_id, "storm_name": name, "season": season,
           "roster_counties": len(roster), "scored_counties": int(scored.sum()), "fleet": fleet,
           "realized_demand": float(realized.sum()),
           "oracle_loss": setting.shortage * max(realized.sum() - fleet, 0) if scored.any() else ""}
    for policy, crews in plans.items():
        residual = realized - crews[scored]
        row[f"{policy}_loss"] = (float(np.sum(setting.shortage * np.maximum(residual, 0)
                                              + setting.idle * np.maximum(-residual, 0))) if scored.any() else "")
        row[f"{policy}_unscored_share"] = float(crews[~scored].sum() / crews.sum())
    row.update({"effective_scenarios": 10.0, "largest_scenario_probability": 0.2})
    for index, county in enumerate(roster):
        reference_rows.append({"setting": setting.name, "season": season, "storm_id": storm_id,
                               "fips_code": county["fips"],
                               **{f"{policy}_crews": float(plans[policy][index]) for policy in REFERENCE_POLICIES}})
    if setting.name == "primary":
        for index, county in enumerate(roster):
            county_rows.append({
                "season": season, "storm_id": storm_id, "fips_code": county["fips"], "county": "C",
                "customers_served": county["customers"], "scored": bool(county["scored"]),
                "observed_excess_customers_out": county["observed"] if county["scored"] else "",
                **{f"{policy}_crews": float(crews[index]) for policy, crews in plans.items()}})
    return row


def summary(storms, candidate=None, record=None):
    """rolling_summary.json's P per setting and policy, computed as rolling_evaluation.bootstrap_summary does, with
    the provenance ``record`` where the run saves it."""
    results = {}
    for setting in dict.fromkeys(row["setting"] for row in storms):
        rows = [row for row in storms if row["setting"] == setting and int(row["scored_counties"])]
        losses = np.array([[float(row[f"{policy}_loss"]) for policy in POLICIES] for row in rows])
        means, oracle = losses.mean(axis=0), np.mean([float(row["oracle_loss"]) for row in rows])
        results[setting] = {"policies": {policy: {"prescriptiveness": float((means[0] - mean) / (means[0] - oracle))}
                                         for policy, mean in zip(POLICIES, means)}}
    result = {"settings_results": results}
    if candidate:
        result["candidate"] = {"id": candidate, "provenance": record}
    elif record is not None:
        result["provenance"] = record
    return result


def record(folder, candidate=None):
    """The provenance record a run in ``folder`` saves: the county table and features file two levels up."""
    inputs = folder.parent.parent
    return {"commit": "abc123", "storm_join_files_changed_since_commit": [],
            "input": str(inputs / "county_storm.csv"), "input_sha256": sha256(inputs / "county_storm.csv"),
            "features": str(inputs / "candidate_features.csv"),
            "features_sha256": sha256(inputs / "candidate_features.csv"),
            "features_read": bool(candidate and CANDIDATES[candidate].extras)}


def metrics(kind, candidate, provenance):
    """A fixed-split metrics file: the design's feature names and the candidate block (or, without a candidate, the
    provenance at the top), as regression.py and neighbor_prediction.py write them."""
    entry = CANDIDATES.get(candidate)
    extras = () if entry is None else entry.linear if kind == "regression" else entry.neighbor
    result = {"feature_names": [*FEATURE_NAMES, *extras]}
    if entry is None:
        result["provenance"] = provenance
    else:
        result["candidate"] = {**entry.describe(), "provenance": provenance}
    return result


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value))
    return path


def write_run(folder, run, candidate=None, fixed=True):
    folder.mkdir(parents=True)
    for name, key in (("rolling_storms.csv", "storms"), ("rolling_counties.csv", "counties"),
                      ("rolling_forecasts.csv", "forecasts"), ("rolling_reference_crews.csv", "references")):
        write(folder / name, run[key])
    provenance = record(folder, candidate)
    if fixed:
        regression = run["regression"]
        if candidate and CANDIDATES[candidate].point == "log1p" and "log1p_predicted_fraction_out" not in regression[0]:
            regression = [{**row, **prediction_columns({"log1p": row["ridge_predicted_fraction_out"]},
                                                       row["customers_served"])} for row in regression]
        write(folder / "regression_predictions.csv", regression)
        write(folder / "neighbor_predictions.csv", run["neighbor"])
        for kind in ("regression", "neighbor"):
            write_json(folder / f"{kind}_metrics.json", metrics(kind, candidate, provenance))
    write_json(folder / "rolling_summary.json", summary(run["storms"], candidate, provenance))
    return folder


@pytest.fixture(scope="module")
def synthetic():
    return synthetic_run()


@pytest.fixture
def root(tmp_path, synthetic):
    """A results/candidates stand-in with the no-candidate run, and the county table and features file beside it."""
    run, table = synthetic
    write(tmp_path / "county_storm.csv", table)
    write(tmp_path / "candidate_features.csv", [{"storm_id": "AL012018", "fips_code": "12001", "pw_peak_kt": 40.0}])
    write_run(tmp_path / "candidates" / "baseline", run)
    return tmp_path / "candidates"


def make(root, synthetic, name, change=None, fixed=True):
    """Write candidate ``name`` as a copy of the no-candidate run after ``change(run)``."""
    run = copy.deepcopy(synthetic[0])
    if change is not None:
        change(run)
    return write_run(root / name, run, name, fixed)


def evaluate(root, candidates=report.CANDIDATE_IDS):
    return report.run(root, root.parent / "county_storm.csv", candidates=candidates,
                      features_path=root.parent / "candidate_features.csv")


def edit_json(path, change):
    """Rewrite a JSON file after ``change(value)``."""
    value = json.loads(path.read_text())
    change(value)
    return write_json(path, value)


def toward_oracle(share, policies=FORECAST_POLICIES, seasons=range(2018, 2026), settings=None):
    """Move each policy's loss ``share`` of the way to the oracle loss (a negative share moves it away)."""
    def change(run):
        for row in run["storms"]:
            if (row["oracle_loss"] == "" or int(row["season"]) not in seasons
                    or (settings is not None and row["setting"] not in settings)):
                continue
            for policy in policies:
                loss = float(row[f"{policy}_loss"])
                row[f"{policy}_loss"] = loss - share * (loss - float(row["oracle_loss"]))
    return change


def scored_storms(run, setting="primary", first=2018, last=2025):
    return [row for row in run["storms"] if row["setting"] == setting and row["oracle_loss"] != ""
            and first <= int(row["season"]) <= last]


# ------------------------------------------------------------------------------------------- the rule's parts

def test_composite_weights_sum_to_one_and_follow_the_plan():
    for candidate in ("C1", "C2", "C3"):
        weights = report.composite_weights(candidate)
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-15)
        assert set(weights) == set(FORECAST_POLICIES)
        assert weights["ridge"] == weights["quantile"] == 1 / 4
        assert weights["knn"] == weights["tree"] == weights["rf"] == 1 / 12
        assert all(weights[name] == 1 / 20 for name in ("storm_scenarios", "cvar_80", "cvar_90", "cvar_95", "robust"))
        assert report.weight_vector(candidate).sum() == pytest.approx(1.0, abs=1e-15)
    for candidate in ("C4", "C5"):
        assert report.composite_weights(candidate) == {"ridge": 1.0}
        assert list(report.changed_families(candidate)) == ["ridge"]
    assert list(report.changed_families("C1")) == ["ridge", "quantile", "knn_tree_rf", "scenarios"]


def test_holm_steps_down_in_order_of_p():
    tests = report.holm({"C1": 0.04, "C2": 0.001, "C3": 0.012, "C4": 0.02, "C5": 0.024})
    order = ("C2", "C3", "C4", "C5", "C1")
    assert [tests[name]["rank"] for name in order] == [1, 2, 3, 4, 5]
    assert [tests[name]["threshold"] for name in order] == pytest.approx([0.01, 0.0125, 0.05 / 3, 0.025, 0.05])
    # 0.001 <= 0.01 and 0.012 <= 0.0125 are rejected; 0.02 > 0.0167 stops the procedure, so 0.024 and 0.04 are not
    # rejected although each is below its own threshold.
    assert {name: entry["rejected"] for name, entry in tests.items()} == {
        "C1": False, "C2": True, "C3": True, "C4": False, "C5": False}
    tests = report.holm({"C1": None, "C2": 0.001, "C3": float("nan"), "C4": 0.011, "C5": 0.5})
    assert tests["C1"]["p_value"] == tests["C3"]["p_value"] == 1.0  # missing or undefined counts as 1
    assert [tests[name]["rank"] for name in ("C2", "C4", "C5", "C1", "C3")] == [1, 2, 3, 4, 5]
    assert [tests[name]["rejected"] for name in ("C2", "C4", "C5")] == [True, True, False]
    tests = report.holm({"C1": 0.011, "C2": 0.011, "C3": 0.5, "C4": 0.5, "C5": 0.5})
    assert not any(entry["rejected"] for entry in tests.values())  # 0.011 > 0.05 / 5 stops at the first step


def test_bootstrap_p_value_is_twice_the_smaller_side():
    draws = np.r_[np.nan, np.linspace(-1, 3, 401)]  # row 0 is the point estimate, ignored
    below, above = np.mean(draws[1:] <= 0), np.mean(draws[1:] >= 0)
    assert report.bootstrap_p_value(draws) == pytest.approx(2 * min(below, above))
    assert report.bootstrap_p_value(np.r_[0.0, np.zeros(10)]) == 1.0
    assert report.bootstrap_p_value(np.r_[0.0, np.full(10, 0.5), np.nan]) == 0.0


def test_tail_cvar_matches_risk_allocation_cvar():
    rng = np.random.default_rng(4)
    values = rng.exponential(size=(23, 3))
    index = report.resamples(23, draws=50)
    tails = report.tail_cvar(values, index)
    for row in (0, 7, 50):
        for column in range(3):
            sampled = values[index[row], column]
            assert tails[row, column] == pytest.approx(cvar(sampled, np.full(23, 1 / 23), 0.8), rel=1e-12)


def test_combination_rule():
    def outcomes(**values):
        return {name: {"adopted": True, "dQ_P": dq, "ridge_dP": ridge} for name, (dq, ridge) in values.items()}

    # C3 must beat every adopted single feature by at least 0.005.
    assert report.combine(outcomes(C1=(0.020, 0.010), C3=(0.024, 0.030)))["feature_policies"] == "C1"
    assert report.combine(outcomes(C1=(0.020, 0.010), C3=(0.0251, 0.030)))["feature_policies"] == "C3"
    assert report.combine(outcomes(C1=(0.020, 0.010), C2=(0.030, 0.012)))["feature_policies"] == "C2"
    assert report.combine(outcomes(C3=(0.001, 0.0)))["feature_policies"] == "C3"
    # A log1p candidate replaces the point forecast when its ridge dP exceeds the chosen feature candidate's.
    result = report.combine(outcomes(C1=(0.020, 0.010), C4=(0.03, 0.03)))
    assert (result["feature_policies"], result["point_forecast"]) == ("C1", "C4")
    assert report.combine(outcomes(C1=(0.020, 0.040), C4=(0.03, 0.03)))["point_forecast"] == "C1"
    assert report.combine(outcomes(C4=(0.03, 0.03), C5=(0.034, 0.034)))["point_forecast"] == "C4"
    assert report.combine(outcomes(C4=(0.03, 0.03), C5=(0.036, 0.036)))["point_forecast"] == "C5"
    assert report.combine(outcomes(C4=(-0.01, -0.01)))["point_forecast"] == "current"  # 0 if no feature candidate
    none = report.combine({"C1": {"adopted": False, "dQ_P": 0.5, "ridge_dP": 0.5}})
    assert (none["feature_policies"], none["point_forecast"], none["adopted"]) == (None, "current", [])


def test_an_adopted_log1p_candidate_that_does_not_qualify_never_blocks_one_that_does():
    """The point rule: an adopted log1p candidate qualifies when its ridge dP exceeds the chosen feature candidate's;
    the 0.005 margin decides between C4 and C5 only when both qualify."""
    def outcomes(**values):
        return {name: {"adopted": adopted, "dQ_P": dq, "ridge_dP": ridge}
                for name, (adopted, dq, ridge) in values.items()}

    # The review's case: C1 (ridge dP 0.011) is the feature candidate; C5 (0.013) exceeds it and C4 (0.010) does not.
    # C5 replaces the point forecast whether or not C4 is adopted.
    with_c4 = report.combine(outcomes(C1=(True, 0.02, 0.011), C4=(True, 0.01, 0.010), C5=(True, 0.013, 0.013)))
    without_c4 = report.combine(outcomes(C1=(True, 0.02, 0.011), C4=(False, 0.01, 0.010), C5=(True, 0.013, 0.013)))
    assert with_c4["point_forecast"] == without_c4["point_forecast"] == "C5"
    assert with_c4["log1p_adopted"] == ["C4", "C5"] and with_c4["log1p_qualifying"] == ["C5"]
    assert with_c4["point_rule"] == "C5 ridge dP exceeds C1 (0.0110); adopted C4's does not"
    # Both qualify: C5 needs at least 0.005 over C4.
    both = outcomes(C1=(True, 0.02, 0.011), C4=(True, 0.01, 0.012), C5=(True, 0.013, 0.0165))
    assert report.combine(both)["point_forecast"] == "C4"
    both["C5"]["ridge_dP"] = 0.0175
    assert report.combine(both)["point_forecast"] == "C5"
    # Only C4 qualifies, although C5 is adopted.
    only_c4 = report.combine(outcomes(C1=(True, 0.02, 0.011), C4=(True, 0.01, 0.02), C5=(True, 0.013, 0.005)))
    assert (only_c4["point_forecast"], only_c4["log1p_qualifying"]) == ("C4", ["C4"])
    # Neither exceeds the reference (equal is not enough): the feature candidate keeps the point forecast.
    neither = report.combine(outcomes(C1=(True, 0.02, 0.011), C4=(True, 0.01, 0.011), C5=(True, 0.013, 0.010)))
    assert (neither["point_forecast"], neither["log1p_candidate"], neither["log1p_qualifying"]) == ("C1", None, [])
    assert neither["point_rule"] == "no adopted log1p candidate's ridge dP (C4, C5) exceeds C1 (0.0110)"
    # Without a feature candidate the reference is 0.
    alone = report.combine(outcomes(C4=(True, 0.01, 0.001), C5=(True, 0.013, -0.002)))
    assert (alone["point_forecast"], alone["reference_ridge_dP"]) == ("C4", 0.0)


def spread(point, low=None, high=None):
    """A statistic's point value and 2,000 draws evenly spaced from low to high: its 2.5th, 10th and 97.5th
    percentiles are low + 0.025, 0.1 and 0.975 of the range. An array is taken as given."""
    if isinstance(point, np.ndarray):
        return point
    return np.r_[point, np.linspace(low, high, 2001)]


def rule(candidate="C1", dq_p=(0.02, -0.01, 0.05), dq_pw=(0.03, 0.001, 0.06), unseen=(0.01, 0.01), drop=0.01,
         families=(0.0, -0.01, 0.02), others=(0.01, -0.01, 0.03), mse_ratio=(1.0, 0.9, 1.1), male=(0.0, -0.1, 0.1),
         fixed=None):
    """The adoption rule on controlled draws: primary 2018-2025 dQ_P and dQ_Pw, 2023-2025 point values, the
    drop-top-3 value, every changed family, the other settings' dQ_P and the rolling point-forecast metrics."""
    settings = [setting.name for setting in all_settings()]
    family_draws = spread(families) if isinstance(families, np.ndarray) else spread(*families)
    raw = {(setting, period): {"dQ_P": spread(*others), "dQ_Pw": spread(*others), "dQ_P_drop_top3": drop,
                               "families": {family: family_draws for family in report.changed_families(candidate)}}
           for setting in settings for period in report.PERIODS}
    raw["primary", "2018-2025"].update({"dQ_P": spread(*dq_p), "dQ_Pw": spread(*dq_pw)})
    raw["primary", "2023-2025"].update({"dQ_P": spread(unseen[0], 0, 0), "dQ_Pw": spread(unseen[1], 0, 0)})
    forecasts = {("point", period): {"mse_ratio_customers": spread(*mse_ratio),
                                     "mse_ratio_fractions": spread(*mse_ratio), "male_change": spread(*male)}
                 for period in report.PERIODS}
    return report.adoption(candidate, raw, forecasts, fixed or {}, SimpleNamespace(settings=settings))


def test_the_rule_uses_the_planned_percentiles_and_thresholds():
    result = rule()  # 10th percentile of dQ_P -0.004: A1 fails; 2.5th of dQ_Pw 0.0025: B1 holds; B3 -0.0085
    assert result["path_A"]["tests"]["A1"]["value"] == pytest.approx(-0.004)
    assert result["path_B"]["tests"]["B1"]["value"] == pytest.approx(0.001 + 0.025 * 0.059)
    assert result["path_B"]["tests"]["B3"]["value"] == pytest.approx(-0.0085)
    assert not result["path_A"]["holds"] and result["path_B"]["holds"]
    assert all(guardrail["passes"] for guardrail in result["guardrails"].values())  # intervals straddle 0 (1)
    assert result["adopted"] and result["adopting_path"] == "B" and result["holm_statistic"].startswith("dQ_Pw,")
    result = rule(dq_p=(0.03, 0.001, 0.06))  # 10th percentile 0.0069 > 0, so Path A, whose statistic is dQ_P
    assert result["path_A"]["holds"] and result["adopting_path"] == "A"
    assert result["holm_statistic"].startswith("dQ_P,")
    assert not rule(dq_p=(0.03, -0.03, 0.05))["adopted"]  # 2.5th percentile -0.028: B3 fails, A1 fails
    assert rule(dq_p=(0.03, 0.001, 0.06), unseen=(0.0, 0.01))["path_A"]["holds"]  # A2: at least 0
    assert not rule(dq_p=(0.03, 0.001, 0.06), unseen=(-1e-12, 0.01))["path_A"]["holds"]
    assert not rule(dq_p=(0.03, 0.001, 0.06), drop=-1e-12)["path_A"]["holds"]  # A3
    assert not rule(unseen=(0.01, -1e-12))["path_B"]["holds"]  # B2
    for change, guardrail in ((dict(families=(-0.02, -0.03, -0.001)), "G1"),
                              (dict(others=(-0.02, -0.03, -0.001)), "G2"),
                              (dict(mse_ratio=(1.2, 1.01, 1.4)), "G3"), (dict(male=(0.05, 0.001, 0.1)), "G3")):
        result = rule(**change)
        assert not result["guardrails"][guardrail]["passes"] and not result["adopted"], change
    # A 95% interval that ends exactly at 0 is not entirely below it.
    ends_at_zero = np.r_[-0.5, -np.ones(1900), np.zeros(100)]
    assert report.describe(ends_at_zero)["interval"] == [-1.0, 0.0]
    assert rule(families=ends_at_zero)["guardrails"]["G1"]["passes"]
    assert list(rule("C4")["guardrails"]["G1"]["families"]) == ["ridge"]


def test_the_decision_neutral_label_needs_every_condition():
    better = {"mse_ratio_fractions": spread(0.9, 0.8, 1.0), "mse_ratio_customers": spread(0.95, 0.8, 1.1),
              "male_change": spread(-0.02, -0.1, 0.05)}
    flat_decisions = dict(dq_p=(0.0, -0.001, 0.001), dq_pw=(0.0, -0.001, 0.001), mse_ratio=(0.9, 0.8, 1.0),
                          male=(-0.05, -0.1, 0.0))
    result = rule(fixed={("regression", "test", "ridge"): better}, **flat_decisions)
    assert not result["adopted"] and result["decision_neutral"]["holds"] is True
    assert rule("C4", fixed={("regression", "test", "log1p"): better}, **flat_decisions)["decision_neutral"]["holds"]
    wrong_model = rule("C4", fixed={("regression", "test", "ridge"): better}, **flat_decisions)
    assert wrong_model["decision_neutral"]["holds"] is None  # C4-C5 are judged on the log1p model, absent here
    # Without a fixed-split comparison, conditions that hold elsewhere leave the label undetermined, not granted.
    undetermined = rule(**flat_decisions)["decision_neutral"]
    assert undetermined["holds"] is None
    assert undetermined["conditions"]["fixed_split_test_male_change"]["passes"] is None
    assert undetermined["conditions"]["fixed_split_test_male_change"]["value"] is None
    assert report.label({"adopted": False, "decision_neutral": undetermined}, False) == UNDETERMINED
    # ... and a failed condition still rules the label out.
    assert rule(**{**flat_decisions, "mse_ratio": (1.01, 0.9, 1.1)})["decision_neutral"]["holds"] is False
    worse_male = {**better, "male_change": spread(0.01, -0.1, 0.1)}
    assert not rule(fixed={("regression", "test", "ridge"): worse_male}, **flat_decisions)["decision_neutral"]["holds"]
    no_b3 = {**flat_decisions, "dq_p": (-0.03, -0.05, 0.0)}  # 2.5th percentile -0.04875
    result = rule(fixed={("regression", "test", "ridge"): better}, **no_b3)
    assert not result["decision_neutral"]["conditions"]["B3"]["passes"] and not result["decision_neutral"]["holds"]
    rolling_worse = {**flat_decisions, "mse_ratio": (1.01, 0.9, 1.1)}
    assert not rule(fixed={("regression", "test", "ridge"): better}, **rolling_worse)["decision_neutral"]["holds"]
    adopted = rule(fixed={("regression", "test", "ridge"): better}, mse_ratio=(0.9, 0.8, 1.0), male=(-0.05, -0.1, 0))
    assert adopted["adopted"] and not adopted["decision_neutral"]["holds"]  # the label is for candidates not adopted


# --------------------------------------------------------------------------------------------- full reports

def test_identical_inputs_give_zero_and_not_adopted(root, synthetic):
    make(root, synthetic, "C2")
    result = evaluate(root, ("C2",))
    entry = result["candidates"]["C2"]
    for setting, periods in entry["decision_statistics"].items():
        for period, block in periods.items():
            assert block["composite"]["dQ_P"]["value"] == 0.0 and block["composite"]["dQ_P"]["interval"] == [0.0, 0.0]
            assert block["composite"]["dQ_Pw"]["value"] == 0.0
            for values in block["policies"].values():
                assert values["dP"]["value"] == 0.0 and values["dPw"]["value"] == 0.0
                assert values["storm_record"]["wins"] == values["storm_record"]["losses"] == 0
    rule = entry["adoption"]
    assert not rule["path_A"]["holds"] and not rule["path_B"]["holds"] and not rule["adopted"]
    assert rule["p_value"] == 1.0
    assert (entry["decision"], entry["label"]) == ("not adopted", "not adopted")
    assert result["combination"]["point_forecast"] == "current"


def test_uniform_improvement_is_adopted_by_path_a(root, synthetic):
    make(root, synthetic, "C1", toward_oracle(0.2))
    result = evaluate(root, ("C1",))
    entry = result["candidates"]["C1"]
    rule = entry["adoption"]
    assert all(test["passes"] for test in rule["path_A"]["tests"].values())
    assert all(guardrail["passes"] for guardrail in rule["guardrails"].values())
    assert rule["adopted"] and rule["adopting_path"] == "A" and rule["holm_statistic"].startswith("dQ_P,")
    assert rule["p_value"] == 0.0 and rule["holm"]["rank"] == 1 and rule["holm"]["rejected"]
    assert (entry["decision"], entry["label"]) == ("ADOPT", "confirmed")
    assert result["combination"]["feature_policies"] == "C1" and result["combination"]["point_forecast"] == "C1"
    primary = entry["decision_statistics"]["primary"]["2018-2025"]["policies"]
    assert all(primary[name]["dP"]["interval"][0] > 0 for name in FORECAST_POLICIES)
    assert all(primary[name]["dP"]["value"] == 0.0 for name in ("unconditional", "size_only", "practitioner"))
    assert primary["ridge"]["regret_ratio"]["value"] == pytest.approx(0.8)


def test_improvement_only_before_2023_fails_a2_and_b2(root, synthetic):
    def change(run):
        toward_oracle(0.2, seasons=range(2018, 2023))(run)
        toward_oracle(-0.3, seasons=range(2023, 2026))(run)

    make(root, synthetic, "C3", change)
    entry = evaluate(root, ("C3",))["candidates"]["C3"]
    rule = entry["adoption"]
    assert rule["path_A"]["tests"]["A2"]["value"] < 0 and not rule["path_A"]["tests"]["A2"]["passes"]
    assert rule["path_B"]["tests"]["B2"]["value"] < 0 and not rule["path_B"]["tests"]["B2"]["passes"]
    assert entry["decision_statistics"]["primary"]["2018-2022"]["composite"]["dQ_P"]["value"] > 0
    assert not rule["adopted"] and entry["label"] == "not adopted"


def test_drop_top3_removes_the_three_largest_gap_storms(root, synthetic):
    make(root, synthetic, "C1", toward_oracle(0.2, policies=("ridge",), seasons=range(2018, 2024)))
    result = evaluate(root, ("C1",))
    rows = scored_storms(synthetic[0])
    gaps = sorted(((float(row["unconditional_loss"]) - float(row["oracle_loss"]), row["storm_id"]) for row in rows),
                  reverse=True)
    top = [storm_id for _, storm_id in gaps[:3]]
    assert [storm["storm_id"] for storm in result["drop_top3_storms"]] == top
    assert result["drop_top3_storms"][0]["unconditional_minus_oracle"] == pytest.approx(gaps[0][0])
    candidate = {row["storm_id"]: row for row in scored_storms(storms_in(root / "C1"))}
    kept = [row for row in rows if row["storm_id"] not in top]
    expected = (sum(float(row["ridge_loss"]) - float(candidate[row["storm_id"]]["ridge_loss"]) for row in kept)
                / sum(float(row["unconditional_loss"]) - float(row["oracle_loss"]) for row in kept))
    block = result["candidates"]["C1"]["decision_statistics"]["primary"]
    assert block["2018-2025"]["policies"]["ridge"]["dP_drop_top3"] == pytest.approx(expected, rel=1e-12)
    assert block["2018-2025"]["composite"]["dQ_P_drop_top3"] == pytest.approx(expected / 4, rel=1e-12)
    for period, (first, last) in report.PERIODS.items():
        inside = [row for row in rows if first <= int(row["season"]) <= last]
        dropped = sum(row["storm_id"] in top for row in inside)
        assert block[period]["storms"] == len(inside)
        assert block[period]["storms_without_drop_top3"] == len(inside) - dropped
    assert block["2018-2025"]["storms_without_drop_top3"] == len(rows) - 3


def storms_in(folder):
    """A run folder's rolling_storms.csv, shaped as a run for scored_storms."""
    with (folder / "rolling_storms.csv").open(newline="") as stream:
        return {"storms": list(csv.DictReader(stream))}


def test_hand_checked_dq_p_and_interval(root, synthetic):
    rng = np.random.default_rng(9)
    gains = {policy: rng.uniform(-0.1, 0.3) for policy in FORECAST_POLICIES}

    def change(run):
        for policy, share in gains.items():
            toward_oracle(share, policies=(policy,))(run)

    make(root, synthetic, "C2", change)
    result = evaluate(root, ("C2",))
    rows = scored_storms(synthetic[0])
    candidate = {row["storm_id"]: row for row in scored_storms(storms_in(root / "C2"))}
    weights = report.composite_weights("C2")
    unconditional = np.array([float(row["unconditional_loss"]) for row in rows])
    oracle = np.array([float(row["oracle_loss"]) for row in rows])
    fleet, demand = (np.array([float(row[column]) for row in rows]) for column in ("fleet", "realized_demand"))
    gain = sum(weight * np.array([float(row[f"{policy}_loss"]) - float(candidate[row["storm_id"]][f"{policy}_loss"])
                                  for row in rows]) for policy, weight in weights.items())
    scale = 1 / np.maximum(fleet, demand)
    draws, weighted = [], []
    for index in np.random.default_rng(0).integers(0, len(rows), size=(2000, len(rows))):
        draws.append(gain[index].sum() / (unconditional[index] - oracle[index]).sum())
        weighted.append((scale[index] * gain[index]).sum()
                        / (scale[index] * (unconditional[index] - oracle[index])).sum())
    composite = result["candidates"]["C2"]["decision_statistics"]["primary"]["2018-2025"]["composite"]
    assert composite["dQ_P"]["value"] == pytest.approx(gain.sum() / (unconditional - oracle).sum(), rel=1e-12)
    assert composite["dQ_P"]["interval"] == pytest.approx(np.percentile(draws, [2.5, 97.5]), rel=1e-12)
    assert composite["dQ_P"]["percentile_10"] == pytest.approx(np.percentile(draws, 10), rel=1e-12)
    assert composite["dQ_Pw"]["value"] == pytest.approx((scale * gain).sum() / (scale * (unconditional - oracle)).sum(),
                                                        rel=1e-12)
    assert composite["dQ_Pw"]["interval"] == pytest.approx(np.percentile(weighted, [2.5, 97.5]), rel=1e-12)
    draws = np.array(draws)
    assert composite["dQ_P"]["p_value"] == pytest.approx(min(1, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    # the ridge policy's tail regret by risk_allocation.cvar
    regret = np.array([float(candidate[row["storm_id"]]["ridge_loss"]) for row in rows]) - oracle
    ridge = result["candidates"]["C2"]["decision_statistics"]["primary"]["2018-2025"]["policies"]["ridge"]
    assert ridge["tail_regret_candidate"]["value"] == pytest.approx(cvar(regret, np.full(len(rows), 1 / len(rows)),
                                                                         0.8), rel=1e-12)


def shift(column, setting, amount):
    """Change ``column`` of one storm row of ``setting`` by ``amount``."""
    def change(run):
        row = next(row for row in run["storms"] if row["setting"] == setting and row["oracle_loss"] != "")
        row[column] = float(row[column]) + amount
    return change


def drop_storm(run):
    run["storms"] = [row for row in run["storms"]
                     if not (row["setting"] == "ratio_9" and row["storm_id"] == "AL022020")]


@pytest.mark.parametrize("change, message", [
    (shift("fleet", "primary", 1e-6), "fleet"),
    (shift("size_only_loss", "fleet_50pct", 1e-6), "size_only_loss"),
    (shift("practitioner_loss", "fixed_25_cpc_500", -1e-5), "practitioner_loss"),
    (shift("unconditional_loss", "ratio_2", 1e-6), "unconditional_loss"),
    (shift("oracle_loss", "primary", 1e-6), "oracle_loss"),
    (shift("realized_demand", "fleet_10pct", 1e-6), "realized_demand"),
    (drop_storm, "keys missing"),
])
def test_integrity_checks_raise(root, synthetic, change, message):
    make(root, synthetic, "C1", change)
    with pytest.raises(ValueError, match=message):
        evaluate(root, ("C1",))


def test_integrity_tolerance_and_other_checks(root, synthetic):
    make(root, synthetic, "C1", shift("fleet", "primary", 1e-12))  # within 1e-9
    assert evaluate(root, ("C1",))["candidates"]["C1"]["status"] == "evaluated"

    def crews(run):
        run["counties"][3]["size_only_crews"] = float(run["counties"][3]["size_only_crews"]) + 1e-6

    make(root, synthetic, "C2", crews)
    with pytest.raises(ValueError, match="size_only_crews"):
        evaluate(root, ("C2",))
    folder = make(root, synthetic, "C3")
    write_json(folder / "rolling_summary.json", summary(synthetic[0]["storms"], "C1", record(folder, "C1")))
    with pytest.raises(ValueError, match="describes candidate 'C1'"):
        evaluate(root, ("C3",))


def move_reference_crews(setting, policy="practitioner"):
    """Move crews between two scored counties of one storm that sit on the same side of their demand, in one
    setting's reference plan: the storm's loss and unscored share stay the same, the plan does not."""
    def change(run):
        demand = {(row["storm_id"], row["fips_code"]): float(row["observed_excess_customers_out"])
                  for row in run["forecasts"] if row["scored"]}
        per_crew = next(item for item in all_settings() if item.name == setting).customers_per_crew
        rows = [row for row in run["references"] if row["setting"] == setting]
        for storm in dict.fromkeys(row["storm_id"] for row in rows):
            members = [row for row in rows if row["storm_id"] == storm and (storm, row["fips_code"]) in demand]
            for over in (True, False):
                side = [row for row in members if (row[f"{policy}_crews"]
                                                   > demand[storm, row["fips_code"]] / per_crew) == over]
                if len(side) >= 2:
                    first, second = side[:2]
                    room = min(abs(row[f"{policy}_crews"] - demand[storm, row["fips_code"]] / per_crew)
                               for row in side[:2]) / 2
                    first[f"{policy}_crews"] -= room if over else -room
                    second[f"{policy}_crews"] += room if over else -room
                    return
        raise AssertionError("no storm has two scored counties on the same side of their demand")
    return change


def test_reference_plans_are_compared_county_by_county_in_every_setting(root, synthetic):
    """A reference plan that changes in a non-primary setting while its storm loss and unscored share do not is
    caught by rolling_reference_crews.csv; rolling_storms.csv alone cannot see it."""
    make(root, synthetic, "C1", move_reference_crews("fleet_50pct"))
    with pytest.raises(ValueError, match=r"rolling_reference_crews\.csv .*fleet_50pct.*practitioner_crews"):
        evaluate(root, ("C1",))
    make(root, synthetic, "C2", move_reference_crews("fixed_25_cpc_2000", "size_only"))
    with pytest.raises(ValueError, match="size_only_crews"):
        evaluate(root, ("C2",))
    make(root, synthetic, "C3", lambda run: run.update(references=[row for row in run["references"]
                                                                   if row["setting"] != "ratio_9"]))
    with pytest.raises(ValueError, match="keys missing"):
        evaluate(root, ("C3",))
    folder = make(root, synthetic, "C4")
    (folder / "rolling_reference_crews.csv").unlink()
    assert evaluate(root, ("C4",))["candidates"]["C4"]["reason"] == "lacks rolling_reference_crews.csv"


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows.pop(), "lacks 1 setting-county keys"),
    (lambda rows: rows[0].update(unconditional_crews=rows[0]["unconditional_crews"] + 1e-6), "unconditional_crews"),
])
def test_the_baseline_reference_crews_cover_every_setting_and_match_its_county_crews(root, synthetic, change,
                                                                                      message):
    rows = copy.deepcopy(synthetic[0]["references"])
    assert rows[0]["setting"] == "primary"
    change(rows)
    write(root / "baseline" / "rolling_reference_crews.csv", rows)
    with pytest.raises(ValueError, match=message):
        evaluate(root, ())


def copy_baseline_fixed_split(folder, root):
    """The review's case: the no-candidate run's fixed-split files in a candidate's folder."""
    for name in FIXED_SPLIT_FILES:
        shutil.copy(root / "baseline" / name, folder / name)


def describe_other_candidate(folder, root):
    edit_json(folder / "regression_metrics.json", lambda value: value["candidate"].update(
        {key: item for key, item in CANDIDATES["C2"].describe().items()}))


def drop_log1p(folder, root):
    rows = report.read_csv(folder / "regression_predictions.csv")
    write(folder / "regression_predictions.csv", [{key: value for key, value in row.items()
                                                   if not key.startswith("log1p_")} for row in rows])


def add_log1p(folder, root):
    rows = report.read_csv(folder / "regression_predictions.csv")
    write(folder / "regression_predictions.csv", [{**row, "log1p_predicted_fraction_out": 0.1} for row in rows])


@pytest.mark.parametrize("candidate, tamper, message", [
    ("C4", copy_baseline_fixed_split, "regression_metrics.json describes no candidate, not candidate C4"),
    ("C1", copy_baseline_fixed_split, "describes no candidate, not candidate C1"),
    ("C1", describe_other_candidate, "regression_metrics.json describes .*'C2'.*not candidate C1"),
    ("C4", drop_log1p, "regression_predictions.csv lacks the log1p model"),
    ("C2", add_log1p, "regression_predictions.csv holds the log1p model"),
    ("C3", lambda folder, root: (folder / "neighbor_metrics.json").unlink(),
     "neighbor_metrics.json is missing beside neighbor_predictions.csv"),
    ("C5", lambda folder, root: (folder / "regression_predictions.csv").unlink(),
     "regression_predictions.csv is missing beside regression_metrics.json"),
    ("C1", lambda folder, root: edit_json(folder / "neighbor_metrics.json",
                                          lambda value: value.update(feature_names=list(FEATURE_NAMES))),
     "neighbor_metrics.json has the features"),
])
def test_fixed_split_outputs_must_come_from_the_candidates_own_runs(root, synthetic, candidate, tamper, message):
    folder = make(root, synthetic, candidate, closer_forecasts if CANDIDATES[candidate].point == "log1p" else None)
    tamper(folder, root)
    with pytest.raises(ValueError, match=message):
        evaluate(root, (candidate,))


def test_the_baseline_fixed_split_must_come_from_no_candidate(root, synthetic):
    edit_json(root / "baseline" / "regression_metrics.json",
              lambda value: value.update(candidate={**CANDIDATES["C1"].describe()}))
    with pytest.raises(ValueError, match="not a complete no-candidate run.*describes candidate 'C1'"):
        evaluate(root, ())


def provenance_change(where, output, **changes):
    """Change a run's provenance record for one output (rolling, regression or neighbor)."""
    def tamper(root):
        path = root / where / ("rolling_summary.json" if output == "rolling" else f"{output}_metrics.json")

        def change(value):
            block = value if where == "baseline" else value["candidate"]
            if changes:
                block["provenance"].update(changes)
            else:
                block.pop("provenance")
        edit_json(path, change)
    return tamper


@pytest.mark.parametrize("tamper, message", [
    (provenance_change("C1", "rolling", input_sha256="0" * 64), r"Candidate C1 rolling ran on an input with SHA-256 0+"),
    (provenance_change("C1", "regression", features_sha256="f" * 64),
     "Candidate C1 regression recorded candidate features with SHA-256 f+"),
    (provenance_change("C1", "neighbor", features_sha256=None),
     "Candidate C1 neighbor read candidate features but records no SHA-256"),
    (provenance_change("C1", "rolling"), "Candidate C1 rolling output records no provenance"),
    (provenance_change("baseline", "rolling", input_sha256="1" * 64), "The no-candidate run rolling ran on an input"),
    (provenance_change("baseline", "neighbor", features_read=True, features_sha256="2" * 64),
     "The no-candidate run neighbor recorded candidate features"),
])
def test_runs_must_record_the_inputs_the_report_reads(root, synthetic, tamper, message):
    make(root, synthetic, "C1", toward_oracle(0.2))
    tamper(root)
    with pytest.raises(ValueError, match=message):
        evaluate(root, ("C1",))


def test_provenance_is_recorded_and_other_commits_are_deviations(root, synthetic):
    make(root, synthetic, "C2", toward_oracle(0.2))
    make(root, synthetic, "C4", closer_forecasts)
    provenance_change("C2", "rolling", commit="def456")(root)
    provenance_change("C4", "regression", storm_join_files_changed_since_commit=[
        "storm_join/regression.py", "storm_join/results/candidates/C1/rolling_storms.csv"])(root)
    provenance_change("baseline", "neighbor")(root)  # written outside results/candidates: no record
    # C4 reads no feature: another features hash in its record is a deviation, not a reason to refuse it.
    provenance_change("C4", "rolling", features_sha256="3" * 64)(root)
    result = evaluate(root, ("C2", "C4"))
    assert result["candidates"]["C2"]["deviations"] == [
        "Candidate C2 rolling ran at commit def456, the no-candidate rolling run at abc123"]
    assert result["candidates"]["C4"]["deviations"][0].startswith(
        "Candidate C4 rolling recorded candidate features with SHA-256 333")
    assert result["candidates"]["C4"]["deviations"][0].endswith("which it does not read")
    assert result["candidates"]["C4"]["deviations"][1:] == [
        "Candidate C4 regression ran with uncommitted changes to ['storm_join/regression.py']"]
    assert result["deviations"][0] == "The no-candidate run neighbor output records no provenance"
    assert len(result["deviations"]) == 4 and result["candidates"]["C2"]["label"] == "confirmed"
    table = root.parent / "county_storm.csv"
    assert result["provenance"]["input_sha256"] == result["inputs"]["county_storm_sha256"] == sha256(table)
    assert result["inputs"]["features_sha256"] == sha256(root.parent / "candidate_features.csv")
    assert result["provenance"]["commit"] is not None
    assert result["inputs"]["baseline_provenance"]["rolling"]["commit"] == "abc123"
    assert result["candidates"]["C4"]["provenance"]["rolling"]["features_read"] is False  # C4 reads no feature
    with (root / "candidates_decisions.csv").open(newline="") as stream:
        decisions = {row["candidate"]: row for row in csv.DictReader(stream)}
    assert decisions["C2"]["deviations"].startswith("Candidate C2 rolling ran at commit def456")


def test_point_candidates_may_change_only_the_ridge_slot(root, synthetic):
    make(root, synthetic, "C4", toward_oracle(0.1, policies=("ridge",)))
    entry = evaluate(root, ("C4",))["candidates"]["C4"]
    assert entry["status"] == "evaluated" and list(entry["adoption"]["guardrails"]["G1"]["families"]) == ["ridge"]
    assert entry["composite_weights"] == {"ridge": 1.0}
    make(root, synthetic, "C5", toward_oracle(0.1, policies=("ridge", "knn")))
    with pytest.raises(ValueError, match="knn_loss"):
        evaluate(root, ("C5",))
    make(root, synthetic, "C1", toward_oracle(0.1, policies=("ridge", "knn")))  # feature candidates may
    assert evaluate(root, ("C1",))["candidates"]["C1"]["status"] == "evaluated"


def test_missing_candidates_are_reported_and_never_stop_the_others(root, synthetic):
    make(root, synthetic, "C2", toward_oracle(0.2))
    incomplete = make(root, synthetic, "C3")
    (incomplete / "rolling_forecasts.csv").unlink()
    result = evaluate(root)
    entries = result["candidates"]
    assert entries["C1"]["status"] == "missing" and entries["C1"]["reason"] == "no folder"
    assert entries["C3"]["status"] == "missing" and "rolling_forecasts.csv" in entries["C3"]["reason"]
    assert entries["C2"]["status"] == "evaluated" and entries["C2"]["label"] == "confirmed"
    assert result["holm"]["tests"]["C1"]["p_value"] == 1.0
    with (root / "candidates_decisions.csv").open(newline="") as stream:
        decisions = {row["candidate"]: row for row in csv.DictReader(stream)}
    assert list(decisions) == list(report.CANDIDATE_IDS)
    assert decisions["C4"]["label"] == "missing" and decisions["C2"]["decision"] == "ADOPT"
    assert decisions["C2"]["A1_pass"] == "True" and decisions["C2"]["G1_ridge_pass"] == "True"


def closer_rolling(run):
    """Rolling point forecasts 10% closer to the outcome."""
    for row in run["forecasts"]:
        if row["scored"]:
            observed = row["observed_excess_customers_out"] / row["customers_served"]
            row["candidate_fraction"] = row["current_fraction"] + 0.1 * (observed - row["current_fraction"])


def closer_forecasts(run):
    """C4-style: forecasts 10% closer to the outcome, in the rolling forecasts and the fixed split's log1p model."""
    closer_rolling(run)
    for row in run["regression"]:
        value = row["ridge_predicted_fraction_out"] + 0.1 * (row["actual_fraction_out"]
                                                             - row["ridge_predicted_fraction_out"])
        row.update(prediction_columns({"log1p": value}, row["customers_served"]))


def test_a_forecast_gain_without_a_decision_change_is_decision_neutral(root, synthetic):
    make(root, synthetic, "C4", closer_forecasts)
    entry = evaluate(root, ("C4",))["candidates"]["C4"]
    neutral = entry["adoption"]["decision_neutral"]
    assert neutral["point_model"] == "log1p" and neutral["holds"]
    assert all(condition["passes"] for condition in neutral["conditions"].values())
    assert neutral["conditions"]["rolling_2023_2025_mse_ratio_fractions"]["value"] == pytest.approx(0.81)
    assert neutral["conditions"]["fixed_split_test_mse_ratio_customers"]["value"] == pytest.approx(0.81)
    assert (entry["decision"], entry["label"]) == ("not adopted", "forecast improvement, decision-neutral")
    fixed = entry["forecasts"]["fixed_split"]["regression"]
    assert fixed["test"]["label"] == "unseen" and fixed["validation"]["label"] == "seen"
    assert fixed["test"]["models"]["log1p"]["current_model"] == "ridge"
    assert fixed["test"]["models"]["ridge"]["mse_ratio_customers"]["value"] == 1.0
    assert "rf" not in entry["forecasts"]["rolling"]  # the forest is unchanged for C4-C5
    assert entry["warnings"] == [] and entry["deviations"] == []
    # Without the fixed split's predictions the label can be neither granted nor refused while every other
    # condition holds: it is undetermined, with warnings.
    make(root, synthetic, "C5", closer_forecasts, fixed=False)
    result = evaluate(root, ("C5",))
    entry = result["candidates"]["C5"]
    assert entry["forecasts"]["fixed_split"]["regression"]["status"] == "missing"
    assert entry["adoption"]["decision_neutral"]["holds"] is None
    assert (entry["decision"], entry["label"]) == ("not adopted", UNDETERMINED)
    assert len(entry["warnings"]) == 2 and "regression_predictions.csv" in entry["warnings"][0]
    assert "undetermined" in entry["warnings"][1] and result["warnings"] == entry["warnings"]
    # A failed condition still gives 'not adopted'.
    make(root, synthetic, "C2", worse_forecasts, fixed=False)
    entry = evaluate(root, ("C2",))["candidates"]["C2"]
    assert entry["adoption"]["decision_neutral"]["holds"] is False and entry["label"] == "not adopted"
    assert len(entry["warnings"]) == 2  # C1-C3 expect both fixed-split runs; neither label warning applies


def test_missing_baseline_fixed_split_gives_warnings_and_undetermined_labels(root, synthetic):
    for name in FIXED_SPLIT_FILES:
        (root / "baseline" / name).unlink()
    make(root, synthetic, "C4", closer_forecasts)
    result = evaluate(root, ("C4",))
    assert sum("The no-candidate run lacks" in text for text in result["warnings"]) == 2
    entry = result["candidates"]["C4"]
    assert entry["forecasts"]["fixed_split"]["regression"]["status"] == "missing"
    assert entry["label"] == UNDETERMINED
    # The rolling run's provenance is still checked; the fixed-split files are gone, so only it is recorded.
    assert result["inputs"]["baseline_provenance"]["regression"] is None
    assert result["inputs"]["baseline_check"]["fixed_split_missing"] == ["regression", "neighbor"]


def worse_forecasts(run):
    for row in run["forecasts"]:
        row["candidate_fraction"] = min(1.0, 3 * row["current_fraction"] + 0.2)


@pytest.mark.parametrize("change, guardrail", [
    (lambda run: (toward_oracle(0.2)(run), toward_oracle(-0.7, policies=("quantile",))(run)), "G1"),
    (lambda run: (toward_oracle(0.2)(run), toward_oracle(-0.6, settings=("fleet_100pct",))(run)), "G2"),
    (lambda run: (toward_oracle(0.2)(run), worse_forecasts(run)), "G3"),
])
def test_each_guardrail_blocks_adoption(root, synthetic, change, guardrail):
    make(root, synthetic, "C1", change)
    entry = evaluate(root, ("C1",))["candidates"]["C1"]
    rule = entry["adoption"]
    assert rule["path_A"]["holds"] or rule["path_B"]["holds"]
    assert {name: value["passes"] for name, value in rule["guardrails"].items()} == {
        name: name != guardrail for name in ("G1", "G2", "G3")}
    assert not rule["adopted"] and entry["label"] == "not adopted"
    if guardrail == "G1":
        assert not rule["guardrails"]["G1"]["families"]["quantile"]["passes"]
        assert rule["guardrails"]["G1"]["families"]["quantile"]["interval"][1] < 0
    if guardrail == "G3":
        assert rule["guardrails"]["G3"]["mse_ratio_customers"]["interval"][0] > 1


def test_forecast_and_crew_diagnostics_by_hand(root, synthetic):
    run = synthetic[0]
    make(root, synthetic, "C1", closer_rolling)
    entry = evaluate(root, ("C1",))["candidates"]["C1"]
    # within-storm metrics, rolling 2018-2025, by storm
    rows = [row for row in run["forecasts"] if row["scored"]]
    storms = list(dict.fromkeys(row["storm_id"] for row in rows))
    male, rho = [], []
    for storm in storms:
        members = [row for row in rows if row["storm_id"] == storm]
        observed = np.array([row["observed_excess_customers_out"] for row in members], dtype=float)
        customers = np.array([row["customers_served"] for row in members], dtype=float)
        current = np.array([row["current_fraction"] for row in members])
        male.append(abs(np.log((current @ customers / 1000 + 1) / (observed.sum() / 1000 + 1))))
        if len(members) >= 3:
            rho.append(spearmanr(current * customers, observed).statistic)
    point = entry["forecasts"]["rolling"]["point"]["periods"]["2018-2025"]
    assert point["storms"] == len(storms) == len(scored_storms(run))
    assert point["male_current"]["value"] == pytest.approx(np.mean(male), rel=1e-12)
    assert point["spearman_current"]["value"] == pytest.approx(np.mean(rho), rel=1e-12)
    assert point["spearman_storms"] == len(rho)
    seasons = entry["forecasts"]["rolling"]["point"]["seasons"]
    assert seasons["2020"]["intervals"] and seasons["2020"]["mse_ratio_customers"]["interval"] is not None
    assert not seasons["2018"]["intervals"] and seasons["2018"]["mse_ratio_customers"]["interval"] is None
    # crews of the point rule (ridge), primary setting, 2018-2025
    storm_rows = {row["storm_id"]: row for row in scored_storms(run)}
    counties = [row for row in run["counties"] if row["storm_id"] in storm_rows]
    total = sum(row["ridge_crews"] for row in counties)
    unscored = sum(row["ridge_crews"] for row in counties if not row["scored"])
    under = sum(row["ridge_crews"] for row in counties if row["scored"]
                and row["observed_excess_customers_out"] < 0.01 * row["customers_served"])
    slack = [storm for storm, row in storm_rows.items() if not float(row["realized_demand"]) > float(row["fleet"])]
    sent = [sum(row["ridge_crews"] for row in counties if row["storm_id"] == storm) / float(storm_rows[storm]["fleet"])
            for storm in slack]
    idle = sum(max(row["ridge_crews"] - row["observed_excess_customers_out"] / 1000, 0) for row in counties
               if row["scored"] and row["storm_id"] in slack)
    crews = entry["crews"]["2018-2025"]["ridge"]
    assert crews["unscored_crew_share_baseline"] == pytest.approx(unscored / total, rel=1e-12)
    assert crews["under_1pct_crew_share_baseline"] == pytest.approx(under / total, rel=1e-12)
    assert crews["slack_storms"] == len(slack) > 0
    assert crews["slack_sent_share_baseline"] == pytest.approx(np.mean(sent), rel=1e-12)
    assert crews["slack_idle_crews_baseline"] == pytest.approx(idle, rel=1e-12)
    assert crews["unscored_crew_share_candidate"] == crews["unscored_crew_share_baseline"]  # crews unchanged here
    # diagnostic 4(c): rows with no 50-kt overlap, wind <= 52.5 kt and at least half of customers out
    table = {(row["storm_id"], row["fips_code"]): row for row in synthetic[1]}
    expected = [row for row in run["forecasts"] if row["scored"]
                and table[row["storm_id"], row["fips_code"]]["max_50kt_overlap_share"] == 0
                and table[row["storm_id"], row["fips_code"]]["max_overlapping_forecast_wind_kt"] <= 52.5
                and row["observed_excess_customers_out"] >= 0.5 * row["customers_served"]]
    weak = entry["diagnostic_4c"]["2018-2025"]
    assert weak["rows"] == len(expected) >= len(STORMS_PER_SEASON)  # at least the planted row per season
    assert weak["mean_forecast_fraction_current"] == pytest.approx(np.mean([row["current_fraction"]
                                                                            for row in expected]))
    assert weak["mean_forecast_fraction_candidate"] == pytest.approx(np.mean([
        row["current_fraction"] + 0.1 * (row["observed_excess_customers_out"] / row["customers_served"]
                                         - row["current_fraction"]) for row in expected]))
    ridge = {(row["storm_id"], row["fips_code"]): row["ridge_crews"] for row in run["counties"]}
    need = np.array([row["observed_excess_customers_out"] / 1000 for row in expected])
    covered = np.minimum([ridge[row["storm_id"], row["fips_code"]] for row in expected], need).sum() / need.sum()
    assert weak["demand_covered_by_point_rule_current"] == pytest.approx(covered, rel=1e-12)


def test_outputs_and_main(root, synthetic, monkeypatch, capsys):
    make(root, synthetic, "C1", toward_oracle(0.2))
    make(root, synthetic, "C4", closer_forecasts)
    provenance_change("C1", "rolling", commit="def456")(root)
    monkeypatch.setattr("sys.argv", ["candidate_report", "--root", str(root), "--input",
                                     str(root.parent / "county_storm.csv"), "--features",
                                     str(root.parent / "candidate_features.csv")])
    report.main()
    printed = capsys.readouterr().out
    assert "C1: ADOPT (confirmed)" in printed and "C4: not adopted (forecast improvement, decision-neutral)" in printed
    assert "C2: missing (no folder)" in printed and "Combination: feature policies C1" in printed
    assert "DEVIATION: Candidate C1 rolling ran at commit def456" in printed and "WARNING" not in printed
    written = (root / "report.json").read_text()
    assert "NaN" not in written and "Infinity" not in written  # undefined values are written as null
    saved = json.loads(written)
    assert saved["combination"]["point_forecast"] == "C1" and saved["interpretations"] and saved["labels"]
    assert saved["bootstrap"]["storms"]["primary"] == {"2018-2022": 21, "2023-2025": 12, "2018-2025": 33}
    with (root / "candidates_policies.csv").open(newline="") as stream:
        policies = list(csv.DictReader(stream))
    assert len(policies) == 2 * 9 * len(POLICIES) * 3
    assert list(policies[0]) == list(report.POLICY_FIELDS)
    primary = [row for row in policies if row["setting"] == "primary"]
    assert all(row["slack_storms"] != "" for row in primary)
    assert all(row["slack_storms"] == "" for row in policies if row["setting"] != "primary")
    with (root / "candidates_decisions.csv").open(newline="") as stream:
        decisions = list(csv.DictReader(stream))
    assert [row["label"] for row in decisions] == ["confirmed", "missing", "missing",
                                                   "forecast improvement, decision-neutral", "missing"]


def test_the_report_refuses_storm_join_results_and_needs_the_baseline(tmp_path):
    with pytest.raises(SystemExit, match="never writes into storm_join/results"):
        report.run(tmp_path, tmp_path / "county_storm.csv", output_dir=report.RESULTS)
    with pytest.raises(SystemExit, match="missing or incomplete"):
        report.run(tmp_path, tmp_path / "county_storm.csv")


def test_the_baseline_must_be_a_no_candidate_run(root, synthetic):
    rows = synthetic[0]["forecasts"]
    changed = [{**row, "candidate_fraction": row["current_fraction"] + (0.01 if index == 5 else 0)}
               for index, row in enumerate(rows)]
    write(root / "baseline" / "rolling_forecasts.csv", changed)
    with pytest.raises(ValueError, match="not a complete no-candidate run"):
        evaluate(root)
    (root / "baseline" / "rolling_reference_crews.csv").unlink()
    with pytest.raises(SystemExit, match="lacks|incomplete"):
        evaluate(root)
