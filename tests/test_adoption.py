"""The adopted forecast design (regression.ADOPTED_CANDIDATE) as the default of the main pipeline.

Synthetic tables only. Default runs must use C3's linear and neighbor designs exactly as the C3 candidate's runs do,
keep fleets on the 11-feature base Ridge, record the design and its provenance, and never need results/candidates.
``design="original"`` (--original) must give the pre-adoption 11-feature design in its old format. The backtest's
forecast policies, and only they, take the adopted extras; rolling_robustness refits follow the main run's design;
SPO+ stays on the 11 base features.
"""

import ast
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import FIELDS, synthetic_rows, write_candidate_features
from storm_join import allocation_backtest, neighbor_prediction, regression, rolling_evaluation
from storm_join import rolling_robustness as rr
from storm_join.regression import ADOPTED_CANDIDATE, CANDIDATES, FEATURE_NAMES


SMALL_GRIDS = {
    "knn": [{"k": 5}, {"k": 10}],
    "tree": [{"max_depth": 2, "min_samples_leaf": 5}, {"max_depth": 3, "min_samples_leaf": 3}],
    "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
}
SEASONS = (2024,)
C3 = CANDIDATES["C3"]
LINEAR = [*FEATURE_NAMES, "pw_sq", "ha_q90"]
NEIGHBOR = [*FEATURE_NAMES, "pw", "ha_q90"]
ROLLING_FILES = ("rolling_storms.csv", "rolling_counties.csv", "rolling_forecasts.csv", "rolling_reference_crews.csv",
                 "rolling_frontier.csv", "rolling_integer.csv")
# What a main run records under 'design' and 'provenance' and a candidate run under 'candidate'; nothing else differs.
METADATA = ("design", "provenance", "candidate")
SPO_MODULES = ("spo_plus.py", "spo_continuous.py")


def read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def without_metadata(report):
    return {key: value for key, value in report.items() if key not in METADATA}


def untimed(summary):
    """A rolling summary without its metadata and solver times, the only parts two equal runs may differ in."""
    summary = without_metadata(summary)
    summary.pop("seconds", None)
    summary["integer"] = {key: value for key, value in summary["integer"].items() if not key.endswith("_seconds")}
    return summary


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """The synthetic county-storm table and its candidate features (some ha_q90 missing, so fills apply)."""
    folder = tmp_path_factory.mktemp("adoption_table")
    write(folder / "county_storm.csv", synthetic_rows(), FIELDS)
    write_candidate_features(folder / "candidate_features.csv", read(folder / "county_storm.csv"))
    return folder


def small_grids(patch):
    for module in (rolling_evaluation, neighbor_prediction, allocation_backtest):
        patch.setattr(module, "GRIDS", SMALL_GRIDS)
    patch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None, 1.0))
    patch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1, 2))
    patch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 40)


def rolling(table, output, **options):
    with pytest.MonkeyPatch.context() as patch:
        small_grids(patch)
        summary = rolling_evaluation.run(table / "county_storm.csv", output, seasons=SEASONS,
                                         features_path=table / "candidate_features.csv", **options)
    return summary, output


@pytest.fixture(scope="module")
def runs(table):
    """The original-design, default (adopted) and C3 candidate rolling runs; C3 is checked against the original."""
    original = rolling(table, table / "original", design="original")
    return {"original": original, "adopted": rolling(table, table / "adopted"),
            "C3": rolling(table, table / "C3", candidate="C3", baseline_dir=original[1])}


# ------------------------------------------------------------------------------------- the definition

def test_the_adopted_design_is_defined_once_as_c3():
    assert ADOPTED_CANDIDATE == "C3" and regression.ADOPTION_LABEL == "adopted, not confirmed"
    assert regression.forecast_entry() is C3 and regression.forecast_entry(design="adopted") is C3
    assert regression.forecast_entry(design="original") is None
    for name in CANDIDATES:  # a candidate keeps its meaning, relative to the original design
        assert regression.forecast_entry(name) is CANDIDATES[name]
        assert regression.forecast_entry(name, "original") is CANDIDATES[name]
        assert regression.resolve_design(candidate=name) == "original"
        with pytest.raises(ValueError, match="relative to the original design"):
            regression.forecast_entry(name, "adopted")
    assert regression.resolve_design() == "adopted"
    with pytest.raises(ValueError, match="Unknown design"):
        regression.resolve_design("C3")
    record = regression.adopted_design_record(feature_names=LINEAR)
    assert (record["name"], record["candidate"], record["label"]) == ("adopted", "C3", "adopted, not confirmed")
    assert record["linear_extras"] == ["pw_sq", "ha_q90"] and record["neighbor_extras"] == ["pw", "ha_q90"]
    assert record["point_model"] == "ridge" and record["point_extras"] == ["pw_sq", "ha_q90"]
    assert "11-feature base Ridge" in record["fleets"] and "report.json" in record["source"]
    assert record["feature_names"] == LINEAR
    json.dumps(record)


def test_the_adoption_matches_the_frozen_report():
    """The constant agrees with the pre-registered evaluation's committed report (read here, never by the
    pipeline)."""
    path = regression.CANDIDATE_RESULTS / "report.json"
    if not path.exists():
        pytest.skip("results/candidates/report.json is not present")
    report = json.loads(path.read_text())
    combination = report["combination"]
    assert combination["feature_policies"] == combination["point_forecast"] == ADOPTED_CANDIDATE
    assert combination["log1p_candidate"] is None and "11-feature Ridge" in combination["fleet_sizing"]
    entry = report["candidates"][ADOPTED_CANDIDATE]
    assert entry["decision"] == "ADOPT" and entry["label"] == regression.ADOPTION_LABEL


# ------------------------------------------------------------------------------------- fixed split

def test_default_regression_is_the_c3_run_on_the_linear_design(table, tmp_path):
    csv_path, features = table / "county_storm.csv", table / "candidate_features.csv"
    adopted = regression.run(csv_path, tmp_path / "adopted", features_path=features)
    c3 = regression.run(csv_path, tmp_path / "C3", candidate="C3", features_path=features)
    assert adopted["feature_names"] == LINEAR and "candidate" not in adopted
    assert without_metadata(adopted) == without_metadata(c3)
    assert read(tmp_path / "adopted" / "regression_predictions.csv") == read(tmp_path / "C3" /
                                                                              "regression_predictions.csv")
    design = adopted["design"]
    assert design["candidate"] == "C3" and design["feature_names"] == LINEAR
    assert design["fills"] == c3["candidate"]["linear_fills"]
    assert design["fills"]["train_and_validation"]["test_rows_filled"]["ha_q90"] > 0  # the synthetic gaps are filled
    provenance = adopted["provenance"]
    assert provenance["features_read"] and provenance["features_sha256"] == regression.sha256(features)
    assert provenance["input_sha256"] == regression.sha256(csv_path) and provenance["commit"]


def test_default_neighbor_prediction_is_the_c3_run_on_the_neighbor_design(table, tmp_path, monkeypatch):
    monkeypatch.setattr(neighbor_prediction, "GRIDS", SMALL_GRIDS)
    csv_path, features = table / "county_storm.csv", table / "candidate_features.csv"
    adopted = neighbor_prediction.run(csv_path, tmp_path / "adopted", features_path=features)
    c3 = neighbor_prediction.run(csv_path, tmp_path / "C3", candidate="C3", features_path=features,
                                 write_weights=False)
    assert adopted["feature_names"] == NEIGHBOR and without_metadata(adopted) == without_metadata(c3)
    assert read(tmp_path / "adopted" / "neighbor_predictions.csv") == read(tmp_path / "C3" /
                                                                            "neighbor_predictions.csv")
    assert adopted["design"]["fills"] == c3["candidate"]["neighbor_fills"]
    assert adopted["design"]["neighbor_weights_written"] and (tmp_path / "adopted" / "neighbor_weights.csv").exists()
    assert adopted["provenance"]["features_read"]


def test_the_original_design_is_the_old_no_candidate_fixed_split(table, tmp_path, monkeypatch):
    monkeypatch.setattr(neighbor_prediction, "GRIDS", SMALL_GRIDS)
    csv_path = table / "county_storm.csv"
    original = regression.run(csv_path, tmp_path / "regression", design="original")
    neighbors = neighbor_prediction.run(csv_path, tmp_path / "neighbor", design="original", write_weights=False)
    for metrics in (original, neighbors):
        assert metrics["feature_names"] == list(FEATURE_NAMES) and not set(METADATA) & set(metrics)
    # The original design reads no candidate features: a missing features file does not matter.
    missing = regression.run(csv_path, tmp_path / "missing", design="original", features_path=tmp_path / "none.csv")
    assert missing == original
    # The C4 candidate reports the original models beside its log1p model.
    c4 = regression.run(csv_path, tmp_path / "C4", candidate="C4", features_path=table / "candidate_features.csv")
    for model in ("ridge", "lasso", "elastic_net", "intercept_only"):
        assert c4["test"]["storm_balanced"][model] == original["test"]["storm_balanced"][model]


# ------------------------------------------------------------------------------------- rolling evaluation

def test_default_rolling_run_is_the_c3_run_with_base_ridge_fleets(runs, table):
    adopted, adopted_output = runs["adopted"]
    c3, c3_output = runs["C3"]
    original, original_output = runs["original"]
    assert adopted["selections"] == c3["selections"] and adopted["settings_results"] == c3["settings_results"]
    assert untimed(adopted) == untimed(c3)
    for name in ROLLING_FILES:
        rows, reference = read(adopted_output / name), read(c3_output / name)
        for row in (*rows, *reference):  # solver times are the only cells that may differ
            for column in ("cvar_90_seconds", "integer_cvar_90_seconds"):
                row.pop(column, None)
        assert rows == reference, name
    design = adopted["design"]
    assert (design["candidate"], design["label"]) == ("C3", "adopted, not confirmed") and "candidate" not in adopted
    assert design["feature_names"] == {"base": list(FEATURE_NAMES), "linear": LINEAR, "neighbor": NEIGHBOR}
    assert design["fills"] == c3["candidate"]["fills"]
    assert design["fills"]["2024"]["test"]["neighbor"]["query_rows_filled"]["ha_q90"] > 0
    assert adopted["provenance"]["features_sha256"] == regression.sha256(table / "candidate_features.csv")
    # Fleets, reference plans and the forecast that sizes the fleets are the original design's.
    columns = rolling_evaluation.BASELINE_STORM_COLUMNS
    for row, base in zip(read(adopted_output / "rolling_storms.csv"), read(original_output / "rolling_storms.csv"),
                         strict=True):
        assert {column: row[column] for column in columns} == {column: base[column] for column in columns}
    assert read(adopted_output / "rolling_reference_crews.csv") == read(original_output / "rolling_reference_crews.csv")
    forecasts, base = read(adopted_output / "rolling_forecasts.csv"), read(original_output / "rolling_forecasts.csv")
    assert [row["current_fraction"] for row in forecasts] == [row["current_fraction"] for row in base]
    assert any(row["candidate_fraction"] != row["current_fraction"] for row in forecasts)
    for year, choices in adopted["selections"].items():
        assert choices["ridge"] == original["selections"][year]["ridge"] and "ridge_candidate" in choices
    for setting, result in adopted["settings_results"].items():
        for policy in ("unconditional", "size_only", "practitioner"):
            assert result["policies"][policy] == original["settings_results"][setting]["policies"][policy]


def test_the_original_rolling_run_keeps_the_pre_adoption_format(runs):
    original, output = runs["original"]
    assert not set(METADATA) & set(original)
    assert all("ridge_candidate" not in choices for choices in original["selections"].values())
    assert all(row["candidate_fraction"] == row["current_fraction"] for row in read(output / "rolling_forecasts.csv"))


def test_default_season_blocks_use_the_adopted_designs(table):
    with (table / "county_storm.csv").open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), table / "candidate_features.csv")
    eligible = [row for row in rows if regression.exclusion_reason(row) is None]
    block = rolling_evaluation.Block.build([row for row in eligible if int(row["season"]) < 2024],
                                           allocation_backtest.group_rosters(rows, [2024]),
                                           [row for row in eligible if row["season"] == "2024"],
                                           regression.forecast_entry())
    assert block.entry is C3 and block.fit_x.shape[1] == len(FEATURE_NAMES)
    assert block.linear.design.feature_names == tuple(LINEAR) and block.neighbor.design.feature_names == tuple(NEIGHBOR)
    season = rolling_evaluation.Season(block, choices={"ridge": {"alpha": 0.1}, "ridge_candidate": {"alpha": 0.1}})
    season.check_base_budgets()
    assert not np.array_equal(season.point_fraction, season.budget_fraction)


def test_main_runs_never_need_results_candidates(table, tmp_path, monkeypatch):
    """The adopted entry points run with results/candidates pointing at a folder that does not exist."""
    absent = tmp_path / "absent" / "candidates"
    monkeypatch.setattr(regression, "CANDIDATE_RESULTS", absent)
    monkeypatch.setattr(regression, "BASELINE_RESULTS", absent / "baseline")
    monkeypatch.setattr(neighbor_prediction, "CANDIDATE_RESULTS", absent)
    small_grids(monkeypatch)
    inputs = ["--input", str(table / "county_storm.csv"), "--features", str(table / "candidate_features.csv")]
    for module, name in ((regression, "regression_metrics.json"), (neighbor_prediction, "neighbor_metrics.json"),
                         (allocation_backtest, "expected_allocation_summary.json")):
        monkeypatch.setattr("sys.argv", ["prog", *inputs, "--output-dir", str(tmp_path / module.__name__)])
        module.main()
        assert json.loads((tmp_path / module.__name__ / name).read_text())["design"]["candidate"] == "C3"
    summary = rolling_evaluation.run(table / "county_storm.csv", tmp_path / "rolling", seasons=SEASONS,
                                     setting_names=["primary"], features_path=table / "candidate_features.csv")
    assert summary["design"]["candidate"] == "C3" and not absent.parent.exists()


# ------------------------------------------------------------------------------------- fixed-split backtest

def test_backtest_forecast_policies_take_the_adopted_extras_and_nothing_else(table, tmp_path, monkeypatch):
    small_grids(monkeypatch)
    csv_path, features = table / "county_storm.csv", table / "candidate_features.csv"
    for design in ("adopted", "original"):
        allocation_backtest.run(csv_path, tmp_path / design, design=design, features_path=features)
    summaries = {design: json.loads((tmp_path / design / "expected_allocation_summary.json").read_text())
                 for design in ("adopted", "original")}
    counties = {design: read(tmp_path / design / "expected_allocation_counties.csv") for design in summaries}
    unchanged = ("storm_id", "fips_code", "scored", "observed_excess_customers_out", "fleet_budget", "size_only_crews",
                 "unconditional_crews", "oracle_crews")
    for row, base in zip(counties["adopted"], counties["original"], strict=True):
        assert {key: row[key] for key in unchanged} == {key: base[key] for key in unchanged}
    assert summaries["adopted"]["benchmarks"] == summaries["original"]["benchmarks"]
    assert summaries["adopted"]["models"]["size_only"] == summaries["original"]["models"]["size_only"]
    for name in ("ridge", "rf"):
        assert any(row[f"{name}_forecast_customers_out"] != base[f"{name}_forecast_customers_out"]
                   for row, base in zip(counties["adopted"], counties["original"]))
    design = summaries["adopted"]["design"]
    assert design["candidate"] == "C3" and design["feature_names"] == {"linear": LINEAR, "neighbor": NEIGHBOR}
    assert design["forecast_policies"] == {"knn": "neighbor", "tree": "neighbor", "rf": "neighbor", "ridge": "linear"}
    assert summaries["adopted"]["provenance"]["features_read"]
    assert "design" not in summaries["original"] and "provenance" not in summaries["original"]
    # The Ridge point forecast is regression.py's Ridge on the same design, and the forest (one grid point here)
    # neighbor_prediction.py's forest on the same design, county by county on the scored test rows.
    for name, models in (("adopted", None), ("original", "original")):
        metrics = regression.run(csv_path, tmp_path / f"regression_{name}", design=models, features_path=features)
        neighbors = neighbor_prediction.run(csv_path, tmp_path / f"neighbor_{name}", design=models,
                                            features_path=features, write_weights=False)
        assert summaries[name]["models"]["ridge"]["parameters"] == metrics["selected_parameters"]["ridge"]
        ridge = {(row["storm_id"], row["fips_code"]): float(row["ridge_predicted_excess_customers_out"])
                 for row in read(tmp_path / f"regression_{name}" / "regression_predictions.csv")
                 if row["split"] == "test"}
        forest = {(row["storm_id"], row["fips_code"]): float(row["rf_predicted_excess_customers_out"])
                  for row in read(tmp_path / f"neighbor_{name}" / "neighbor_predictions.csv") if row["split"] == "test"}
        scored = [row for row in counties[name] if row["scored"] == "True"]
        assert scored and len(scored) == len(ridge) == len(forest)
        for row in scored:
            key = (row["storm_id"], row["fips_code"])
            assert float(row["ridge_forecast_customers_out"]) == pytest.approx(ridge[key], rel=1e-12, abs=1e-9)
            assert float(row["rf_forecast_customers_out"]) == pytest.approx(forest[key], rel=1e-12, abs=1e-9)
        assert neighbors["feature_names"] == (NEIGHBOR if models is None else list(FEATURE_NAMES))


# ------------------------------------------------------------------------------------- robustness refits

def test_rolling_robustness_refits_use_the_adopted_design(table, runs, tmp_path, monkeypatch):
    small_grids(monkeypatch)
    run = rolling_evaluation.run
    monkeypatch.setattr(rolling_evaluation, "run", lambda *args, **kwargs: run(*args, seasons=SEASONS, **kwargs))
    storm = read(runs["adopted"][1] / "rolling_storms.csv")[0]["storm_id"]
    csv_path, features = table / "county_storm.csv", table / "candidate_features.csv"
    rr.refit_without(csv_path, storm, tmp_path / "adopted" / storm, features_path=features)
    rr.refit_without(csv_path, storm, tmp_path / "original" / storm, design="original")
    adopted = json.loads((tmp_path / "adopted" / storm / "rolling_summary.json").read_text())
    original = json.loads((tmp_path / "original" / storm / "rolling_summary.json").read_text())
    assert rr.recorded_design(adopted) == "adopted" and adopted["design"]["candidate"] == "C3"
    assert rr.recorded_design(original) == "original" and "design" not in original
    # The features left the storm with the table, and the summary names the full inputs.
    assert adopted["refit_without"]["storm_id"] == storm
    assert adopted["refit_without"]["features_sha256"] == regression.sha256(features)
    full_table = regression.sha256(csv_path)
    assert adopted["refit_without"]["input_sha256"] == full_table != adopted["provenance"]["input_sha256"]
    assert original["refit_without"]["features"] is None
    for folder in ("adopted", "original"):
        assert storm not in {row["storm_id"] for row in read(tmp_path / folder / storm / "rolling_storms.csv")}
    # A saved refit of another design than the main run's is refused.
    primary = rr.load_storms(runs["adopted"][1] / "rolling_storms.csv")["primary"]
    assert rr.refit_report(primary, tmp_path / "adopted", "adopted")[storm]["design"] == "adopted"
    with pytest.raises(ValueError, match="original design and the main run the adopted design"):
        rr.refit_report(primary, tmp_path / "original", "adopted")


@pytest.mark.parametrize("design", ["adopted", "original"])
def test_rolling_robustness_main_refits_with_the_main_runs_design(table, runs, tmp_path, monkeypatch, design):
    results = tmp_path / "results"
    results.mkdir()
    for name in ("rolling_storms.csv", "rolling_summary.json"):
        shutil.copy(runs[design][1] / name, results / name)
    calls = []
    monkeypatch.setattr(rr, "refit_without", lambda input_path, storm_id, output_dir, design=None, features_path=None:
                        calls.append((storm_id, design, features_path)))
    base = ["prog", "--results-dir", str(results), "--input", str(table / "county_storm.csv"), "--features",
            str(table / "candidate_features.csv"), "--refit"]
    wrong, right = (base + ["--original"], base) if design == "adopted" else (base, base + ["--original"])
    monkeypatch.setattr("sys.argv", wrong)
    with pytest.raises(SystemExit, match=f"records the {design} design"):
        rr.main()
    assert not calls
    monkeypatch.setattr("sys.argv", right)
    rr.main()
    assert len(calls) == rr.INFLUENTIAL and {call[1] for call in calls} == {design}
    report = json.loads((results / "rolling_robustness.json").read_text())
    assert report["design"]["name"] == design
    assert report["design"].get("candidate") == ("C3" if design == "adopted" else None)


def test_rolling_robustness_refuses_candidate_runs(table, runs, tmp_path, monkeypatch):
    """A candidate run's summary carries a 'candidate' block, not a 'design' block: it is refused whatever the flags,
    before any refit or report, and so is a saved refit that is a candidate run."""
    summaries = {name: json.loads((runs[name][1] / "rolling_summary.json").read_text()) for name in runs}
    assert "candidate" in summaries["C3"] and "design" not in summaries["C3"]
    with pytest.raises(SystemExit, match="candidate C3"):
        rr.recorded_design(summaries["C3"])
    assert rr.recorded_design(summaries["adopted"]) == "adopted"
    assert rr.recorded_design(summaries["original"]) == "original"
    calls = []
    monkeypatch.setattr(rr, "refit_without", lambda *args, **kwargs: calls.append(args))
    copy = tmp_path / "c3"
    copy.mkdir()
    for name in ("rolling_storms.csv", "rolling_summary.json"):
        shutil.copy(runs["C3"][1] / name, copy / name)
    base = ["prog", "--results-dir", str(copy), "--input", str(table / "county_storm.csv"), "--features",
            str(table / "candidate_features.csv")]
    for flags in ([], ["--refit"], ["--refit", "--original"], ["--original"]):
        monkeypatch.setattr("sys.argv", base + flags)
        with pytest.raises(SystemExit, match="candidate C3"):
            rr.main()
    assert not calls and sorted(path.name for path in copy.iterdir()) == ["rolling_storms.csv", "rolling_summary.json"]
    # A saved refit with a candidate block is refused when the main run's report reads it back.
    storm = read(runs["adopted"][1] / "rolling_storms.csv")[0]["storm_id"]
    refit = tmp_path / "leave_out" / storm
    refit.mkdir(parents=True)
    write(refit / "rolling_storms.csv", [row for row in read(runs["C3"][1] / "rolling_storms.csv")
                                         if row["storm_id"] != storm])
    shutil.copy(runs["C3"][1] / "rolling_summary.json", refit / "rolling_summary.json")
    primary = rr.load_storms(runs["adopted"][1] / "rolling_storms.csv")["primary"]
    with pytest.raises(SystemExit, match="candidate C3"):
        rr.refit_report(primary, tmp_path / "leave_out", "adopted")


def test_rolling_robustness_never_works_inside_results_candidates(table, runs, tmp_path, monkeypatch):
    """Any --results-dir inside results/candidates is refused before anything is read or written: an empty folder
    gives the refusal, not a missing file, and a folder holding a main run's files keeps exactly those files."""
    real = regression.CANDIDATE_RESULTS
    for folder in (real, real / "baseline", real / "C3"):
        with pytest.raises(SystemExit, match="rolling_robustness never writes inside"):
            regression.guard_outside_candidates(folder, "rolling_robustness")
    candidates = tmp_path / "results" / "candidates"  # a stand-in, so a refusal that failed would write nothing real
    monkeypatch.setattr(regression, "CANDIDATE_RESULTS", candidates)
    calls = []
    monkeypatch.setattr(rr, "refit_without", lambda *args, **kwargs: calls.append(args))
    for folder in (candidates / "baseline", candidates / "C3", candidates):
        folder.mkdir(parents=True, exist_ok=True)
        argv = ["prog", "--results-dir", str(folder), "--input", str(table / "county_storm.csv"), "--features",
                str(table / "candidate_features.csv")]
        for flags in ([], ["--refit"]):
            monkeypatch.setattr("sys.argv", argv + flags)
            with pytest.raises(SystemExit, match="rolling_robustness never writes inside"):
                rr.main()  # no rolling files there yet, so a run past the guard would fail to read them
            for name in ("rolling_storms.csv", "rolling_summary.json"):
                shutil.copy(runs["adopted"][1] / name, folder / name)
            before = sorted(path.name for path in folder.iterdir())
            with pytest.raises(SystemExit, match="rolling_robustness never writes inside"):
                rr.main()
            assert sorted(path.name for path in folder.iterdir()) == before
            for name in ("rolling_storms.csv", "rolling_summary.json"):
                (folder / name).unlink()
    assert not calls
    # refit_without, called directly, refuses such a folder too, before anything runs.
    monkeypatch.undo()
    monkeypatch.setattr(regression, "CANDIDATE_RESULTS", candidates)
    monkeypatch.setattr(rolling_evaluation, "run", lambda *args, **kwargs: calls.append(args))
    storm = read(runs["adopted"][1] / "rolling_storms.csv")[0]["storm_id"]
    for folder in (candidates / "baseline" / "leave_out" / storm, candidates / "leave_out" / storm):
        with pytest.raises(SystemExit, match="rolling_robustness never writes inside"):
            rr.refit_without(table / "county_storm.csv", storm, folder, features_path=table / "candidate_features.csv")
        assert not folder.exists()
    assert not calls


def test_rolling_robustness_refits_follow_the_main_runs_censored_switch(table, runs, tmp_path, monkeypatch):
    """Refits fitted under another STORM_JOIN_EXCLUDE_CENSORED setting than the main run's would be compared with its
    losses as if they were the same model: --refit refuses a switch that differs from what the main summary records,
    and a saved refit made with the other setting is refused when read back. A report without --refit fits nothing."""
    results = tmp_path / "results"
    results.mkdir()
    for name in ("rolling_storms.csv", "rolling_summary.json"):
        shutil.copy(runs["adopted"][1] / name, results / name)
    calls = []
    monkeypatch.setattr(rr, "refit_without", lambda *args, **kwargs: calls.append(args))
    argv = ["prog", "--results-dir", str(results), "--input", str(table / "county_storm.csv"), "--features",
            str(table / "candidate_features.csv")]
    monkeypatch.setattr(regression, "EXCLUDE_CENSORED", True)  # as an exported STORM_JOIN_EXCLUDE_CENSORED=1 sets it
    monkeypatch.setattr("sys.argv", argv + ["--refit"])
    with pytest.raises(SystemExit, match="unset STORM_JOIN_EXCLUDE_CENSORED"):
        rr.main()
    assert not calls and not (results / "rolling_robustness.json").exists()
    monkeypatch.setattr("sys.argv", argv)
    rr.main()  # without --refit nothing is fitted, so the switch does not matter
    assert (results / "rolling_robustness.json").exists()
    # A main run fitted under the switch needs it for its refits too.
    summary = json.loads((results / "rolling_summary.json").read_text())
    summary["eligibility"]["exclude_censored_from_fitting"] = True
    (results / "rolling_summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(regression, "EXCLUDE_CENSORED", False)
    monkeypatch.setattr("sys.argv", argv + ["--refit"])
    with pytest.raises(SystemExit, match="export STORM_JOIN_EXCLUDE_CENSORED=1"):
        rr.main()
    assert not calls
    # A saved refit made with the other setting is refused when the report reads it back.
    storm = read(runs["adopted"][1] / "rolling_storms.csv")[0]["storm_id"]
    refit = tmp_path / "leave_out" / storm
    refit.mkdir(parents=True)
    write(refit / "rolling_storms.csv", [row for row in read(runs["adopted"][1] / "rolling_storms.csv")
                                         if row["storm_id"] != storm])
    saved = json.loads((runs["adopted"][1] / "rolling_summary.json").read_text())
    (refit / "rolling_summary.json").write_text(json.dumps(saved))
    primary = rr.load_storms(runs["adopted"][1] / "rolling_storms.csv")["primary"]
    assert storm in rr.refit_report(primary, tmp_path / "leave_out", "adopted", False)
    saved["eligibility"]["exclude_censored_from_fitting"] = True
    (refit / "rolling_summary.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="differ in STORM_JOIN_EXCLUDE_CENSORED"):
        rr.refit_report(primary, tmp_path / "leave_out", "adopted", False)
    assert storm in rr.refit_report(primary, tmp_path / "leave_out", "adopted", True)


# ------------------------------------------------------------------------------------- SPO+

def spo_calls(name):
    """Every call in an SPO+ module, by function name, with its positional count and keywords (parsed, so torch is
    not needed)."""
    tree = ast.parse((Path(regression.__file__).parent / name).read_text())
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            calls.append((function, len(node.args), {keyword.arg for keyword in node.keywords}))
    return calls


def test_spo_experiments_follow_the_adopted_design_with_an_original_option(table):
    """Both SPO+ experiments resolve their design as the fixed-split backtest does: the adopted design by default,
    the 11 base features with --original. Every feature matrix comes from a fitted Design, never from bare
    features_for or the file-reading forecast_rosters, whose rows carry no candidate columns. The smoke tests run
    both designs end to end; they need torch."""
    for name in SPO_MODULES:
        calls = spo_calls(name)
        functions = {function for function, _, _ in calls}
        assert {"forecast_entry", "candidate_features_path", "read_table", "group_rosters", "add_design_arguments",
                "requested_design", "adopted_design_record", "run_provenance", "guard_outside_candidates"} <= functions, name
        assert not functions & {"features_for", "forecast_rosters"}, name
        assert [positional for function, positional, _ in calls if function == "load_splits"] == [2], name
        source = (Path(regression.__file__).parent / name).read_text()
        assert "list(FEATURE_NAMES)" not in source and "``--original``" in source, name
    # The helpers' defaults, which --original relies on: 11 columns everywhere, on rows without candidate columns.
    rows = read(table / "county_storm.csv")
    eligible = [row for row in rows if regression.exclusion_reason(row) is None]
    fit = [row for row in eligible if int(row["season"]) < 2023]
    rosters = allocation_backtest.group_rosters(rows, [2023])
    (fit_x, *_), (query_x, _) = allocation_backtest.forecast_design(fit, rosters)
    assert fit_x.shape[1] == query_x.shape[1] == len(regression.features_for(fit[0])) == len(FEATURE_NAMES) == 11
    assert regression.modeling_arrays(fit)[0].shape[1] == 11 and regression.Design().feature_names == FEATURE_NAMES


# ------------------------------------------------------------------------------------- plots

def test_plot_labels_and_thresholds_cover_the_adopted_features():
    pytest.importorskip("matplotlib")
    from storm_join import plot_feature_correlations, plot_tree_diagnostics

    assert set(regression.EXTRA_TRANSFORMS) <= set(plot_feature_correlations.LABELS)
    assert plot_tree_diagnostics.split_threshold("pw", 63.24) == "63.2 kt"
    assert plot_tree_diagnostics.split_threshold("ha_q90", -2.2831) == "-2.283"
    note = plot_feature_correlations.design_note(C3.linear, "Ridge")
    assert "adopted C3" in note and "parametric wind excess²" in note
    assert plot_feature_correlations.design_note((), "Ridge") is None
