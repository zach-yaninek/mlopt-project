"""Tests of the exploratory run on the real storms (storm_join/simulation_real.py): the output guard, the frozen
inputs, the training fleets over eligible counties (the Day-4 review's finding G-3), P and its resamples, and one
season end to end on the conftest synthetic table."""

import csv
import json

import numpy as np
import pytest

from storm_join import regression, rolling_evaluation
from storm_join import simulation_real as real
from storm_join.regression import RESULTS

from conftest import FIELDS, synthetic_rows, write_candidate_features

SETTINGS = {setting.name: setting for setting in rolling_evaluation.all_settings()}


def test_output_guard_refuses_candidates_and_main_outputs(tmp_path):
    for path in (RESULTS / "candidates" / "real.json", RESULTS / "rolling_summary.json",
                 RESULTS / "simulation" / "replications.csv.gz", RESULTS / "simulation" / "other.json", RESULTS):
        with pytest.raises(SystemExit):
            real.guard_output(path)
    assert real.guard_output(real.OUTPUT) == real.OUTPUT.resolve()
    assert real.guard_output(tmp_path / "real.json", smoke=True) == (tmp_path / "real.json").resolve()
    with pytest.raises(SystemExit):
        real.guard_output(real.OUTPUT, smoke=True)  # a smoke run never writes the real record


def pilot_record(tmp_path, arms, fitted=True):
    record = {"kind": "gendfl_pilot", "complete": True, "arms_after_stop_rule": arms,
              "frozen_betas": {"g1": 10.0, "g2s": 1.0, "g2r": 0.1, "g2p": 1.0},
              "probe": {"g2s_25pct": {"fitted": fitted}},
              "stop_rule": {arm: {"proceeds": arm in arms} for arm in ("g2s", "g2r", "g1")}}
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(record))
    return path


def test_frozen_inputs_follow_the_pilot_and_config(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"fixed": {"s_gen": 250}}))
    frozen = real.frozen_inputs(pilot_record(tmp_path, ["g0", "g0_80", "g2s", "g1", "g0q", "quantile_fleet"]),
                                config)
    assert frozen["arms"] == ["g0", "g0_80", "g2s", "g1", "quantile_fleet"]  # G2-r failed; no perfect-proxy pair
    assert frozen["betas"] == {"g1": 10.0, "g2s": 1.0} and frozen["s_gen"] == 250 and frozen["g2s_25"]
    plan = real.arm_settings(frozen["arms"], frozen["g2s_25"])
    assert plan["g0"] == real.SETTINGS and plan["quantile_fleet"] == real.SETTINGS
    assert plan["g2s"] == ("primary", "fleet_50pct", "fleet_100pct") and plan["g1"] == real.FINETUNED_SETTINGS
    assert real.arm_settings(["g2s"], False)["g2s"] == ("fleet_50pct", "fleet_100pct")
    assert real.frozen_inputs(pilot_record(tmp_path, ["g0"]), tmp_path / "missing.json")["s_gen"] == 500
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"kind": "gendfl_pilot", "complete": False}))
    with pytest.raises(SystemExit):
        real.frozen_inputs(incomplete, config)


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """The conftest synthetic table and candidate features, written and read as the pipeline reads them."""
    folder = tmp_path_factory.mktemp("real_table")
    path = folder / "county_storm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(synthetic_rows(seed=4, storms_per_season=2, counties_per_storm=5))
    with path.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    features = write_candidate_features(folder / "candidate_features.csv", written)
    return path, features, regression.read_table(path, features)


def test_training_fleets_cover_the_eligible_counties(table):
    pytest.importorskip("torch")
    from storm_join import simulation_generator as sg

    _, _, table_rows = table
    seasons, alpha, setting = range(2015, 2023), {"alpha": 0.3}, SETTINGS["fleet_50pct"]
    # The synthetic table has ineligible rows, so the two fleets differ there, as on the real table.
    mixed = [storm for storm, fleet in real.eligible_fleets(table_rows, seasons, alpha, setting).items()
             if fleet != sg.out_of_season_fleets(table_rows, seasons, alpha, setting.fleet_fraction)[storm]]
    ineligible = {row["storm_id"] for row in table_rows if regression.exclusion_reason(row) is not None}
    assert set(mixed) <= ineligible
    rows = [row for row in table_rows if regression.exclusion_reason(row) is None]  # as in a simulated table
    full = sg.out_of_season_fleets(rows, seasons, alpha, setting.fleet_fraction)
    assert real.eligible_fleets(rows, seasons, alpha, setting) == full
    target = next(row for row in rows if row["season"] == "2017")
    changed = [dict(row, overlapping_outage_window="1") if row is target else row for row in rows]
    assert regression.exclusion_reason(next(row for row in changed if row["fips_code"] == target["fips_code"]
                                            and row["storm_id"] == target["storm_id"])) is not None
    ours = real.eligible_fleets(changed, seasons, alpha, setting)
    theirs = sg.out_of_season_fleets(changed, seasons, alpha, setting.fleet_fraction)
    assert set(ours) == set(theirs)
    assert all(ours[storm] == theirs[storm] for storm in ours if storm != target["storm_id"])
    assert ours[target["storm_id"]] <= theirs[target["storm_id"]]
    # The storm's eligible-county fleet is the fraction of the forecast summed over its remaining counties.
    forecasts = sg.out_of_season_forecasts([row for row in changed if regression.exclusion_reason(row) is None],
                                           seasons, alpha, setting.customers_per_crew)
    storms, sizes, crews = forecasts[2017]
    position = storms.index(target["storm_id"])
    start = sum(sizes[:position])
    expected = setting.fleet_fraction * crews[start:start + sizes[position]].sum()
    roster = sum(row["storm_id"] == target["storm_id"] for row in rows)
    assert sizes[position] == roster - 1 and ours[target["storm_id"]] == pytest.approx(expected)


def test_p_matrix_reproduces_the_pipelines_bootstrap():
    rng = np.random.default_rng(3)
    storms = 23
    rows = []
    for k in range(storms):
        oracle = rng.uniform(0, 5)
        losses = oracle + rng.uniform(0, 30, size=3)
        rows.append({"scored_counties": 3 if k != 4 else 0, "oracle_loss": oracle, "unconditional_loss": losses[0],
                     "quantile_loss": losses[1], "gen_mle_el_loss": losses[2], "fleet": 10.0, "realized_demand": 12.0})
    policies = ["unconditional", "quantile", "gen_mle_el"]
    summary = rolling_evaluation.bootstrap_summary(rows, policies, np.random.default_rng(0))
    scores = real.setting_scores(rows, policies, np.random.default_rng(0))
    for name in policies:
        assert scores["policies"][name]["prescriptiveness"] == pytest.approx(
            summary["policies"][name]["prescriptiveness"], abs=1e-12)
        assert scores["policies"][name]["prescriptiveness_95ci"] == summary["policies"][name]["prescriptiveness_95ci"]
    scored = [row for row in rows if row["scored_counties"]]
    losses = np.array([[row[f"{name}_loss"] for name in policies] for row in scored])
    oracle = np.array([row["oracle_loss"] for row in scored])
    index = np.random.default_rng(0).integers(0, len(scored), size=(rolling_evaluation.BOOTSTRAP_DRAWS, len(scored)))
    draws = real.p_matrix(losses, oracle, 0, index)
    pair = next(item for item in scores["paired_differences"] if item["minus"] == "quantile")
    assert pair["interval"] == real.interval(draws[:, 2] - draws[:, 1])
    point = real.p_matrix(losses, oracle, 0, np.arange(len(scored))[None, :])[0]
    assert pair["difference"] == pytest.approx(point[2] - point[1], abs=1e-12)
    weights = np.full(len(scored), 1 / len(scored))
    from storm_join.risk_allocation import cvar
    assert scores["policies"]["quantile"]["tail_loss_cvar90"] == pytest.approx(cvar(losses[:, 1], weights, 0.9))


def test_one_season_end_to_end(table):
    pytest.importorskip("torch")
    path, features, _ = table
    plan = {"g0": ["primary", "fleet_100pct"], "g0_80": ["fleet_100pct"], "g2s": ["fleet_100pct"],
            "g1": ["primary", "fleet_100pct"], "quantile_fleet": ["primary", "fleet_100pct"]}
    job = {"season": 2023, "table": str(path), "features": str(features), "settings": ["primary", "fleet_100pct"],
           "plan": plan, "betas": {"g2s": 1.0, "g1": 1.0}, "s_gen": 40,
           "overrides": {"contrastive_steps": 3, "task_steps": 3, "training_samples": 30}}
    payload = real.run_season(job)
    assert payload["season"] == 2023 and payload["failures"] == []
    assert set(payload["settings"]) == {"primary", "fleet_100pct"}
    names = {"primary": ["gen_mle_el", "gen_mle_cvar_90", "gen_task_el", "gen_task_cvar_90", "quantile_fleet"],
             "fleet_100pct": ["gen_mle_el", "gen_mle_cvar_90", "gen_mle80_el", "gen_mle80_cvar_90", "gendfl_scen_el",
                              "gendfl_scen_cvar_90", "gen_task_el", "gen_task_cvar_90", "quantile_fleet"]}
    for setting, rows in payload["settings"].items():
        assert rows and all(np.isfinite(row[f"{name}_loss"]) for row in rows
                            for name in (*rolling_evaluation.POLICIES, *names[setting]))
        assert "gendfl_scen_el_loss" not in rows[0] or setting == "fleet_100pct"
    fits = {(fit["arm"], fit["setting"]) for fit in payload["fits"]}
    assert {("g0", "primary"), ("g2s", "fleet_100pct"), ("g1", "primary"), ("quantile_fleet", "primary")} <= fits
    assert payload["selections"]["ridge"] and payload["seconds"]["pipeline"] > 0
    json.dumps(payload)  # the worker's payload crosses a process boundary as plain data


def test_storms_without_scored_counties_have_matching_missing_losses():
    assert real.loss_difference(None, None) == 0.0 and real.loss_difference(None, "") == 0.0
    assert real.loss_difference(None, 3.0) == float("inf") and real.loss_difference(2.0, "") == float("inf")
    assert real.loss_difference(10.0, "10.0") == 0.0
    assert real.loss_difference(10.0, 10.5) == pytest.approx(0.5 / 10.5)
    # The real table has one test storm without scored counties: its saved losses are empty cells.
    unscored = [row for row in real.saved_losses().values() if row["scored_counties"] == "0"]
    assert unscored and all(row["quantile_loss"] == "" for row in unscored)
