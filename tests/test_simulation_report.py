"""Tests of the simulation study's report (storm_join/simulation_plan.md, "Tests", item 11): the categories on
constructed differences, bootstrap row 0 against the point estimates, identical policies, the verdict rules and an
end-to-end summary on a small synthetic set of aggregates."""

import gzip
import json
import math

import numpy as np
import pytest

from storm_join import simulation_report as report
from storm_join import simulation_run as run


def item(value, low, high):
    return {"value": value, "interval": [low, high]}


# ------------------------------------------------------------------------------------------------ the general rule

@pytest.mark.parametrize("value, low, high, expected", [
    (0.08, 0.01, 0.15, "favors A"),
    (0.05, 0.001, 0.09, "favors A"),  # delta itself counts, with lo > 0
    (-0.08, -0.15, -0.01, "favors B"),
    (0.01, -0.03, 0.04, "equivalent"),
    (0.02, 0.005, 0.045, "equivalent"),  # inside (-delta, delta) and excluding 0: equivalent, noted nonzero
    (0.03, 0.01, 0.07, "nonzero, size unresolved"),
    (-0.03, -0.07, -0.01, "nonzero, size unresolved"),
    (0.08, -0.01, 0.15, "unresolved"),  # large but the interval includes 0
    (0.0, -0.06, 0.06, "unresolved"),
    (0.04, -0.05, 0.049, "unresolved"),  # the lower bound reaches -delta exactly
])
def test_general_rule(value, low, high, expected):
    assert report.category(item(value, low, high)) == expected


def test_general_rule_undefined_and_nonzero_note():
    assert report.category(None) == report.UNDEFINED
    assert report.category({"value": 0.1, "interval": None}) == report.UNDEFINED
    assert report.labeled(item(0.02, 0.005, 0.045))["nonzero"] is True
    assert "nonzero" not in report.labeled(item(0.01, -0.03, 0.04))
    assert report.labeled(item(0.2, 0.1, 0.3), flat=True)["category"] == report.FLAT


def test_ceiling_rule():
    assert report.ceiling_category(item(0.06, 0.01, 0.1), flat=False) == "room"
    assert report.ceiling_category(item(0.06, -0.01, 0.1), flat=False) == "unresolved"
    assert report.ceiling_category(item(0.02, 0.01, 0.049), flat=False) == "no room"
    assert report.ceiling_category(item(0.3, 0.2, 0.4), flat=True) == report.FLAT
    assert report.no_room("no room") and report.no_room(report.FLAT) and not report.no_room("unresolved")


NO_FLAT = {"tail": False, "mean": False}


@pytest.mark.parametrize("tail, mean, share, flats, expected", [
    (item(0.10, 0.02, 0.18), item(-0.01, -0.04, 0.02), item(0, -1, 1), NO_FLAT, "helps"),
    (item(0.10, 0.02, 0.18), item(-0.12, -0.2, -0.05), item(0, -1, 1), NO_FLAT, "trades"),
    (item(0.10, 0.02, 0.18), item(-0.04, -0.09, 0.01), item(0, -1, 1), NO_FLAT, "helps_unresolved"),
    (item(0.01, -0.02, 0.04), item(0, -1, 1), item(0, -1, 1), NO_FLAT, "no_gain"),
    (item(-0.10, -0.18, -0.02), item(0, -1, 1), item(0, -1, 1), NO_FLAT, "hurts"),
    (item(0.03, -0.02, 0.08), item(0, -1, 1), item(0, -1, 1), NO_FLAT, "unresolved"),
    (item(0.10, 0.02, 0.18), item(0, -1, 1), item(0.001, -0.002, 0.004), {"tail": False, "mean": True}, "helps"),
    (item(0.10, 0.02, 0.18), item(0, -1, 1), item(0.004, 0.001, 0.008), {"tail": False, "mean": True},
     "helps_unresolved"),
    (item(0.10, 0.02, 0.18), item(0, -1, 1), item(0, -1, 1), {"tail": True, "mean": False}, "flat"),
])
def test_tail_verdicts(tail, mean, share, flats, expected):
    for names in (report.Q1_NAMES, report.Q3_NAMES):
        verdict = report.tail_verdict(tail, mean, share, flats, names)
        assert verdict == names.get(expected, expected)


def test_mean_only_and_companion_rules():
    assert report.mean_verdict(item(0.1, 0.02, 0.2), NO_FLAT) == "adds value"
    assert report.mean_verdict(item(-0.1, -0.2, -0.02), NO_FLAT) == "harms"
    assert report.mean_verdict(item(0.0, -0.03, 0.03), NO_FLAT) == "no value"
    assert report.mean_verdict(item(0.02, -0.03, 0.07), NO_FLAT) == "unresolved"
    assert report.mean_verdict(item(0.1, 0.02, 0.2), {"tail": False, "mean": True}) == report.FLAT
    assert report.companion_category(item(-0.1, -0.2, -0.02)) == "carries over"
    assert report.companion_category(item(0.1, 0.02, 0.2)) == "reverses"
    assert report.companion_category(item(0.0, -0.01, 0.01)) == "equivalent"


def test_widening_and_clopper_pearson():
    assert [round(report.widening(r), 2) for r in (30, 20, 15, 12)] == [1.06, 1.10, 1.13, 1.17]
    assert math.isnan(report.widening(1))
    low, high = report.clopper_pearson(30, 30)
    assert high == 1.0 and low == pytest.approx(0.025 ** (1 / 30), rel=1e-9)
    low, high = report.clopper_pearson(0, 20)
    assert low == 0.0 and high == pytest.approx(1 - 0.025 ** (1 / 20), rel=1e-9)


def test_clause_logic():
    assert report.combine(["confirmed", "not checked", "confirmed"]) == "confirmed"
    assert report.combine(["confirmed", "unresolved"]) == "unresolved"
    assert report.combine(["unresolved", "contradicted"]) == "contradicted"
    assert report.combine(["not checked"]) == "not checked"


def test_detectable_difference():
    sd, r = 0.1, 20
    se = sd / math.sqrt(r)
    from scipy import stats
    expected = max(0.05 + 0.84 * se, (stats.t.ppf(0.975, r - 1) + 0.84) * se)
    assert report.detectable(sd, r) == pytest.approx(expected)
    assert report.detectable(None, r) is None


# ------------------------------------------------------------------------------------------- pooled statistics

FIELDS = ("storms", "sum_mean", "sum_cvar_80", "sum_cvar_90", "sum_cvar_95", "sum_weighted_mean", "sum_shortage",
          "sum_share_short", "sum_any_short", "sum_idle", "sum_held_back", "sum_realized_loss", "storm_tail_80",
          "storm_tail_80_effective_storms", "storm_tail_90", "storm_tail_90_effective_storms", "realized_tail_80",
          "realized_tail_90", "sum_regret_cvar_90", "sum_relative_regret_10", "storms_relative_regret_10",
          "sum_relative_regret_100", "storms_relative_regret_100", "relative_regret_10_largest_1",
          "relative_regret_10_largest_2", "relative_regret_10_largest_3", "binding_storms",
          "sum_p_demand_above_fleet", "median_expected_demand_over_fleet", "top3_gap_share")

# Mean and tail levels per policy (relative to the covariate-free plan's 1.0), before replication noise.
LEVELS = {"unconditional": (1.00, 1.00), "oracle": (0.40, 0.60), "EL*": (0.80, 0.93), "CV*": (0.83, 0.90),
          "quantile": (0.87, 0.94), "storm_scenarios": (0.86, 0.93), "cvar_90": (0.89, 0.925), "ridge": (0.90, 0.96),
          "rf": (0.855, 0.93), "knn": (0.88, 0.95), "tree": (0.89, 0.95), "gen_mle_el": (0.85, 0.94),
          "gen_mle_cvar_90": (0.86, 0.92), "cvar_80": (0.88, 0.93), "cvar_95": (0.90, 0.925),
          "robust": (0.92, 0.95), "size_only": (0.97, 0.98), "practitioner": (0.96, 0.99)}


def synthetic_rows(layout, cell, settings, sets, replications, config_hash, seed=0, levels=LEVELS):
    rng = np.random.default_rng(seed)
    rows = []
    for replication in range(replications):
        scale = rng.uniform(800, 1200)
        for setting in settings:
            for set_name in sets:
                storms = 20 if set_name == "main" else 10
                shared = {"binding_storms": 11, "sum_p_demand_above_fleet": 9.5,
                          "median_expected_demand_over_fleet": 1.3, "top3_gap_share": 0.4}
                for policy, (mean, tail) in levels.items():
                    noise = rng.normal(0, 0.004, size=3)
                    row = {"layout": layout, "cell": cell, "replication": replication, "config_hash": config_hash,
                           "pilot": 0, "setting": setting, "analysis_set": set_name, "policy": policy,
                           "storms": storms, **shared}
                    row["sum_mean"] = storms * scale * (mean + noise[0])
                    row["sum_cvar_90"] = storms * 3 * scale * (tail + noise[1])
                    row["sum_cvar_80"] = row["sum_cvar_90"] * 0.8
                    row["sum_cvar_95"] = row["sum_cvar_90"] * 1.2
                    row["sum_weighted_mean"] = row["sum_mean"] / scale
                    row["sum_realized_loss"] = storms * scale * (mean + noise[2])
                    for field in ("sum_shortage", "sum_share_short", "sum_any_short", "sum_idle", "sum_held_back"):
                        row[field] = storms * 0.5
                    row["storm_tail_90"] = 6 * scale * tail
                    row["storm_tail_80"] = 4 * scale * tail
                    row["storm_tail_90_effective_storms"] = 3.0
                    row["storm_tail_80_effective_storms"] = 5.0
                    row["realized_tail_80"] = 5 * scale * mean
                    row["realized_tail_90"] = 7 * scale * mean
                    if policy != "oracle":
                        row["sum_regret_cvar_90"] = storms * scale * max(tail - 0.9, 0)
                        row["sum_relative_regret_10"] = storms * max(tail - 0.9, 0)
                        row["storms_relative_regret_10"] = storms
                        row["sum_relative_regret_100"] = storms * max(mean - 0.8, 0)
                        row["storms_relative_regret_100"] = storms
                        for k in (1, 2, 3):
                            row[f"relative_regret_10_largest_{k}"] = max(tail - 0.9, 0) * (4 - k)
                    rows.append(row)
    return rows


def write_folder(folder, rows, blocks):
    folder.mkdir(parents=True, exist_ok=True)
    calibration = folder / "calibration.json"
    calibration.write_text(json.dumps({"rho_levels": {"simulated_icc": {"B0": 0.39, "R+": 0.43}},
                                       "inputs": {"table_sha256": "x"}}))
    (folder / "config.json").write_text(json.dumps(blocks))
    hashes = {block["layout"]: run.configuration_hash(block, calibration) for block in blocks.values()}
    for row in rows:
        row["config_hash"] = hashes[row["layout"]]
    fields = ["layout", "cell", "replication", "config_hash", "pilot", "setting", "analysis_set", "policy", *FIELDS]
    run.write_gzip_csv(folder / "replications.csv.gz", fields, rows)
    return hashes


def rolling_block(cells):
    return {"rolling": {"harness": "rolling", "layout": "rolling", "pilot": False, "arms": ["g0"],
                        "cells": {name: {"fleets": fleets, "replications": replications}
                                  for name, (fleets, replications) in cells.items()}}}


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    folder = tmp_path_factory.mktemp("report")
    b0_fleets = ["primary", "fleet_10pct", "fleet_50pct", "fleet_100pct"]
    rows = synthetic_rows("rolling", "B0", b0_fleets, ("main", "seasons_2021_2025", "n_minus_kept"), 8, "", seed=1)
    for seed, cell in enumerate(("TS", "TC", "R+", "F-", "F+", "N-", "N+", "S"), start=2):
        sets = ("main", "n_minus_kept") if cell == "N+" else ("main",)
        rows += synthetic_rows("rolling", cell, ["primary", "fleet_100pct"], sets, 6, "", seed=seed)
    blocks = rolling_block({"B0": (b0_fleets, 8), **{c: (["primary", "fleet_100pct"], 6) for c in
                                                       ("TS", "TC", "R+", "F-", "F+", "N-", "N+", "S")}})
    write_folder(folder, rows, blocks)
    return report.load(folder)


def test_bootstrap_row_zero_is_the_point_estimate(small):
    group = small.group("rolling", "B0", "primary")
    replications = group.replications(*report.REFERENCE_POLICIES, "quantile")
    weights = report.replication_bootstrap(len(replications))
    assert weights.shape == (1 + report.RESAMPLES, len(replications))
    assert np.array_equal(weights[0], np.ones(len(replications)))
    assert np.allclose(weights.sum(axis=1), len(replications))
    resampled = report.Sums(group, replications, weights)
    plain = report.pooled(group, replications)
    for statistic in (report.p_mean, report.p_tail, report.p_pf, report.p_realized):
        assert resampled_value(statistic(resampled, "quantile")) == pytest.approx(
            resampled_value(statistic(plain, "quantile")), rel=1e-12)
    # The pooled ratio of sums, directly from the rows.
    total = {p: sum(float(group.rows[p][r]["sum_cvar_90"]) for r in replications) for p in ("unconditional",
                                                                                              "quantile", "CV*")}
    direct = (total["unconditional"] - total["quantile"]) / (total["unconditional"] - total["CV*"])
    assert resampled_value(report.p_tail(resampled, "quantile")) == pytest.approx(direct, rel=1e-12)
    assert resampled_value(report.p_mean(resampled, "EL*")) == pytest.approx(1.0)
    assert resampled_value(report.p_tail(resampled, "CV*")) == pytest.approx(1.0)


def resampled_value(values):
    return float(np.asarray(values)[0])


def test_identical_policies_give_zero_and_equivalent(small):
    group = small.group("rolling", "B0", "primary")
    group.rows["copy"] = {r: dict(row, policy="copy") for r, row in group.rows["cvar_90"].items()}
    try:
        pair = report.tail_pair(group, "cvar_90", "copy", report.Q1_NAMES)
        assert pair["tail"]["value"] == 0 and pair["tail"]["interval"] == [0, 0]
        assert pair["tail"]["category"] == "equivalent" and pair["mean"]["category"] == "equivalent"
        assert pair["verdict"] == report.Q1_NAMES["no_gain"]
        assert pair["storm_tail"]["category"] == "equivalent"
    finally:
        del group.rows["copy"]


def test_summary_end_to_end(small):
    summary = report.build(small, allow_uncommitted=True)
    cells = {(r["cell"], r["fleet"]) for r in summary["q1"]["cells"]}
    assert ("B0", "10%") in cells and ("TS", "100%") in cells and len(cells) == 4 + 8 * 2
    allowed_ceiling = {"room", "no room", "unresolved", "flat", "undefined"}
    allowed_q1 = set(report.Q1_NAMES.values()) | {"unresolved", "flat", "not run", "undefined"}
    for record in summary["q1"]["cells"]:
        assert record["ceiling"]["category"] in allowed_ceiling
        assert all(pair["verdict"] in allowed_q1 for pair in record["pairs"])
    assert {r["verdict"] for r in summary["q2"]["cells"]} <= {
        "Conditional-distribution methods beat point rules", "Point rules beat them", "mixed or equivalent", "flat"}
    assert set(summary["predictions"]) == {str(k) for k in range(1, 9)}
    assert summary["predictions"]["6"]["outcome"] == "not checked"  # no fixed layout here
    assert summary["q3"]["status"].startswith("the fixed-layout runs")
    # Q4 compares every non-base cell with B0 on the shared replications (0-5), on B0's matching analysis set.
    ts = next(r for r in summary["q4"]["rolling"] if r["cell"] == "TS" and r["fleet"] == "25%")
    assert all(s["replications"] == 6 for s in ts["statistics"])
    s = next(r for r in summary["q4"]["rolling"] if r["cell"] == "S" and r["fleet"] == "25%")
    assert s["statistics"][0]["base_analysis_set"] == "seasons_2021_2025"
    n_minus = next(r for r in summary["q4"]["rolling"] if r["cell"] == "N-" and r["fleet"] == "100%")
    assert n_minus["statistics"][0]["base_analysis_set"] == "n_minus_kept"
    json.dumps(summary)  # serializable


def test_flat_cell_issues_no_tail_category(tmp_path):
    flat = {name: (mean, 1.0 if name != "oracle" else 0.6) for name, (mean, _) in LEVELS.items()}
    rows = synthetic_rows("rolling", "B0", ["primary"], ("main",), 5, "", seed=3, levels=flat)
    write_folder(tmp_path, rows, rolling_block({"B0": (["primary"], 5)}))
    data = report.load(tmp_path)
    record = report.q1(data)["cells"][0]
    assert record["flat_tail"] and record["ceiling"]["category"] == report.FLAT
    assert all(pair["verdict"] == report.FLAT for pair in record["pairs"])


def test_rows_under_other_hashes_or_pilots_are_excluded(tmp_path):
    rows = synthetic_rows("rolling", "B0", ["primary"], ("main",), 4, "", seed=4)
    write_folder(tmp_path, rows, rolling_block({"B0": (["primary"], 4)}))
    extra = synthetic_rows("rolling", "B0", ["primary"], ("main",), 1, "other", seed=5)
    pilot = synthetic_rows("rolling", "B0", ["primary"], ("main",), 1, "", seed=6)
    data = report.load(tmp_path)
    good = data.hashes["rolling"]
    for row in pilot:
        row.update(config_hash=good, pilot=1, replication=7)
    stored = run.read_gzip_csv(tmp_path / "replications.csv.gz")
    fields = list(stored[0])
    run.write_gzip_csv(tmp_path / "replications.csv.gz", fields, stored + extra + pilot)
    data = report.load(tmp_path)
    assert data.group("rolling", "B0", "primary").replications("unconditional") == [0, 1, 2, 3]
    assert sum(data.excluded.values()) == len(extra) + len(pilot)


# ------------------------------------------------------------------------------------------- the review's fixes

GENERATOR_LEVELS = {**LEVELS, "gendfl_scen_el": (0.86, 0.94), "gendfl_scen_cvar_90": (0.865, 0.915),
                    "gen_mle80_el": (0.86, 0.945), "gen_mle80_cvar_90": (0.87, 0.925),
                    "gendfl_regret_el": (0.9, 0.97), "gendfl_regret_cvar_90": (0.91, 0.96),
                    "gen_task_el": (0.84, 0.95), "gen_task_cvar_90": (0.86, 0.93), "quantile_fleet": (0.86, 0.935)}
FIXED = ["primary", "fleet_50pct", "fleet_100pct"]


def fixed_block(cells):
    arms = ("g0", "g0_80", "g2s", "g2r", "g1", "quantile_fleet")
    return {"fixed": {"harness": "fixed", "layout": "fixed", "pilot": False, "arms": list(arms),
                      "arm_fleets": {arm: {cell: list(FIXED) for cell in cells} for arm in arms},
                      "g2s_25pct": True, "betas": {"g1": 10.0, "g2s": 10.0, "g2r": 10.0},
                      "cells": {cell: {"fleets": list(FIXED), "replications": 8} for cell in cells}}}


@pytest.fixture(scope="module")
def fixed_only_b0(tmp_path_factory):
    """A fixed block that plans B0, TC and F+ while only B0 has rows (a partial harness, or failed cells)."""
    folder = tmp_path_factory.mktemp("fixed_partial")
    rows = synthetic_rows("fixed", "B0", FIXED, ("main",), 8, "", seed=31, levels=GENERATOR_LEVELS)
    write_folder(folder, rows, fixed_block(("B0", "TC", "F+")))
    return report.load(folder)


def test_detectable_difference_matches_the_widened_interval(fixed_only_b0):
    group = fixed_only_b0.group("fixed", "B0", "fleet_100pct")
    pair = report.tail_pair(group, report.G2S, report.G0C, report.Q3_NAMES, power=True)
    from scipy import stats
    for key in ("tail", "mean"):
        item, replications = pair[key], pair["replications"]
        half_width = (item["interval"][1] - item["interval"][0]) / 2
        t_se = stats.t.ppf(0.975, replications - 1) * item["replication_sd"] / math.sqrt(replications)
        assert t_se == pytest.approx(half_width, rel=0.25)  # "about the half-width of the widened interval"
        assert item["smallest_detectable"] == report.detectable(item["replication_sd"], replications)


def test_holm_runs_over_the_designed_family(fixed_only_b0):
    values = report.holm_p_values(fixed_only_b0)
    assert set(values) == {f"{cell} {fleet}" for cell in report.HOLM_CELLS for fleet in ("50%", "100%")}
    assert all(values[f"{cell} {fleet}"] is None for cell in ("TC", "F+") for fleet in ("50%", "100%"))
    tested = report.holm(values, report.HOLM_ALPHA)
    assert len(tested) == 6 and min(entry["threshold"] for entry in tested.values()) == pytest.approx(0.05 / 6)
    summary = report.q3(fixed_only_b0)
    assert summary["overall"]["holm_comparisons"] == 6


def test_relative_regret_table_survives_arms_without_shared_replications(tmp_path):
    rows = synthetic_rows("fixed", "B0", FIXED, ("main",), 6, "", seed=32, levels=GENERATOR_LEVELS)
    rows = [row for row in rows if not (row["setting"] == "fleet_50pct" and (
        (row["policy"].startswith("gen_task") and row["replication"] >= 3)
        or (row["policy"].startswith("gen_mle_") and row["replication"] < 3)))]
    write_folder(tmp_path, rows, fixed_block(("B0",)))
    table = report.relative_regret_table(report.load(tmp_path).group("fixed", "B0", "fleet_50pct"))
    missing = [item for item in table["differences"] if item["a"].startswith("gen_task")]
    assert missing and all(item["status"] == report.NOT_RUN for item in missing)


def test_companion_notes_nonzero_equivalence_and_regret_counts(small):
    group = small.group("rolling", "B0", "primary")
    S = report.base_sums(group, ("cvar_90", "ridge"))
    item = report.companion(np.array([0.02] + [0.01, 0.03] * 1000), S.n, {})
    assert item["category"] == "equivalent" and item["nonzero"] is True
    table = report.policy_table(group)
    row = table["quantile"]
    assert row["relative_regret_10_storms"] == 8 * 20 and row["relative_regret_10_storms_left_out"] == 0
    assert row["relative_regret_100_storms"] == 8 * 20 and "relative_regret_100_top3_share" in row
