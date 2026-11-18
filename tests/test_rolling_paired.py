"""Paired differences between the rolling evaluation's policies, on the synthetic rebuilt-schema table."""

import csv
import json
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
from storm_join import regression, rolling_evaluation, rolling_paired  # noqa: E402
from storm_join.neighbor_prediction import write_csv  # noqa: E402

DRAWS = 40
POLICIES = list(rolling_evaluation.POLICIES)


@pytest.fixture
def evaluated(county_storm_csv, candidate_features_csv, tmp_path, monkeypatch):
    """A rolling run with the small grids of tests/test_rolling_evaluation.py and 40 storm resamples."""
    monkeypatch.setattr(rolling_evaluation, "GRIDS", {
        "knn": [{"k": 5}, {"k": 10}],
        "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
        "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
    })
    monkeypatch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None, 1.0))
    monkeypatch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1, 2))
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", DRAWS)
    # The paired module must draw as many resamples as the run did.
    monkeypatch.setattr(rolling_paired, "BOOTSTRAP_DRAWS", DRAWS)
    output = tmp_path / "rolling"
    rolling_evaluation.run(county_storm_csv, output, seasons=(2023, 2024), features_path=candidate_features_csv)
    return output


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows):
    return {(row["setting"], row["first"], row["second"], row["metric"]): row for row in rows}


def scored_storms(results_dir):
    """Per setting, in file order, the scored storms' losses (storms x POLICIES) and perfect foresight's losses."""
    storms = {}
    for row in read(results_dir / "rolling_storms.csv"):
        losses, oracle = storms.setdefault(row["setting"], ([], []))
        if int(row["scored_counties"]):
            losses.append([float(row[f"{name}_loss"]) for name in POLICIES])
            oracle.append(float(row["oracle_loss"]))
    return {name: (np.array(losses), np.array(oracle)) for name, (losses, oracle) in storms.items()}


def tail_mean(values):
    """Mean of the costliest 20% along the last axis, the storm at the boundary counted for its share."""
    ordered = -np.sort(-values, axis=-1)
    mass = (1 - rolling_evaluation.TAIL_LEVEL) * values.shape[-1]
    whole = int(np.floor(mass + 1e-9))
    partial = ordered[..., whole] * (mass - whole) if whole < values.shape[-1] else 0.0
    return (ordered[..., :whole].sum(axis=-1) + partial) / mass


def direct_statistics(losses, oracle):
    """P, mean loss, tail loss and tail regret per policy, straight from the definitions; leading axes are draws."""
    anchor = POLICIES.index("unconditional")
    means = losses.mean(axis=-2)
    gap = means[..., [anchor]] - oracle.mean(axis=-1)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(gap > 1e-9, (means[..., [anchor]] - means) / gap, np.nan)
    regret = losses - oracle[..., None]
    return {"prescriptiveness": p, "mean_storm_loss": means,
            "tail_loss_cvar80": tail_mean(np.swapaxes(losses, -1, -2)),
            "tail_regret_cvar80": tail_mean(np.swapaxes(regret, -1, -2))}


def test_reproduces_the_summary_and_writes_every_ordered_pair(evaluated, tmp_path, monkeypatch, capsys):
    rows, record = rolling_paired.run(evaluated, tmp_path / "paired")
    summary = json.loads((evaluated / "rolling_summary.json").read_text())
    names = [setting.name for setting in rolling_evaluation.all_settings()]
    checks = len(rolling_paired.METRICS) + len(rolling_paired.OWN_INTERVALS) + len(rolling_paired.ANCHOR_INTERVALS)
    assert record["reproduction"]["checks"] == len(names) * len(POLICIES) * checks
    assert record["reproduction"]["largest_scaled_difference"] <= rolling_paired.TOLERANCE
    table = read(tmp_path / "paired" / rolling_paired.TABLE)
    assert list(table[0]) == ["setting", "first", "second", "metric", "value", "ci_low", "ci_high", "storms"]
    assert len(table) == len(rows) == len(names) * len(POLICIES) * (len(POLICIES) - 1) * 4 == record["table"]["rows"]
    assert {(row["first"], row["second"]) for row in table} == {(a, b) for a in POLICIES for b in POLICIES if a != b}
    assert [row["setting"] for row in table[::len(table) // len(names)]] == names
    # Within a setting the ordered pairs follow the summary's policy order, each with the four statistics in turn.
    assert [(row["first"], row["second"], row["metric"]) for row in table if row["setting"] == names[0]] == [
        (first, second, metric) for first in POLICIES for second in POLICIES if first != second
        for metric in rolling_paired.METRICS]
    assert {row["storms"] for row in table} == {"6"}
    # The rows against the covariate-free policy repeat the summary's own values and paired intervals.
    pairs = keyed(table)
    for name in names:
        saved = summary["settings_results"][name]["policies"]
        for policy in (policy for policy in POLICIES if policy != "unconditional"):
            def row(metric):
                return pairs[(name, policy, "unconditional", metric)]
            assert float(row("prescriptiveness")["value"]) == saved[policy]["prescriptiveness"]
            for interval_key, metric in rolling_paired.ANCHOR_INTERVALS.items():
                assert [float(row(metric)["ci_low"]), float(row(metric)["ci_high"])] == pytest.approx(
                    saved[policy][interval_key], rel=1e-12)
                assert float(row(metric)["value"]) == pytest.approx(
                    saved[policy][metric] - saved["unconditional"][metric], rel=1e-12, abs=1e-12)
    sidecar = json.loads((tmp_path / "paired" / rolling_paired.SIDECAR).read_text())
    assert sidecar == record
    assert (sidecar["draws"], sidecar["seed"], sidecar["tail_level"]) == (DRAWS, 0, 0.8)
    assert [setting["name"] for setting in sidecar["settings"]] == names
    assert {setting["storms"] for setting in sidecar["settings"]} == {6}
    assert sidecar["policies"] == POLICIES and sidecar["metrics"] == list(rolling_paired.METRICS)
    assert sidecar["protocol"] == rolling_paired.__doc__.split("\n\n", 1)[1].strip()
    assert sidecar["design"] == {"name": regression.ADOPTED, "candidate": regression.ADOPTED_CANDIDATE,
                                 "label": regression.ADOPTION_LABEL}
    assert sidecar["run"] == {"exclude_censored_from_fitting": False}
    for name in ("rolling_summary.json", "rolling_storms.csv"):
        assert sidecar["provenance"]["inputs"][name] == {"path": str(evaluated / name),
                                                         "sha256": regression.sha256(evaluated / name)}
    assert sidecar["table"]["sha256"] == regression.sha256(tmp_path / "paired" / rolling_paired.TABLE)
    assert not list((tmp_path / "paired").glob("tmp*"))
    # The command line writes the same table.
    monkeypatch.setattr(sys, "argv", ["rolling_paired", "--results-dir", str(evaluated),
                                      "--output-dir", str(tmp_path / "cli")])
    rolling_paired.main()
    assert f"reproduce all {record['reproduction']['checks']} saved values and intervals" in capsys.readouterr().out
    assert (tmp_path / "cli" / rolling_paired.TABLE).read_bytes() == (tmp_path / "paired" /
                                                                      rolling_paired.TABLE).read_bytes()


def test_differences_are_antisymmetric(evaluated, tmp_path):
    rows, _ = rolling_paired.run(evaluated, tmp_path / "paired")
    pairs = keyed(read(tmp_path / "paired" / rolling_paired.TABLE))
    assert len(pairs) == len(rows)
    for (setting, first, second, metric), row in pairs.items():
        partner = pairs[(setting, second, first, metric)]
        assert float(row["value"]) == -float(partner["value"])
        assert float(row["ci_low"]) == pytest.approx(-float(partner["ci_high"]), rel=1e-12, abs=1e-12)
        assert float(row["ci_high"]) == pytest.approx(-float(partner["ci_low"]), rel=1e-12, abs=1e-12)


def test_full_sample_values_match_a_direct_computation(evaluated, tmp_path):
    rolling_paired.run(evaluated, tmp_path / "paired")
    pairs = keyed(read(tmp_path / "paired" / rolling_paired.TABLE))
    for name, (losses, oracle) in scored_storms(evaluated).items():
        statistics = direct_statistics(losses, oracle)
        for metric, values in statistics.items():
            for i, first in enumerate(POLICIES):
                for j, second in enumerate(POLICIES):
                    if i != j:
                        assert float(pairs[(name, first, second, metric)]["value"]) == pytest.approx(
                            values[i] - values[j], rel=1e-9, abs=1e-9), (name, first, second, metric)


def test_intervals_come_from_the_runs_resamples_and_contain_their_values(evaluated, tmp_path):
    """The resamples are rebuilt here as bootstrap_summary draws them, one stream in the summary's setting order. An
    interval must contain its value wherever at least two resampled differences lie on each side of it: with 40
    resamples the 2.5 and 97.5 percentiles then fall between the value and the outermost resamples."""
    rolling_paired.run(evaluated, tmp_path / "paired")
    pairs = keyed(read(tmp_path / "paired" / rolling_paired.TABLE))
    summary = json.loads((evaluated / "rolling_summary.json").read_text())
    storms = scored_storms(evaluated)
    stream = np.random.default_rng(rolling_evaluation.SEED)
    checked = contained = 0
    for setting in summary["settings"]:
        losses, oracle = storms[setting["name"]]
        draws = stream.integers(0, len(oracle), size=(DRAWS, len(oracle)))
        statistics = direct_statistics(losses[draws], oracle[draws])
        for metric, values in statistics.items():
            for i, first in enumerate(POLICIES):
                for j, second in enumerate(POLICIES):
                    if i == j:
                        continue
                    row = pairs[(setting["name"], first, second, metric)]
                    differences = values[:, i] - values[:, j]
                    differences = differences[np.isfinite(differences)]
                    low, high, value = float(row["ci_low"]), float(row["ci_high"]), float(row["value"])
                    assert [low, high] == pytest.approx(list(np.percentile(differences, [2.5, 97.5])), rel=1e-9,
                                                        abs=1e-9)
                    checked += 1
                    slack = 1e-9 * max(1.0, abs(value))
                    if (differences <= value + slack).sum() >= 2 and (differences >= value - slack).sum() >= 2:
                        assert low - slack <= value <= high + slack, (setting["name"], first, second, metric)
                        contained += 1
    assert checked == len(pairs) and contained >= 0.9 * checked


def test_an_altered_summary_or_storm_file_is_refused_and_nothing_is_written(evaluated, tmp_path, monkeypatch):
    def copy_with(change=None, storms=None):
        """A copy of the run whose saved summary results, or storm rows, are altered in place."""
        folder = tmp_path / f"altered_{len(list(tmp_path.glob('altered_*')))}"
        folder.mkdir()
        rows = read(evaluated / "rolling_storms.csv")
        if storms is not None:
            storms(next(row for row in rows if row["setting"] == "primary" and int(row["scored_counties"])))
        write_csv(folder / "rolling_storms.csv", rows)
        summary = json.loads((evaluated / "rolling_summary.json").read_text())
        if change is not None:
            change(summary["settings_results"])
        (folder / "rolling_summary.json").write_text(json.dumps(summary))
        return folder

    def shift(setting, policy, key, position, amount):
        """Move one bound of a saved interval by ``amount`` times the larger of 1 and its magnitude."""
        def change(results):
            bounds = results[setting]["policies"][policy][key]
            bounds[position] += amount * max(1.0, abs(bounds[position]))
        return change

    output = tmp_path / "paired"
    for setting, policy, key in (("primary", "quantile", "prescriptiveness_95ci"),
                                 ("fixed_25_cpc_2000", "robust", "tail_regret_minus_unconditional_95ci")):
        folder = copy_with(shift(setting, policy, key, 0, 1e-6))
        with pytest.raises(ValueError, match=f"{setting} {policy} {key}: saved"):
            rolling_paired.run(folder, output)
        assert not output.exists() or not any(output.iterdir())

    # A value the summary leaves undefined must be undefined here too.
    def undefined(results):
        results["primary"]["policies"]["quantile"]["prescriptiveness"] = None

    with pytest.raises(ValueError, match="primary quantile prescriptiveness: saved None"):
        rolling_paired.run(copy_with(undefined), output)
    assert not output.exists()
    # Storm rows that are not the summary's own: a scored storm marked unscored, a changed loss, or a setting the
    # summary does not have.
    for storms, message in ((lambda row: row.update(scored_counties="0"), "primary: 6 scored storms in the summary, 5"),
                            (lambda row: row.update(quantile_loss=float(row["quantile_loss"]) + 1),
                             "primary quantile mean_storm_loss: saved"),
                            (lambda row: row.update(setting="elsewhere"), "rolling_storms.csv holds the settings")):
        with pytest.raises(ValueError, match=message):
            rolling_paired.run(copy_with(storms=storms), output)
        assert not output.exists()
    # A difference within the tolerance passes.
    rolling_paired.run(copy_with(shift("primary", "quantile", "prescriptiveness_95ci", 0, 1e-12)), output)
    assert (output / rolling_paired.TABLE).exists()
    # Resamples that are not the run's own are refused too, and leave the earlier outputs as they were.
    before = (output / rolling_paired.TABLE).read_bytes()
    monkeypatch.setattr(rolling_paired, "BOOTSTRAP_DRAWS", DRAWS + 1)
    with pytest.raises(ValueError, match="do not reproduce"):
        rolling_paired.run(evaluated, output)
    assert (output / rolling_paired.TABLE).read_bytes() == before


def fake_run(folder, settings):
    """A rolling run folder from synthetic storm losses, summarized by rolling_evaluation.bootstrap_summary as its
    run() summarizes them: one default_rng(SEED) stream, one setting after another."""
    rng = np.random.default_rng(rolling_evaluation.SEED)
    storm_rows, results = [], {}
    for name, storms in settings.items():
        rows = []
        for index, (scored, oracle, anchor, others) in enumerate(storms):
            rows.append({"setting": name, "storm_id": f"AL{index:02d}2020", "scored_counties": scored,
                         "fleet": 10.0, "realized_demand": 12.0, "oracle_loss": oracle if scored else None,
                         **{f"{policy}_loss": (None if not scored else anchor if policy == "unconditional" else
                                               oracle + others[position])
                            for position, policy in enumerate(POLICIES)}})
        storm_rows += rows
        results[name] = rolling_evaluation.bootstrap_summary(rows, POLICIES, rng)
    folder.mkdir()
    write_csv(folder / "rolling_storms.csv", storm_rows)
    (folder / "rolling_summary.json").write_text(json.dumps(
        {"settings": [{"name": name} for name in settings], "settings_results": results}, default=str))
    return results


def test_unscored_settings_and_undefined_p_follow_the_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", DRAWS)
    monkeypatch.setattr(rolling_paired, "BOOTSTRAP_DRAWS", DRAWS)
    noise = np.random.default_rng(9)

    def storm(oracle, gap):
        return 3, oracle, oracle + gap, noise.uniform(0, 1 + gap, len(POLICIES))

    results = fake_run(tmp_path / "run", {
        "ordinary": [storm(noise.uniform(0, 5), noise.uniform(1, 3)) for _ in range(5)],
        # No scored storm: bootstrap_summary draws nothing, so the next setting's resamples come next in the stream.
        "unscored": [(0, None, None, None)] * 3,
        # The covariate-free policy matches perfect foresight in three storms of four, so P is undefined in every
        # resample without the fourth.
        "partly_undefined": [storm(1.0, 0.0), storm(2.0, 0.0), storm(0.5, 0.0), storm(1.0, 2.0)],
        "undefined": [storm(1.0, 0.0), storm(3.0, 0.0)],
        # Perfect foresight loses nothing and the covariate-free policy loses 2e-9 in the second storm, so its mean
        # exceeds perfect foresight's by exactly GAP_TOLERANCE and P is undefined; the resamples that draw the second
        # storm twice exceed it and define P.
        "gap_at_threshold": [storm(0.0, 0.0), storm(0.0, 2e-9)],
    })
    assert results["unscored"] == {"test_storms": 0, "policies": {}}
    assert results["undefined"]["policies"]["ridge"]["prescriptiveness"] is None
    threshold = results["gap_at_threshold"]["policies"]["ridge"]
    assert threshold["prescriptiveness"] is None and threshold["prescriptiveness_95ci"] is not None
    rows, record = rolling_paired.run(tmp_path / "run", tmp_path / "paired")
    assert record["reproduction"]["largest_scaled_difference"] <= rolling_paired.TOLERANCE
    assert [setting["storms"] for setting in record["settings"]] == [5, 0, 4, 2, 2]
    counts = {setting["name"]: setting["storms"] for setting in record["settings"]}
    assert all(row["storms"] == counts[row["setting"]] for row in rows)
    assert {row["setting"] for row in rows} == {"ordinary", "partly_undefined", "undefined", "gap_at_threshold"}
    pairs = keyed(read(tmp_path / "paired" / rolling_paired.TABLE))
    at_threshold = pairs[("gap_at_threshold", "ridge", "unconditional", "prescriptiveness")]
    assert at_threshold["value"] == ""
    assert [float(at_threshold["ci_low"]), float(at_threshold["ci_high"])] == threshold["prescriptiveness_95ci"]
    partly = pairs[("partly_undefined", "ridge", "unconditional", "prescriptiveness")]
    saved = results["partly_undefined"]["policies"]["ridge"]
    assert float(partly["value"]) == saved["prescriptiveness"]
    assert [float(partly["ci_low"]), float(partly["ci_high"])] == saved["prescriptiveness_95ci"]
    undefined = pairs[("undefined", "ridge", "quantile", "prescriptiveness")]
    assert (undefined["value"], undefined["ci_low"], undefined["ci_high"]) == ("", "", "")
    assert pairs[("undefined", "ridge", "quantile", "mean_storm_loss")]["ci_low"] != ""


def test_output_folders_are_guarded(tmp_path):
    run_dir = tmp_path / "run"
    rolling_paired.guard_output_dir(run_dir, tmp_path / "anywhere")
    rolling_paired.guard_output_dir(regression.RESULTS, tmp_path / "anywhere")
    rolling_paired.guard_output_dir(regression.RESULTS, regression.RESULTS)
    rolling_paired.guard_output_dir(regression.SENSITIVITY_RESULTS, regression.SENSITIVITY_RESULTS)
    # A folder of storm_join/results takes its own run's differences only, and results/candidates none.
    for results_dir, output_dir in ((run_dir, regression.RESULTS), (regression.SENSITIVITY_RESULTS, regression.RESULTS),
                                    (regression.RESULTS, regression.SENSITIVITY_RESULTS)):
        with pytest.raises(SystemExit, match="takes the paired differences of its own rolling run only"):
            rolling_paired.guard_output_dir(results_dir, output_dir)
    for results_dir in (regression.BASELINE_RESULTS, run_dir):
        with pytest.raises(SystemExit, match="rolling_paired never writes inside"):
            rolling_paired.guard_output_dir(results_dir, regression.BASELINE_RESULTS)
    # run() refuses before it reads anything; run_dir does not exist, so without the guard it would fail on reading.
    with pytest.raises(SystemExit, match="takes the paired differences of its own rolling run only"):
        rolling_paired.run(run_dir, regression.RESULTS)


def test_the_sidecar_records_what_sets_the_run_apart(evaluated, tmp_path):
    """A censored-label sensitivity run, a fleet-sizing variant or a refit without one storm has the main run's
    design, so the sidecar copies what its summary records about it."""
    folder = tmp_path / "variant"
    folder.mkdir()
    (folder / "rolling_storms.csv").write_bytes((evaluated / "rolling_storms.csv").read_bytes())
    summary = json.loads((evaluated / "rolling_summary.json").read_text())
    summary["eligibility"]["exclude_censored_from_fitting"] = True
    summary["fleet_sizing"] = {"forecast": "adopted", "scale": 0.8}
    summary["refit_without"] = {"storm_id": "AL012024"}
    (folder / "rolling_summary.json").write_text(json.dumps(summary))
    _, record = rolling_paired.run(folder, tmp_path / "paired")
    assert record["run"] == {"exclude_censored_from_fitting": True, "fleet_sizing": summary["fleet_sizing"],
                             "refit_without": summary["refit_without"]}
    assert record["design"]["name"] == regression.ADOPTED
