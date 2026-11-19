"""Paired differences between every two policies of the rolling-origin evaluation.

Run from the project root with `python -m storm_join.rolling_paired`. It reads
`rolling_summary.json` and `rolling_storms.csv` from a rolling run's folder
(--results-dir, default storm_join/results) and writes
`rolling_paired_differences.csv` and its sidecar `rolling_paired_differences.json`
to --output-dir (default storm_join/results).

The summary saves each policy's own intervals and its differences from the
covariate-free policy only. Two policies are scored on the same storms, so the
difference between them is resampled on the same storms too. This module
regenerates the storm resamples of `rolling_evaluation.bootstrap_summary`: one
numpy.random.default_rng(SEED) stream draws integers(0, n, size=(BOOTSTRAP_DRAWS,
n)) for the n scored storms of each setting, one setting after another in the
summary's order, with the storms in rolling_storms.csv's order; a setting
without a scored storm draws nothing. Before writing anything it checks, in
every setting, that the scored storms match the summary's count and reproduce
every policy's saved mean storm loss, P, tail loss and tail regret, and that
the resamples reproduce its saved P and tail-loss intervals and its saved
paired intervals against the covariate-free policy. Each regenerated number
must be within TOLERANCE times the larger of 1 and the saved number's
magnitude, and a number must be undefined here exactly where the summary leaves
it undefined. If any check fails, nothing is written.

For every setting with a scored storm and every ordered pair of distinct
policies, in the summary's order, it then reports first minus second for four
statistics: P, mean storm loss, tail loss (the mean loss of the costliest 20%
of scored storms, TAIL_LEVEL) and tail regret (the same tail of each storm's
loss minus perfect foresight's). Each row holds the full-sample difference, the
2.5 and 97.5 percentiles of the difference over the resamples, and the number
of scored storms. P is undefined unless the covariate-free mean loss exceeds
perfect foresight's by more than GAP_TOLERANCE, as in the summary: its interval
leaves out the resamples where it is undefined, and a P cell is empty where
there is no value. A positive P difference, or a negative loss difference,
favors the first policy. Perfect foresight is the P = 1 anchor, not a policy,
so it has no rows. The sidecar records, besides the design, what sets the
rolling run apart from the main run of that design (recorded_run).
"""

import argparse
import csv
import json
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import regression
from .neighbor_prediction import write_csv
from .regression import ORIGINAL, RESULTS, sha256
from .risk_allocation import cvar
from .rolling_evaluation import BOOTSTRAP_DRAWS, SEED, TAIL_LEVEL


ANCHOR = "unconditional"
# bootstrap_summary leaves P undefined unless the covariate-free mean loss tops perfect foresight's by more than this.
GAP_TOLERANCE = 1e-9
TOLERANCE = 1e-9
PERCENTILES = (2.5, 97.5)
# The statistics, named as the summary names them, in the order each pair's rows list them.
METRICS = ("prescriptiveness", "mean_storm_loss", "tail_loss_cvar80", "tail_regret_cvar80")
# The intervals the summary saves for each policy and the statistic each resamples: the policy's own statistic, or
# its difference from the covariate-free policy.
OWN_INTERVALS = {"prescriptiveness_95ci": "prescriptiveness", "tail_loss_cvar80_95ci": "tail_loss_cvar80"}
ANCHOR_INTERVALS = {"loss_minus_unconditional_95ci": "mean_storm_loss",
                    "tail_minus_unconditional_95ci": "tail_loss_cvar80",
                    "tail_regret_minus_unconditional_95ci": "tail_regret_cvar80"}
TABLE = "rolling_paired_differences.csv"
SIDECAR = "rolling_paired_differences.json"
# Blocks of a rolling summary that mark a run other than the main run of its design, copied into the sidecar.
RUN_BLOCKS = ("fleet_sizing", "refit_without")


def guard_output_dir(results_dir, output_dir):
    """Refuse an output folder inside results/candidates, or a folder of storm_join/results other than the run's own.

    results/candidates holds the pre-registered evaluation's runs, where only the model commands write
    (regression.guard_outside_candidates). Every other folder of storm_join/results holds one run's outputs, so the
    paired differences written there must come from the rolling run in that same folder.
    """
    regression.guard_outside_candidates(output_dir, "rolling_paired")
    output, results = Path(output_dir).resolve(), RESULTS.resolve()
    if (output == results or results in output.parents) and output != Path(results_dir).resolve():
        raise SystemExit(f"{output} is a folder of storm_join/results, so it takes the paired differences of its own "
                         f"rolling run only, not those of {results_dir}; pass --results-dir {output}, or an "
                         "--output-dir outside storm_join/results")


def summary_layout(summary):
    """The summary's setting names and policies, in its order.

    Every setting with a scored storm must list the same policies, the covariate-free policy among them.
    """
    names = [setting["name"] for setting in summary["settings"]]
    if list(summary["settings_results"]) != names:
        raise ValueError(f"The summary lists the settings {names} but holds results for "
                         f"{list(summary['settings_results'])}")
    listed = {tuple(summary["settings_results"][name]["policies"]) for name in names} - {()}
    if not listed:
        raise ValueError("No setting of the summary has a scored storm")
    if len(listed) > 1 or ANCHOR not in next(iter(listed)):
        raise ValueError(f"The summary's settings must all list the same policies, {ANCHOR} among them: {listed}")
    return names, list(next(iter(listed)))


def load_storms(path, policies):
    """Per setting, in file order, the scored storms' losses (storms x policies) and perfect foresight's losses.

    A setting whose storms are all unscored maps to empty arrays.
    """
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"setting", "scored_counties", "oracle_loss", *(f"{name}_loss" for name in policies)} \
            - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks the columns {sorted(missing)}")
        storms = {}
        for row in reader:
            losses, oracle = storms.setdefault(row["setting"], ([], []))
            if int(row["scored_counties"]):
                losses.append([float(row[f"{name}_loss"]) for name in policies])
                oracle.append(float(row["oracle_loss"]))
    return {name: (np.array(losses, dtype=float).reshape(len(oracle), len(policies)), np.array(oracle, dtype=float))
            for name, (losses, oracle) in storms.items()}


def statistics(losses, oracle, anchor):
    """P, mean storm loss, tail loss and tail regret of every policy (the columns of ``losses``) over these storms.

    The computation is bootstrap_summary's: P is NaN for every policy unless the covariate-free mean loss exceeds
    perfect foresight's by more than GAP_TOLERANCE, and each tail is the CVaR at TAIL_LEVEL with equal storm weights.
    """
    means = losses.mean(axis=0)
    gap = means[anchor] - oracle.mean()
    prescriptiveness = (means[anchor] - means) / gap if gap > GAP_TOLERANCE else np.full(len(means), np.nan)
    weights = np.full(len(losses), 1 / len(losses))
    regret = losses - oracle[:, None]
    return {
        "prescriptiveness": prescriptiveness, "mean_storm_loss": means,
        "tail_loss_cvar80": np.array([cvar(losses[:, column], weights, TAIL_LEVEL) for column in range(len(means))]),
        "tail_regret_cvar80": np.array([cvar(regret[:, column], weights, TAIL_LEVEL)
                                        for column in range(len(means))]),
    }


def resampled(losses, oracle, anchor, rng):
    """The full-sample statistics, and their values in each storm resample drawn from ``rng`` as bootstrap_summary
    draws them (draws x policies per statistic)."""
    point = statistics(losses, oracle, anchor)
    draws = rng.integers(0, len(oracle), size=(BOOTSTRAP_DRAWS, len(oracle)))
    sampled = [statistics(losses[draw], oracle[draw], anchor) for draw in draws]
    return point, {metric: np.array([sample[metric] for sample in sampled]) for metric in METRICS}


def interval(values):
    """The 2.5 and 97.5 percentiles of the finite values, or None without any, as bootstrap_summary takes them."""
    values = values[np.isfinite(values)]
    return [float(np.percentile(values, q)) for q in PERCENTILES] if len(values) else None


def missing(value):
    """None or NaN: a P the summary saves as None, or an interval without any finite resample."""
    return value is None or (np.ndim(value) == 0 and np.isnan(value))


def discrepancy(saved, regenerated):
    """The largest difference between a saved value or interval and its regenerated counterpart, each scaled by the
    larger of 1 and the saved magnitude: 0 when both are missing (None or NaN), infinite when only one is."""
    if missing(saved) or missing(regenerated):
        return 0.0 if missing(saved) and missing(regenerated) else np.inf
    saved, regenerated = np.atleast_1d(np.asarray(saved, dtype=float)), np.atleast_1d(np.asarray(regenerated, float))
    if saved.shape != regenerated.shape:
        return np.inf
    scaled = np.abs(regenerated - saved) / np.maximum(1.0, np.abs(saved))
    return float(scaled.max()) if np.isfinite(scaled).all() else np.inf


def reproduction(name, saved, policies, point, samples):
    """Every saved value and interval of one setting against its regenerated counterpart, as (scaled difference,
    message naming both) per check."""
    anchor = policies.index(ANCHOR)
    checks = []
    for column, policy in enumerate(policies):
        regenerated = {metric: point[metric][column] for metric in METRICS}
        regenerated |= {key: interval(samples[metric][:, column]) for key, metric in OWN_INTERVALS.items()}
        regenerated |= {key: interval(samples[metric][:, column] - samples[metric][:, anchor])
                        for key, metric in ANCHOR_INTERVALS.items()}
        record = saved["policies"].get(policy, {})
        checks += [(discrepancy(record.get(key), value), f"{name} {policy} {key}: saved {record.get(key)}, "
                                                         f"regenerated {value}")
                   for key, value in regenerated.items()]
    return checks


def setting_rows(name, policies, point, samples, storms):
    """One row per ordered pair of distinct policies and statistic: first minus second, with its interval."""
    rows = []
    for first, second in permutations(range(len(policies)), 2):
        for metric in METRICS:
            value = point[metric][first] - point[metric][second]
            bounds = interval(samples[metric][:, first] - samples[metric][:, second]) or ["", ""]
            rows.append({"setting": name, "first": policies[first], "second": policies[second], "metric": metric,
                         "value": float(value) if np.isfinite(value) else "", "ci_low": bounds[0],
                         "ci_high": bounds[1], "storms": storms})
    return rows


def paired_differences(summary, storms):
    """Every setting's paired rows, once the regenerated resamples reproduce the summary.

    ``storms`` is load_storms' output. Returns the rows, each setting's number of scored storms, and a record of the
    check; raises ValueError, naming the first failures, if any saved value or interval is not reproduced.
    """
    names, policies = summary_layout(summary)
    if set(storms) != set(names):
        raise ValueError(f"rolling_storms.csv holds the settings {sorted(storms)} and the summary {names}")
    rng = np.random.default_rng(SEED)
    rows, counts, checks, failures = [], {}, [], []
    for name in names:
        losses, oracle = storms[name]
        saved = summary["settings_results"][name]
        counts[name] = len(oracle)
        if saved["test_storms"] != len(oracle):
            failures.append(f"{name}: {saved['test_storms']} scored storms in the summary, {len(oracle)} in "
                            "rolling_storms.csv")
        if not len(oracle):
            continue  # bootstrap_summary draws nothing for a setting without a scored storm
        point, samples = resampled(losses, oracle, policies.index(ANCHOR), rng)
        checks += reproduction(name, saved, policies, point, samples)
        rows += setting_rows(name, policies, point, samples, len(oracle))
    failures += [message for difference, message in checks if not difference <= TOLERANCE]
    if failures:
        raise ValueError(f"The regenerated storm resamples do not reproduce the saved summary ({len(failures)} "
                         "failures), so nothing is written: " + "; ".join(failures[:5]))
    record = {"checks": len(checks), "tolerance": TOLERANCE,
              "largest_scaled_difference": max((difference for difference, _ in checks), default=0.0)}
    return rows, counts, record


def recorded_design(summary):
    """The rolling run's forecast design in brief: the name, candidate and label of its summary's 'design' block, or
    the original design, with the candidate's ID for a pre-registered candidate run."""
    if summary.get("design"):
        return {key: summary["design"].get(key) for key in ("name", "candidate", "label")}
    candidate = summary.get("candidate")
    return {"name": ORIGINAL, **({"candidate": candidate.get("id")} if isinstance(candidate, dict) else {})}


def recorded_run(summary):
    """What sets the rolling run apart from the main run of its design, which the design label does not show: whether
    it left the lower-bound labels out of fitting (STORM_JOIN_EXCLUDE_CENSORED=1, under the summary's 'eligibility'),
    and the summary's 'fleet_sizing' block (a fleet-sizing variant) and 'refit_without' block (a refit without one
    storm) when it has them."""
    eligibility = summary.get("eligibility") or {}
    return {"exclude_censored_from_fitting": bool(eligibility.get("exclude_censored_from_fitting", False)),
            **{key: summary[key] for key in RUN_BLOCKS if key in summary}}


def provenance(*paths):
    """The commit and the storm_join files changed since it (from regression.provenance), and every input's path
    and SHA-256."""
    record = regression.provenance(paths[0])
    return {"commit": record["commit"],
            "storm_join_files_changed_since_commit": record["storm_join_files_changed_since_commit"],
            "inputs": {Path(path).name: {"path": str(path), "sha256": sha256(path)} for path in paths}}


def write_outputs(output_dir, rows, record):
    """Write the table and its sidecar through a temporary folder, so a failed run leaves no partial table.

    The sidecar records the table's columns, rows and SHA-256. The table is replaced first, so a failure in between
    leaves a sidecar whose SHA-256 no longer matches it.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        table, sidecar = Path(temp) / TABLE, Path(temp) / SIDECAR
        write_csv(table, rows)
        record = {**record, "table": {"file": TABLE, "columns": list(rows[0]), "rows": len(rows),
                                      "sha256": sha256(table)}}
        sidecar.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        table.replace(output_dir / TABLE)
        sidecar.replace(output_dir / SIDECAR)
    return record


def run(results_dir=RESULTS, output_dir=RESULTS):
    """Check the regenerated resamples against the rolling run in ``results_dir``, then write every pair's
    differences to ``output_dir``. Nothing is written unless every check passes. Returns the rows and the sidecar."""
    guard_output_dir(results_dir, output_dir)
    summary_path, storms_path = Path(results_dir) / "rolling_summary.json", Path(results_dir) / "rolling_storms.csv"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _, policies = summary_layout(summary)
    rows, counts, check = paired_differences(summary, load_storms(storms_path, policies))
    record = write_outputs(output_dir, rows, {
        "protocol": __doc__.split("\n\n", 1)[1].strip(),
        "draws": BOOTSTRAP_DRAWS, "seed": SEED, "tail_level": TAIL_LEVEL, "percentiles": list(PERCENTILES),
        "settings": [{**setting, "storms": counts[setting["name"]]} for setting in summary["settings"]],
        "policies": policies, "metrics": list(METRICS),
        "reproduction": check,
        "design": recorded_design(summary),
        "run": recorded_run(summary),
        "provenance": provenance(summary_path, storms_path),
    })
    return rows, record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="folder of the rolling run, holding rolling_summary.json and rolling_storms.csv "
                             "(default: storm_join/results)")
    parser.add_argument("--output-dir", type=Path, default=RESULTS,
                        help=f"folder for {TABLE} and {SIDECAR} (default: storm_join/results); a folder of "
                             "storm_join/results must be the rolling run's own, and results/candidates is refused")
    args = parser.parse_args()
    guard_output_dir(args.results_dir, args.output_dir)
    rows, record = run(args.results_dir, args.output_dir)
    check = record["reproduction"]
    print(f"The regenerated resamples reproduce all {check['checks']} saved values and intervals in "
          f"{len(record['settings'])} settings (largest scaled difference {check['largest_scaled_difference']:.1e})")
    print(f"Wrote {record['table']['rows']} rows to {args.output_dir / TABLE}, and {args.output_dir / SIDECAR}")
    # The first setting's P differences of its highest-P policy from every other policy.
    first = record["settings"][0]
    pairs = {(row["first"], row["second"]): row for row in rows
             if row["setting"] == first["name"] and row["metric"] == "prescriptiveness" and row["value"] != ""}
    p_values = {policy: row["value"] for (policy, second), row in pairs.items() if second == ANCHOR}
    if not p_values:
        return
    leader = max(p_values, key=p_values.get)
    print(f"{first['name']}, {first['storms']} scored storms: P of {leader} minus each other policy [95% interval]")
    for (policy, second), row in pairs.items():
        if policy == leader and row["ci_low"] != "":
            print(f"  {second}: {row['value']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]")


if __name__ == "__main__":
    main()
