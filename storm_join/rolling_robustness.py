"""Leave-one-storm-out checks and storm-normalized P for the rolling-origin evaluation.

Run from the project root with `python -m storm_join.rolling_robustness`. It
reads the per-storm losses that `rolling_evaluation.py` saved and writes
`results/rolling_robustness.json` and `results/rolling_leave_one_out.csv`.

A few storms carry most of the gap between the covariate-free policy and
perfect foresight, so three checks ask how much the conclusions rest on them.

1. Leave one storm out of scoring. Each scored storm is dropped in turn and
   every policy's P is recomputed from the mean losses of the rest. The
   storms with the largest gaps are also dropped one at a time and together,
   with paired storm-resampled intervals on what remains.
2. Leave those storms out of fitting too (``--refit``). The rolling
   evaluation is rerun, primary setting only, on the table without each of
   them, so later seasons' models never see it either. The refits use the
   adopted forecast design, or the original 11-feature design with
   ``--original``, and must match the design the main run records. The runs
   are saved under `results/leave_out/<storm>/` and read back on later runs.
   The module reports on main and --original rolling runs only: a candidate
   run's summary is refused, and so is any --results-dir inside
   results/candidates, the pre-registered evaluation's runs. The refits must
   also match the main run's STORM_JOIN_EXCLUDE_CENSORED switch, as its
   summary records it under 'eligibility'.
3. Storm-normalized P. P pools absolute losses, so a storm counts by its
   size. Two normalizations make every storm count by its relative gap:
   P_w = sum_s w_s (L0_s - L_s) / sum_s w_s (L0_s - L*_s), with w_s the
   reciprocal of the storm's covariate-free loss L0_s, or of its scale, the
   larger of its fleet and its realized demand. Any policy's loss is at most
   shortage times demand plus idle times fleet, so the scale bounds every
   normalized loss; the covariate-free loss does not, and a storm where that
   policy happened to lose almost nothing can dominate. Each normalizer is the
   same for every policy within a storm, so paired comparisons stay valid.
   The median of each storm's own P, and how often a policy beats the
   covariate-free policy outright, split by whether the fleet binds, are
   reported alongside.

Intervals resample whole scored storms, paired across policies, with a fresh
generator seeded at rolling_evaluation.SEED for each analysis.
"""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import regression
from .regression import (
    CANDIDATE_FEATURES, ORIGINAL, RESULTS, candidate_features_path, check_candidate_features, forecast_entry,
    guard_outside_candidates, resolve_design, sha256,
)
from .rolling_evaluation import BOOTSTRAP_DRAWS, POLICIES, SEED


ANCHOR = "unconditional"
TOLERANCE = 1e-9
INFLUENTIAL = 3
LEAVE_OUT = RESULTS / "leave_out"
# Comparisons the notebook's conclusions rest on: the leaders against each other, against the storm-scenario
# plan and county size, and expected loss against the risk plans on the same joint scenarios.
PAIRS = (
    ("quantile", "ridge"), ("quantile", "rf"), ("ridge", "rf"),
    ("quantile", "storm_scenarios"), ("ridge", "storm_scenarios"),
    ("quantile", "size_only"), ("ridge", "size_only"),
    ("storm_scenarios", "cvar_80"), ("storm_scenarios", "cvar_90"), ("storm_scenarios", "cvar_95"),
    ("storm_scenarios", "robust"),
)


def load_storms(path):
    """Per setting, the scored storms' identities, policy losses (storms x POLICIES), oracle losses, fleets
    and realized demands."""
    by_setting = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not int(row["scored_counties"] or 0):
                continue
            entry = by_setting.setdefault(row["setting"], {"storms": [], "losses": [], "oracle": [], "fleet": [],
                                                           "demand": []})
            entry["storms"].append({"storm_id": row["storm_id"], "storm_name": row["storm_name"],
                                    "season": int(row["season"])})
            entry["losses"].append([float(row[f"{name}_loss"]) for name in POLICIES])
            for key, column in (("oracle", "oracle_loss"), ("fleet", "fleet"), ("demand", "realized_demand")):
                entry[key].append(float(row[column]))
    return {name: {"storms": entry["storms"], **{key: np.array(entry[key]) for key in entry if key != "storms"}}
            for name, entry in by_setting.items()}


def prescriptiveness(losses, oracle, weights=None):
    """P per policy from (weighted) mean storm losses; NaN everywhere when the gap vanishes."""
    weights = np.full(len(oracle), 1.0) if weights is None else np.asarray(weights, dtype=float)
    if not weights.any():
        return np.full(len(POLICIES), np.nan)
    weights = weights / weights.sum()
    means = weights @ losses
    anchor = means[POLICIES.index(ANCHOR)]
    gap = anchor - weights @ oracle
    return (anchor - means) / gap if gap > TOLERANCE else np.full(len(POLICIES), np.nan)


def reciprocal(values):
    """1 / value where the value is positive, else 0, so storms without a normalizer get no weight."""
    values = np.asarray(values, dtype=float)
    return np.divide(1.0, values, out=np.zeros_like(values), where=values > TOLERANCE)


NORMALIZERS = {
    "by_covariate_free_loss": lambda losses, fleet, demand: losses[:, POLICIES.index(ANCHOR)],
    "by_storm_scale": lambda losses, fleet, demand: np.maximum(fleet, demand),
}


def storm_prescriptiveness(losses, oracle):
    """Each storm's own P, with NaN for storms whose covariate-free loss equals perfect foresight's."""
    anchor = losses[:, [POLICIES.index(ANCHOR)]]
    gap = anchor - oracle[:, None]
    return np.divide(anchor - losses, gap, out=np.full(losses.shape, np.nan), where=gap > TOLERANCE)


def paired_intervals(columns, statistic, rng, pairs=PAIRS):
    """Point values and 95% intervals of a per-policy statistic and of paired differences, resampling storms.

    ``columns`` holds per-storm arrays that are resampled together; ``statistic`` takes them in that order.
    """
    point = statistic(*columns)
    count = len(columns[0])
    draws = rng.integers(0, count, size=(BOOTSTRAP_DRAWS, count))
    samples = np.array([statistic(*(column[draw] for column in columns)) for draw in draws])

    def interval(values):
        values = values[np.isfinite(values)]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else None

    index = {name: i for i, name in enumerate(POLICIES)}
    return {
        "policies": {name: {"value": float(point[i]), "interval": interval(samples[:, i])}
                     for i, name in enumerate(POLICIES)},
        "pairs": {f"{a}-{b}": {"value": float(point[index[a]] - point[index[b]]),
                               "interval": interval(samples[:, index[a]] - samples[:, index[b]])}
                  for a, b in pairs},
    }


def gap_ranking(storms, losses, oracle):
    """Scored storms by their share of the summed covariate-free-to-perfect-foresight gap, largest first."""
    gap = losses[:, POLICIES.index(ANCHOR)] - oracle
    order = np.argsort(-gap, kind="stable")
    return [{**storms[i], "gap": float(gap[i]), "share": float(gap[i] / gap.sum())} for i in order]


def leave_one_out(storms, losses, oracle):
    """P per policy with each scored storm dropped in turn, and how far that moves the conclusions."""
    full = prescriptiveness(losses, oracle)
    index = {name: i for i, name in enumerate(POLICIES)}
    rows, values = [], []
    for left in range(len(oracle)):
        keep = np.arange(len(oracle)) != left
        without = prescriptiveness(losses[keep], oracle[keep])
        values.append(without)
        rows.append({**storms[left], **{name: float(without[i]) for i, name in enumerate(POLICIES)}})
    values = np.array(values)
    contenders = [i for i, name in enumerate(POLICIES) if name != ANCHOR]

    def leader(vector):
        return POLICIES[max(contenders, key=lambda i: vector[i])]

    policies = {}
    for i, name in enumerate(POLICIES):
        if name == ANCHOR:
            continue
        low, high = int(np.nanargmin(values[:, i])), int(np.nanargmax(values[:, i]))
        policies[name] = {
            "full": float(full[i]),
            "min": float(values[low, i]), "min_without": storms[low]["storm_name"],
            "max": float(values[high, i]), "max_without": storms[high]["storm_name"],
            "drops_to_or_below_zero": [storms[k]["storm_name"] for k in range(len(oracle)) if values[k, i] <= 0],
        }
    pairs = {}
    for a, b in PAIRS:
        difference = values[:, index[a]] - values[:, index[b]]
        sign = np.sign(full[index[a]] - full[index[b]])
        pairs[f"{a}-{b}"] = {
            "full": float(full[index[a]] - full[index[b]]),
            "min": float(difference.min()), "max": float(difference.max()),
            "sign_flips": [storms[k]["storm_name"] for k in range(len(oracle)) if np.sign(difference[k]) != sign],
        }
    leaders = {}
    for vector in values:
        leaders[leader(vector)] = leaders.get(leader(vector), 0) + 1
    summary = {"policies": policies, "pairs": pairs, "leader": {"full": leader(full), "without_one": leaders}}
    return summary, rows


def outcomes_against_anchor(losses, keep):
    """Wins, ties and losses against the covariate-free policy over the storms in ``keep``."""
    anchor = losses[keep, POLICIES.index(ANCHOR)]
    return {name: {"wins": int((losses[keep, i] < anchor - TOLERANCE).sum()),
                   "ties": int((np.abs(losses[keep, i] - anchor) <= TOLERANCE).sum()),
                   "losses": int((losses[keep, i] > anchor + TOLERANCE).sum())}
            for i, name in enumerate(POLICIES) if name != ANCHOR}


def normalized_report(losses, oracle, fleet, demand):
    """Storm-normalized P under both normalizers, per-storm P medians, and head-to-head records."""
    report = {}
    for name, normalizer in NORMALIZERS.items():
        def statistic(losses, oracle, fleet, demand, normalizer=normalizer):
            return prescriptiveness(losses, oracle, reciprocal(normalizer(losses, fleet, demand)))
        report[name] = paired_intervals((losses, oracle, fleet, demand), statistic, np.random.default_rng(SEED))
        report[name]["storms_without_weight"] = int((reciprocal(normalizer(losses, fleet, demand)) == 0).sum())
    per_storm = storm_prescriptiveness(losses, oracle)
    binding = demand > fleet + TOLERANCE
    report.update({
        "storms_with_a_gap": int(np.isfinite(per_storm[:, 0]).sum()),
        "median_storm_prescriptiveness": {name: float(np.nanmedian(per_storm[:, i]))
                                          for i, name in enumerate(POLICIES) if name != ANCHOR},
        "binding_storms": int(binding.sum()),
        "against_covariate_free": {"all": outcomes_against_anchor(losses, np.ones(len(oracle), dtype=bool)),
                                   "binding": outcomes_against_anchor(losses, binding),
                                   "slack": outcomes_against_anchor(losses, ~binding)},
    })
    return report


def setting_report(entry):
    """Every check for one setting."""
    storms, losses, oracle = entry["storms"], entry["losses"], entry["oracle"]
    ranking = gap_ranking(storms, losses, oracle)
    loo, rows = leave_one_out(storms, losses, oracle)
    position = {storm["storm_id"]: i for i, storm in enumerate(storms)}
    top = [position[storm["storm_id"]] for storm in ranking[:INFLUENTIAL]]

    def without(drop):
        keep = np.setdiff1d(np.arange(len(oracle)), drop)
        return paired_intervals((losses[keep], oracle[keep]), prescriptiveness, np.random.default_rng(SEED))

    removed = {storms[i]["storm_name"]: without([i]) for i in top}
    removed["+".join(storms[i]["storm_name"] for i in top)] = without(top)
    report = {
        "test_storms": len(oracle),
        "prescriptiveness": {name: float(value) for name, value in zip(POLICIES, prescriptiveness(losses, oracle))},
        "gap_ranking": ranking,
        "storms_for_half_the_gap": int(np.searchsorted(np.cumsum([s["share"] for s in ranking]), 0.5) + 1),
        "leave_one_out": loo,
        "without_most_influential": removed,
        "normalized": normalized_report(losses, oracle, entry["fleet"], entry["demand"]),
    }
    return report, rows


def recorded_design(summary, source="The rolling summary"):
    """The forecast design a saved rolling summary records: its 'design' block's name, or 'original' for a summary
    without one (the original design keeps the pre-adoption format).

    A candidate run's summary, which carries a 'candidate' block instead, is refused: candidate runs belong to the
    pre-registered evaluation, whose runs are never refit or reported on here.
    """
    if "candidate" in summary:
        candidate = summary["candidate"]
        name = candidate.get("id") if isinstance(candidate, dict) else candidate
        raise SystemExit(f"{source} comes from a run of pre-registered candidate {name}; rolling_robustness reports on "
                         "main runs (the adopted design) and --original runs only, never on candidate runs")
    return (summary.get("design") or {}).get("name", ORIGINAL)


def write_rows(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def without_storm(path, storm_id):
    """The header and rows of a CSV keyed by storm_id, without one storm's rows."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, [row for row in reader if row["storm_id"] != storm_id]


def refit_without(input_path, storm_id, output_dir, design=None, features_path=None):
    """Rerun the rolling evaluation, primary setting only, on the table without one storm.

    ``design`` is the forecast design (the adopted design by default, or 'original'). A design that reads candidate
    features gets ``features_path`` (default results/candidate_features.csv) without the storm too, since the
    features must match the table one to one. The saved summary notes the storm and the full inputs it left. An
    ``output_dir`` inside results/candidates is refused, and the full features file is checked against its sidecar
    (check_candidate_features) before anything runs, since the filtered copies have none.
    """
    from .rolling_evaluation import run

    guard_outside_candidates(output_dir, "rolling_robustness")
    read_path = candidate_features_path(forecast_entry(None, design), features_path)
    if read_path is not None:
        check_candidate_features(input_path, read_path)
    with tempfile.TemporaryDirectory() as scratch:
        table = Path(scratch) / "county_storm.csv"
        write_rows(table, *without_storm(input_path, storm_id))
        features = None
        if read_path is not None:
            features = Path(scratch) / "candidate_features.csv"
            write_rows(features, *without_storm(read_path, storm_id))
        run(table, Path(scratch), setting_names=["primary"], design=design, features_path=features)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = json.loads((Path(scratch) / "rolling_summary.json").read_text())
        summary["refit_without"] = {
            "storm_id": storm_id, "input": str(input_path), "input_sha256": sha256(input_path),
            "features": None if read_path is None else str(read_path),
            "features_sha256": None if read_path is None else sha256(read_path),
            "note": "the run's own input and features are these files without the storm's rows"}
        (output_dir / "rolling_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        shutil.copy(Path(scratch) / "rolling_storms.csv", output_dir / "rolling_storms.csv")


def excludes_censored(summary):
    """Whether a saved rolling run dropped the lower-bound labels from fitting (STORM_JOIN_EXCLUDE_CENSORED=1)."""
    return bool((summary.get("eligibility") or {}).get("exclude_censored_from_fitting", False))


def refit_report(primary, leave_out_dir, design=None, exclude_censored=None):
    """Compare each saved refit without a storm with dropping that storm from scoring alone.

    With ``design``, the main run's forecast design, a saved refit made with another design is refused, and with
    ``exclude_censored``, the main run's censored-label switch, so is a refit made with the other setting.
    """
    report = {}
    storms, losses, oracle = primary["storms"], primary["losses"], primary["oracle"]
    for directory in sorted(Path(leave_out_dir).glob("AL*")):
        refit = load_storms(directory / "rolling_storms.csv").get("primary")
        if refit is None:
            continue
        summary_path = directory / "rolling_summary.json"
        saved = json.loads(summary_path.read_text()) if summary_path.exists() else None
        found = None if saved is None else recorded_design(saved, str(summary_path))
        if design is not None and (found or ORIGINAL) != design:
            raise ValueError(f"The saved refit without {directory.name} used the {found or ORIGINAL} design and the "
                             f"main run the {design} design; rerun with --refit")
        if exclude_censored is not None and saved is not None and excludes_censored(saved) != exclude_censored:
            raise ValueError(f"The saved refit without {directory.name} and the main run differ in "
                             "STORM_JOIN_EXCLUDE_CENSORED; rerun with --refit")
        keep = np.array([storm["storm_id"] != directory.name for storm in storms])
        if sorted(s["storm_id"] for s in refit["storms"]) != sorted(s["storm_id"] for s, k in zip(storms, keep) if k):
            raise ValueError(f"The refit without {directory.name} scored different storms than the main run")
        name = next(storm["storm_name"] for storm in storms if storm["storm_id"] == directory.name)
        scoring_only = paired_intervals((losses[keep], oracle[keep]), prescriptiveness, np.random.default_rng(SEED))
        refit_values = paired_intervals((refit["losses"], refit["oracle"]), prescriptiveness,
                                        np.random.default_rng(SEED))
        report[directory.name] = {"storm_name": name, "design": found, "refit": refit_values,
                                  "scoring_only": scoring_only}
    return report


def finite(value):
    """Replace NaN with None throughout a report so it is valid JSON."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="folder of a main or --original rolling run, read and written here; never a folder "
                             "inside results/candidates (default: storm_join/results)")
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--refit", action="store_true",
                        help=f"rerun the rolling evaluation without each of the {INFLUENTIAL} storms with the "
                             "largest primary gaps (a few minutes each) before reporting")
    parser.add_argument("--original", action="store_true",
                        help="refit with the pre-adoption 11-feature design, for a rolling run made with --original "
                             "(default: the adopted design)")
    parser.add_argument("--features", type=Path, default=CANDIDATE_FEATURES,
                        help="candidate features file the adopted design's refits read")
    args = parser.parse_args()
    guard_outside_candidates(args.results_dir, "rolling_robustness")
    data = load_storms(args.results_dir / "rolling_storms.csv")
    saved = json.loads((args.results_dir / "rolling_summary.json").read_text())
    design = recorded_design(saved, str(args.results_dir / "rolling_summary.json"))
    requested = resolve_design(ORIGINAL if args.original else None)
    if args.refit and requested != design:
        raise SystemExit(f"{args.results_dir / 'rolling_summary.json'} records the {design} design, so its refits "
                         f"must use it too, not the {requested} design"
                         + (": pass --original" if design == ORIGINAL else ": drop --original"))
    if args.refit and regression.EXCLUDE_CENSORED != excludes_censored(saved):
        raise SystemExit(f"{args.results_dir / 'rolling_summary.json'} was fitted with STORM_JOIN_EXCLUDE_CENSORED "
                         f"{'=1' if excludes_censored(saved) else 'unset'}, so its refits must be too; "
                         + ("export STORM_JOIN_EXCLUDE_CENSORED=1" if excludes_censored(saved)
                            else "unset STORM_JOIN_EXCLUDE_CENSORED") + " for this command")
    report, leave_one_out_rows = {"protocol": __doc__.split("\n\n", 1)[1].strip(), "settings": {}}, []
    report["design"] = saved.get("design") or {"name": ORIGINAL}
    for name, entry in data.items():
        setting, rows = setting_report(entry)
        for policy, value in setting["prescriptiveness"].items():
            expected = saved["settings_results"][name]["policies"][policy]["prescriptiveness"]
            if expected is not None and abs(value - expected) > 1e-9:
                raise ValueError(f"Recomputed P for {policy} in {name} does not match rolling_summary.json")
        report["settings"][name] = setting
        leave_one_out_rows += [{"setting": name, **row} for row in rows]
    leave_out_dir = args.results_dir / LEAVE_OUT.name
    if args.refit:
        for storm in report["settings"]["primary"]["gap_ranking"][:INFLUENTIAL]:
            print(f"Refitting without {storm['storm_name']} ({storm['storm_id']}), {design} design", flush=True)
            refit_without(args.input, storm["storm_id"], leave_out_dir / storm["storm_id"], design=requested,
                          features_path=args.features)
    report["refit_without"] = refit_report(data["primary"], leave_out_dir, design, excludes_censored(saved))
    report = finite(report)
    (args.results_dir / "rolling_robustness.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.results_dir / "rolling_leave_one_out.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(leave_one_out_rows[0]))
        writer.writeheader()
        writer.writerows(leave_one_out_rows)
    primary = report["settings"]["primary"]
    normalized = primary["normalized"]
    print(f"Primary: {primary['storms_for_half_the_gap']} storms hold half the gap; "
          f"leader {primary['leave_one_out']['leader']}", flush=True)
    for policy, values in primary["leave_one_out"]["policies"].items():
        record = normalized["against_covariate_free"]["all"][policy]
        print(f"  {policy}: P {values['full']:.3f}, leave one out {values['min']:.3f} (without "
              f"{values['min_without']}) to {values['max']:.3f}; normalized by covariate-free loss "
              f"{normalized['by_covariate_free_loss']['policies'][policy]['value']:.3f}, by storm scale "
              f"{normalized['by_storm_scale']['policies'][policy]['value']:.3f}; record "
              f"{record['wins']}-{record['ties']}-{record['losses']}", flush=True)
    for storm_id, entry in report["refit_without"].items():
        print(f"  without {entry['storm_name']}: quantile P refit "
              f"{entry['refit']['policies']['quantile']['value']:.3f}, scoring only "
              f"{entry['scoring_only']['policies']['quantile']['value']:.3f}", flush=True)


if __name__ == "__main__":
    main()
