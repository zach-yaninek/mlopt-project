"""Fleet sizing from the adopted forecast: the pre-registered evaluation of storm_join/fleet_sizing_plan.md.

Run from the project root with `python -m storm_join.fleet_sizing` after the main rolling evaluation. The main run
sizes every forecast-scaled fleet from the 11-feature Ridge's forecast of the storm's total demand. This evaluation
sizes those fleets from the adopted design's Ridge instead, the C3 linear design behind the rolling ridge plan, and
compares realized losses with the main run storm by storm on the same scored counties. P is not compared: its
anchors depend on the fleets, so two sizing rules define two decision problems.

1. The main run (--results-dir, default storm_join/results) must be a default rolling run: its summary records the
   adopted design and is neither a candidate run nor a fleet-sizing variant. In each of the six forecast-scaled
   settings, every fleet in rolling_storms.csv must equal the setting's fleet fraction times the summed
   current_fraction x customers served / customers per crew of the storm's roster in rolling_forecasts.csv, so
   current_fraction is the forecast that sizes the fleets. Every storm row must also agree with
   rolling_forecasts.csv, the source of the forecast accuracy: its scored counties are the storm's scored rows
   there, its realized demand is their summed labels / customers per crew, and perfect foresight's loss is the
   shortage cost of that demand above the fleet, shortage x (demand - fleet)+.
2. k is the sum of current_fraction x customers served over the full rosters of every test storm of 2018-2025 in
   rolling_forecasts.csv, divided by the same sum of candidate_fraction, the adopted design's Ridge: forecasts only,
   no outcomes.
3. The input table and features given (--input, --features) must be the main run's: their SHA-256 must match the
   ones it recorded, with or without --compare-only, so the report names the inputs of every run it compares.
   Unless --compare-only, two variants of the rolling evaluation run on the six forecast-scaled settings, with the
   main run's test seasons, those inputs and its STORM_JOIN_EXCLUDE_CENSORED switch, and fleets from the adopted
   design's Ridge: equal_crews at scale k, into <output-dir>/equal_crews, and as_is at scale 1, into
   <output-dir>/as_is.
4. Checks before any metric: each variant records the expected 'fleet_sizing' block (forecast 'adopted', its
   scale, the plan and the plan's current SHA-256) and the main run's settings, seasons, inputs, design and switch;
   its forecasts, Ridge and quantile penalties, scored counties and realized demands equal the main run's; each of
   its fleets equals the setting's fleet fraction times the scale times the summed candidate_fraction x customers
   served / customers per crew; its perfect-foresight losses are shortage x (demand - fleet)+; and equal_crews'
   total crews over 2018-2025 equal the main run's in every setting, within a relative 1e-9.
5. Metrics, for each variant, setting and period (2018-2025, 2018-2022 and 2023-2025), over the period's scored
   storms paired with the main run storm by storm: total crews, perfect foresight's mean storm loss, each policy's
   mean storm loss and the number of storms whose fleet binds, each for the main run, the variant and the variant
   minus the main run. Storm-total forecast accuracy on the scored counties, per period, for both forecasts and for
   C3 minus the 11-feature Ridge: the mean absolute log error and the mean log ratio of ln(T_hat + 1) against
   ln(T + 1), totals in crews of 1,000 customers as in candidate_report.py, and the Spearman correlation across
   storms of forecast and realized totals. For each period one matrix numpy.random.default_rng(0).integers(0, n,
   size=(2000, n)) resamples its n scored storms, in rolling_storms.csv order, for every statistic; intervals are
   the 2.5th and 97.5th percentiles of the finite draws.
6. The decision rule: at the primary setting of equal_crews over 2018-2025, C3 sizing is better if perfect
   foresight's mean loss is lower with a 95% interval entirely below zero and quantile, ridge, rf and
   storm_scenarios each have a lower mean loss; it is worse if that interval lies entirely above zero; otherwise
   there is no difference that can be told apart from zero.

The report, <output-dir>/fleet_sizing.json, holds k, the checks, every metric, the decision with the numbers it rests
on, and provenance: the commit and the paths and SHA-256 of the plan, the input table, the features and every
rolling file read. The output folder is storm_join/results/fleet_sizing by default, or any folder outside
storm_join/results; the main pipeline never reads it.
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import regression, rolling_evaluation
from .regression import CANDIDATE_FEATURES, FLEET_SIZING_RESULTS, RESULTS, sha256
from .rolling_evaluation import (
    ADOPTED_FLEETS, BASELINE_TOLERANCE, FLEET_SIZING_PLAN, FLEET_SIZING_PLAN_FILE, POLICIES, PRIMARY, same_value,
)
from .rolling_robustness import excludes_censored, finite


VARIANTS = ("equal_crews", "as_is")
SETTINGS = ("primary", "fleet_10pct", "fleet_50pct", "fleet_100pct", "ratio_2", "ratio_9")
FULL, SEEN, UNSEEN = "2018-2025", "2018-2022", "2023-2025"
PERIODS = {FULL: (2018, 2025), SEEN: (2018, 2022), UNSEEN: (2023, 2025)}
DRAWS, SEED = 2000, 0
TOTAL_UNIT = 1000.0  # storm totals in crews of 1,000 customers, as in candidate_report.py
TOLERANCE = 1e-9
RUN_FILES = ("rolling_summary.json", "rolling_storms.csv", "rolling_forecasts.csv")
# Choices that do not depend on the fleets, so a variant must make the main run's.
SHARED_SELECTIONS = ("ridge", "ridge_candidate", "quantile_alpha")
FORECASTS = {
    "base": ("current_fraction", "the 11-feature base Ridge, which sizes the main run's fleets"),
    "adopted": ("candidate_fraction", "the adopted C3 design's Ridge behind the ridge plan, which sizes the variants' "
                                      "fleets"),
}
ACCURACY = ("mean_absolute_log_error", "mean_log_ratio", "spearman")
DECISION_POLICIES = ("quantile", "ridge", "rf", "storm_scenarios")
BETTER, WORSE, NO_DIFFERENCE = "better", "worse", "no difference"
CALLS = {BETTER: "C3 sizing is better", WORSE: "C3 sizing is worse",
         NO_DIFFERENCE: "no difference that can be told apart from zero"}
DECISION_RULE = (
    "At the primary setting of equal_crews over 2018-2025, C3 sizing is called better if perfect foresight's mean "
    "loss is lower with C3 fleets, with a paired 95% interval entirely below zero, and the mean losses of quantile "
    "regression, Ridge, random forest and storm scenarios are each lower in point estimate. It is called worse if "
    "perfect foresight's interval lies entirely above zero. Otherwise the evaluation finds no difference that can be "
    "told apart from zero.")
# How the code reads the plan where it is silent. Each line is saved in fleet_sizing.json.
INTERPRETATIONS = (
    "k sums current_fraction x customers served and candidate_fraction x customers served over every roster county "
    "of the main run's test storms of 2018-2025 in rolling_forecasts.csv; customers per crew cancels.",
    "The variants run on the main run's test seasons, input table, features and censored-label switch. A variant's "
    "fleet rule, its scale included, also sizes the validation season's fleets, so hyperparameters are chosen under "
    "the variant's own primary fleets.",
    "Total crews (metric 1) sum the fleets of the period's scored storms, as the other metrics do. 'crew_totals' "
    "sums every storm of the period, scored or not; k makes those totals over 2018-2025 equal the main run's.",
    "Differences are the variant minus the main run, and their intervals come from the same draws for both runs.",
    "Storm-total accuracy follows candidate_report.py: totals over the scored counties in crews of 1,000 customers "
    "and the log error ln(T_hat + 1) - ln(T + 1). The Spearman correlation across storms ranks ties at their "
    "average rank, and a draw in which either side is constant gives no value. The variants' forecasts are checked "
    "equal to the main run's, so accuracy is reported once per period, from the main run's rolling_forecasts.csv.",
    "A fleet binds when the realized demand of the storm's scored counties is strictly above it, as "
    "rolling_summary.json's storms_where_fleet_binds counts.",
    "'Entirely below (above) zero' is strict: an upper bound below zero, a lower bound above zero. 'Lower in point "
    "estimate' is a variant-minus-main difference of mean losses strictly below zero.",
)


@dataclass
class Run:
    """One rolling run's summary, per-storm rows and per-county forecasts."""

    folder: Path
    summary: dict
    storms: list
    forecasts: list

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        missing = [name for name in RUN_FILES if not (folder / name).is_file()]
        if missing:
            raise SystemExit(f"{folder} lacks {', '.join(missing)}; run the rolling evaluation there first")
        return cls(folder, json.loads((folder / "rolling_summary.json").read_text()),
                   read_rows(folder / "rolling_storms.csv"), read_rows(folder / "rolling_forecasts.csv"))

    def settings(self):
        return {setting["name"]: setting for setting in self.summary["settings"]}

    def files(self):
        return [self.folder / name for name in RUN_FILES]


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def storm_key(row):
    return int(row["season"]), row["storm_id"]


def is_scored(value):
    return str(value) in ("1", "True")


def check_main_run(main):
    """Refuse a main run that is not a default rolling run of the adopted design with the six settings."""
    source = main.folder / "rolling_summary.json"
    if "candidate" in main.summary:
        raise SystemExit(f"{source} is a run of a pre-registered candidate; compare with a main run instead")
    if "fleet_sizing" in main.summary:
        raise SystemExit(f"{source} is a fleet-sizing variant; compare with a main run instead")
    if (main.summary.get("design") or {}).get("name") != regression.ADOPTED:
        raise SystemExit(f"{source} does not record the adopted design; the fleet-sizing evaluation compares with a "
                         "main run of the adopted design")
    settings = main.settings()
    missing = [name for name in SETTINGS if name not in settings]
    if missing:
        raise SystemExit(f"{source} lacks the forecast-scaled settings {missing}")
    for name in SETTINGS:
        if settings[name]["fixed_fleet"] is not None or not settings[name]["fleet_fraction"]:
            raise SystemExit(f"{source} does not scale the {name} fleets to the forecast")


def check_fleets(run, column, scale=1.0):
    """Each forecast-scaled fleet must equal the setting's fleet fraction x scale x the storm's summed ``column`` x
    customers served / customers per crew over its full roster in rolling_forecasts.csv. Returns the largest relative
    difference."""
    totals, counties = {}, Counter()
    for row in run.forecasts:
        key = storm_key(row)
        totals[key] = totals.get(key, 0.0) + float(row[column]) * float(row["customers_served"])
        counties[key] += 1
    settings, worst = run.settings(), 0.0
    for name in SETTINGS:
        setting = settings[name]
        rows = [row for row in run.storms if row["setting"] == name]
        if sorted(storm_key(row) for row in rows) != sorted(totals):
            raise ValueError(f"The {name} storms of {run.folder}/rolling_storms.csv are not the storms of "
                             "rolling_forecasts.csv")
        for row in rows:
            key = storm_key(row)
            if counties[key] != int(row["roster_counties"]):
                raise ValueError(f"{run.folder}/rolling_forecasts.csv holds {counties[key]} counties of {key[1]}, "
                                 f"not its {row['roster_counties']} roster counties")
            expected = setting["fleet_fraction"] * scale * totals[key] / setting["customers_per_crew"]
            difference = abs(float(row["fleet"]) - expected) / max(1.0, abs(expected))
            if difference > TOLERANCE:
                raise ValueError(f"The {name} fleet of {key[1]} in {run.folder} is {row['fleet']}, not the "
                                 f"{expected} that {setting['fleet_fraction']} x {scale} x its summed {column} gives")
            worst = max(worst, difference)
    return worst


def close(value, expected):
    return abs(value - expected) <= TOLERANCE * max(1.0, abs(expected))


def check_storm_rows(run):
    """Each storm row of the six settings must agree with rolling_forecasts.csv, the source of the forecast accuracy:
    its scored counties are the storm's scored rows there and its realized demand their summed labels / customers per
    crew. Perfect foresight's loss must be shortage x (demand - fleet)+, and empty for a storm without a scored
    county. Returns the number of rows checked."""
    scored, observed = Counter(), Counter()
    for row in run.forecasts:
        if is_scored(row["scored"]):
            scored[storm_key(row)] += 1
            observed[storm_key(row)] += float(row["observed_excess_customers_out"])
    settings, checked = run.settings(), 0
    for row in run.storms:
        if row["setting"] not in SETTINGS:
            continue
        setting, key = settings[row["setting"]], storm_key(row)
        demand, fleet = float(row["realized_demand"]), float(row["fleet"])
        if (int(row["scored_counties"] or 0) != scored[key]
                or not close(demand, observed[key] / setting["customers_per_crew"])):
            raise ValueError(f"The {row['setting']} row of {key[1]} in {run.folder}/rolling_storms.csv does not match "
                             f"its {scored[key]} scored rows in rolling_forecasts.csv (scored counties "
                             f"{row['scored_counties']}, realized demand {demand})")
        expected = setting["shortage"] * max(demand - fleet, 0.0) if scored[key] else None
        if (row["oracle_loss"] == "") != (expected is None) or (
                expected is not None and not close(float(row["oracle_loss"]), expected)):
            raise ValueError(f"Perfect foresight's {row['setting']} loss of {key[1]} in {run.folder} is "
                             f"{row['oracle_loss']!r}, not shortage x (demand - fleet)+ = {expected}")
        checked += 1
    return checked


def equalizing_scale(forecasts):
    """k: the summed current_fraction x customers served over the full rosters of the test storms of 2018-2025, over
    the same sum of candidate_fraction. It uses forecasts only, no outcomes."""
    first, last = PERIODS[FULL]
    rows = [row for row in forecasts if first <= int(row["season"]) <= last]
    base = sum(float(row["current_fraction"]) * float(row["customers_served"]) for row in rows)
    adopted = sum(float(row["candidate_fraction"]) * float(row["customers_served"]) for row in rows)
    if not rows or adopted <= 0:
        raise ValueError("The adopted forecast's total over the 2018-2025 rosters must be positive")
    return {
        "k": base / adopted, "base_forecast_total_crews": base / TOTAL_UNIT,
        "adopted_forecast_total_crews": adopted / TOTAL_UNIT,
        "storms": len({storm_key(row) for row in rows}), "roster_counties": len(rows),
        "seasons": sorted({int(row["season"]) for row in rows}),
        "note": "forecasts only, no outcomes; k uses every season's forecasts at once, so it is an evaluation device, "
                "not a rule a planner could apply in season",
    }


def check_inputs(main, input_path, features_path, switch=True):
    """The input table and features given must be the ones the main run read, so the variants read them and the
    report's provenance names the inputs of every run it compares. With ``switch`` (variants run here), the
    censored-label switch must be the main run's too."""
    recorded = main.summary.get("provenance") or {}
    for name, path, key in (("input table", input_path, "input_sha256"),
                            ("features file", features_path, "features_sha256")):
        if not Path(path).is_file() or sha256(path) != recorded.get(key):
            raise SystemExit(f"The {name} {path} is not the one the main run in {main.folder} read (SHA-256 "
                             f"{recorded.get(key)}); the variants and the report must use the main run's inputs")
    if switch and regression.EXCLUDE_CENSORED != excludes_censored(main.summary):
        raise SystemExit(f"The main run in {main.folder} was fitted with STORM_JOIN_EXCLUDE_CENSORED "
                         f"{'=1' if excludes_censored(main.summary) else 'unset'}, so the variants must be too")


def run_variants(main, output_dir, input_path, features_path, scales):
    """Each variant of the plan: the six forecast-scaled settings with fleets from the adopted design's Ridge."""
    for name in VARIANTS:
        print(f"Running {name}: fleets from the adopted design's Ridge x {scales[name]}", flush=True)
        rolling_evaluation.run(input_path, Path(output_dir) / name, seasons=main.summary["test_seasons"],
                               setting_names=list(SETTINGS), features_path=features_path,
                               fleet_forecast=ADOPTED_FLEETS, fleet_scale=scales[name])


def check_same_rows(rows, reference, keys, columns, source):
    """The rows must match the reference rows one to one on ``keys`` and in every column, within 1e-9."""
    table = {tuple(row[key] for key in keys): row for row in reference}
    found = {tuple(row[key] for key in keys): row for row in rows}
    if found.keys() != table.keys():
        raise ValueError(f"{source} holds other rows than the main run's: {sorted(found.keys() ^ table.keys())[:3]}")
    problems = [f"{key} {column}" for key, row in found.items() for column in columns
                if not same_value(row[column], table[key][column], BASELINE_TOLERANCE)]
    if problems:
        raise ValueError(f"{source} differs from the main run in {len(problems)} cells, e.g. {problems[:3]}")


def check_variant(name, variant, main, scale):
    """Refuse a variant that is not the plan's, or that differs from the main run in anything but its fleets.

    Returns what was checked: the variant's fleet_sizing block and provenance, its run time, the largest relative
    difference between its fleets and its sizing rule, the storm rows checked against its forecasts and perfect
    foresight's loss, and the choices that differ from the main run's by season. A variant run under another text of
    the plan (another SHA-256) is refused: the plan's changes are deviations, and the variants must be rerun.
    """
    summary, source = variant.summary, variant.folder / "rolling_summary.json"
    record = summary.get("fleet_sizing") or {}
    recorded_scale, plan_sha256 = record.get("scale"), sha256(FLEET_SIZING_PLAN_FILE)
    if (record.get("forecast") != ADOPTED_FLEETS or record.get("plan") != FLEET_SIZING_PLAN
            or record.get("plan_sha256") != plan_sha256
            or not isinstance(recorded_scale, (int, float)) or abs(recorded_scale - scale) > 1e-12 * scale):
        raise ValueError(f"{source} does not record the {name} variant's fleet sizing (forecast {ADOPTED_FLEETS!r}, "
                         f"scale {scale}, plan {FLEET_SIZING_PLAN} with SHA-256 {plan_sha256}): {record}")
    if "candidate" in summary or (summary.get("design") or {}).get("name") != regression.ADOPTED:
        raise ValueError(f"{source} is not a run of the adopted design")
    settings = main.settings()
    if summary["settings"] != [settings[setting] for setting in SETTINGS]:
        raise ValueError(f"{source} does not run the main run's six forecast-scaled settings")
    if summary["test_seasons"] != main.summary["test_seasons"]:
        raise ValueError(f"{source} scores seasons {summary['test_seasons']}, the main run "
                         f"{main.summary['test_seasons']}")
    provenance, reference = summary.get("provenance") or {}, main.summary.get("provenance") or {}
    for key in ("input_sha256", "features_sha256"):
        if provenance.get(key) != reference.get(key):
            raise ValueError(f"{source} read other inputs than the main run ({key})")
    if excludes_censored(summary) != excludes_censored(main.summary):
        raise ValueError(f"{source} and the main run differ in STORM_JOIN_EXCLUDE_CENSORED")
    check_same_rows(variant.forecasts, main.forecasts, ("season", "storm_id", "fips_code"),
                    ("scored", "customers_served", "observed_excess_customers_out", "current_fraction",
                     "candidate_fraction"), variant.folder / "rolling_forecasts.csv")
    check_same_rows(variant.storms, [row for row in main.storms if row["setting"] in SETTINGS],
                    ("setting", "season", "storm_id"), ("roster_counties", "scored_counties", "realized_demand"),
                    variant.folder / "rolling_storms.csv")
    changed = {}
    for year, choices in summary["selections"].items():
        expected = main.summary["selections"][year]
        if any(choices.get(key) != expected.get(key) for key in SHARED_SELECTIONS):
            raise ValueError(f"{source} chose other {SHARED_SELECTIONS} in {year} than the main run")
        changed[year] = sorted(key for key in choices if choices[key] != expected.get(key))
    return {"fleet_sizing": record, "provenance": provenance, "seconds": summary.get("seconds"),
            "max_fleet_relative_difference": check_fleets(variant, "candidate_fraction", scale),
            "storm_rows_checked": check_storm_rows(variant), "selections_unlike_main_run": changed}


def crew_totals(main, variants):
    """Total crews over every storm of each period, scored or not, for the main run and each variant. k makes
    equal_crews' totals over 2018-2025 equal the main run's in every setting; that is checked here."""
    def total(run, setting, period):
        first, last = PERIODS[period]
        fleets = [float(row["fleet"]) for row in run.storms
                  if row["setting"] == setting and first <= int(row["season"]) <= last]
        return len(fleets), sum(fleets)

    report = {}
    for name, variant in variants.items():
        report[name] = {}
        for setting in SETTINGS:
            report[name][setting] = {}
            for period in PERIODS:
                (storms, base), (_, value) = total(main, setting, period), total(variant, setting, period)
                report[name][setting][period] = {
                    "storms": storms, "main": base, "variant": value, "difference": value - base,
                    "relative_difference": (value - base) / base if base else None}
            full = report[name][setting][FULL]
            if name == "equal_crews" and abs(full["difference"]) > TOLERANCE * max(1.0, abs(full["main"])):
                raise ValueError(f"equal_crews holds {full['variant']} crews over 2018-2025 in {setting}, the main run "
                                 f"{full['main']}; k must make them equal")
    return report


def period_samples(main):
    """Each period's scored storms, in rolling_storms.csv order, and the draws that resample them: one
    default_rng(0) matrix per period, shared by every variant, setting and statistic."""
    order = [storm_key(row) for row in main.storms
             if row["setting"] == PRIMARY.name and int(row["scored_counties"] or 0)]
    samples = {}
    for period, (first, last) in PERIODS.items():
        keys = [key for key in order if first <= key[0] <= last]
        samples[period] = (keys, np.random.default_rng(SEED).integers(0, len(keys), size=(DRAWS, len(keys)))
                           if keys else None)
    return samples


def storm_table(run, setting, keys):
    """One setting's per-storm fleets, realized demands, perfect foresight's losses and policy losses over ``keys``."""
    rows = {storm_key(row): row for row in run.storms if row["setting"] == setting}
    missing = [key for key in keys if key not in rows]
    if missing:
        raise ValueError(f"{run.folder}/rolling_storms.csv lacks the {setting} rows of {missing[:3]}")

    def column(name):
        return np.array([float(rows[key][name]) for key in keys])

    return {"fleet": column("fleet"), "demand": column("realized_demand"), "oracle": column("oracle_loss"),
            **{name: column(f"{name}_loss") for name in POLICIES}}


def interval(values):
    """The 2.5th and 97.5th percentiles of the finite values, or None without any."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else None


def paired(main, variant, draws, reduce=np.mean):
    """A per-storm quantity's mean (or, with np.sum, total) for the main run and the variant, and the variant minus
    the main run with its interval over the draws."""
    difference = variant - main
    return {"main": float(reduce(main)), "variant": float(reduce(variant)), "difference": float(reduce(difference)),
            "difference_95ci": interval(reduce(difference[draws], axis=1))}


def binding(table):
    return (table["demand"] > table["fleet"]).astype(float)


def setting_metrics(main, variant, draws):
    """Metrics 1, 2, 3 and 5 of the plan for one variant, setting and period, from two storm tables."""
    crews = paired(main["fleet"], variant["fleet"], draws, np.sum)
    crews["ratio"] = crews["variant"] / crews["main"] if crews["main"] else None
    return {
        "storms": len(main["fleet"]),
        "total_crews": crews,
        "perfect_foresight_mean_loss": paired(main["oracle"], variant["oracle"], draws),
        "policies": {name: paired(main[name], variant[name], draws) for name in POLICIES},
        "binding_storms": paired(binding(main), binding(variant), draws, np.sum),
    }


def spearman(x, y):
    """Spearman's correlation of each row of ``x`` with the same row of ``y``, ties at their average rank; NaN where
    either row is constant."""
    x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
    x, y = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    scale = np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))
    return np.divide((x * y).sum(axis=-1), scale, out=np.full(np.shape(scale), np.nan), where=scale > 1e-12)


def storm_totals(forecasts, keys):
    """Per storm of ``keys``, the realized total and both forecasts' totals over the scored counties, in crews of
    1,000 customers."""
    position = {key: index for index, key in enumerate(keys)}
    columns = [column for column, _ in FORECASTS.values()]
    totals = np.zeros((1 + len(columns), len(keys)))
    for row in forecasts:
        if storm_key(row) in position and is_scored(row["scored"]):
            customers = float(row["customers_served"])
            totals[:, position[storm_key(row)]] += [float(row["observed_excess_customers_out"]),
                                                    *(float(row[column]) * customers for column in columns)]
    return totals / TOTAL_UNIT


def forecast_accuracy(forecasts, keys, draws):
    """Metric 4: storm-total accuracy of both forecasts on the scored counties, and C3 minus the 11-feature Ridge."""
    realized, *totals = storm_totals(forecasts, keys)
    actual = np.log(realized + 1)
    values = {}
    for name, total in zip(FORECASTS, totals):
        with np.errstate(divide="ignore", invalid="ignore"):
            error = np.log(total + 1) - actual
        values[name] = {
            "mean_absolute_log_error": (np.abs(error).mean(), np.abs(error)[draws].mean(axis=1)),
            "mean_log_ratio": (error.mean(), error[draws].mean(axis=1)),
            "spearman": (spearman(total, realized), spearman(total[draws], realized[draws])),
        }
    report = {"storms": len(keys)}
    for metric in ACCURACY:
        (base, base_draws), (adopted, adopted_draws) = values["base"][metric], values["adopted"][metric]
        report[metric] = {
            "base": {"value": float(base), "95ci": interval(base_draws)},
            "adopted": {"value": float(adopted), "95ci": interval(adopted_draws)},
            "adopted_minus_base": {"value": float(adopted - base), "95ci": interval(adopted_draws - base_draws)},
        }
    return report


def comparison(main, variants, settings=SETTINGS):
    """Every metric of the plan: forecast accuracy per period, and for each variant, setting and period the storm
    metrics paired with the main run."""
    samples = period_samples(main)
    accuracy = {period: forecast_accuracy(main.forecasts, keys, draws) if keys else {"storms": 0}
                for period, (keys, draws) in samples.items()}
    metrics = {}
    for name, variant in variants.items():
        metrics[name] = {}
        for setting in settings:
            metrics[name][setting] = {
                period: setting_metrics(storm_table(main, setting, keys), storm_table(variant, setting, keys), draws)
                if keys else {"storms": 0}
                for period, (keys, draws) in samples.items()}
    return accuracy, metrics


def decide(metrics):
    """The plan's call, from the primary setting of equal_crews over 2018-2025, with the numbers it rests on."""
    block = metrics["equal_crews"][PRIMARY.name][FULL]
    if not block["storms"]:
        raise ValueError("No scored storm in 2018-2025 to decide on")
    oracle = block["perfect_foresight_mean_loss"]
    low, high = oracle["difference_95ci"] or (np.nan, np.nan)
    lower, below, above = bool(oracle["difference"] < 0), bool(high < 0), bool(low > 0)
    policies = {name: {**block["policies"][name], "lower": bool(block["policies"][name]["difference"] < 0)}
                for name in DECISION_POLICIES}
    all_lower = all(policy["lower"] for policy in policies.values())
    outcome = BETTER if lower and below and all_lower else WORSE if above else NO_DIFFERENCE
    return {
        "rule": DECISION_RULE, "variant": "equal_crews", "setting": PRIMARY.name, "period": FULL,
        "storms": block["storms"], "perfect_foresight_mean_loss": oracle, "perfect_foresight_lower": lower,
        "interval_entirely_below_zero": below, "interval_entirely_above_zero": above,
        "policies": policies, "all_four_policies_lower": all_lower, "outcome": outcome, "call": CALLS[outcome],
        "context": "the other settings, the 2018-2022 and 2023-2025 periods and the as_is variant are reported as "
                   "context and do not enter the call",
        "caveat": "C3 was adopted with these storms in view, so any advantage it shows here is optimistic; the "
                  "2023-2025 storms are reported separately for that reason",
    }


def run(results_dir=RESULTS, output_dir=FLEET_SIZING_RESULTS, compare_only=False, input_path=None,
        features_path=None):
    """Check the main run, compute k, run the variants unless ``compare_only``, check them, compare them with the
    main run, apply the decision rule and write fleet_sizing.json. Returns the report."""
    input_path = RESULTS / "county_storm.csv" if input_path is None else Path(input_path)
    features_path = CANDIDATE_FEATURES if features_path is None else Path(features_path)
    output_dir = Path(output_dir)
    regression.guard_output_dir(output_dir, fleet_variant=True)
    if any((output_dir / name).resolve() == Path(results_dir).resolve() for name in VARIANTS):
        raise SystemExit(f"A variant written under {output_dir} would replace the main run in {results_dir}; pass "
                         "another --output-dir")
    main = Run.load(results_dir)
    check_main_run(main)
    main_fleets, main_rows = check_fleets(main, "current_fraction"), check_storm_rows(main)
    scale = equalizing_scale(main.forecasts)
    scales = {"equal_crews": scale["k"], "as_is": 1.0}
    print(f"k = {scale['k']:.6f} over {scale['storms']} storms of 2018-2025", flush=True)
    check_inputs(main, input_path, features_path, switch=not compare_only)
    if not compare_only:
        run_variants(main, output_dir, input_path, features_path, scales)
    elif not all((output_dir / name / "rolling_summary.json").is_file() for name in VARIANTS):
        raise SystemExit(f"--compare-only reads the variants saved in {output_dir}, which lacks one of {VARIANTS}; "
                         "run without --compare-only first")
    variants = {name: Run.load(output_dir / name) for name in VARIANTS}
    checks = {
        "main_run_fleets": {"settings": list(SETTINGS), "forecast": "current_fraction",
                            "max_relative_difference": main_fleets, "tolerance": TOLERANCE},
        "main_run_storm_rows_checked": main_rows,
        "variants": {name: check_variant(name, variant, main, scales[name]) for name, variant in variants.items()},
    }
    totals = crew_totals(main, variants)
    accuracy, metrics = comparison(main, variants)
    report = {
        "protocol": __doc__.split("\n\n", 1)[1].strip(),
        "plan": {"path": FLEET_SIZING_PLAN, "sha256": sha256(FLEET_SIZING_PLAN_FILE)},
        "interpretations": list(INTERPRETATIONS),
        "scale": {**scale, "variants": scales},
        "settings": list(SETTINGS), "periods": {period: list(years) for period, years in PERIODS.items()},
        "draws": DRAWS, "seed": SEED, "checks": checks, "crew_totals": totals,
        "forecasts": {name: {"column": column, "model": model} for name, (column, model) in FORECASTS.items()},
        "forecast_accuracy": accuracy, "metrics": metrics, "decision": decide(metrics),
        "provenance": {
            **regression.provenance(input_path, features_path, features_read=not compare_only),
            "plan": FLEET_SIZING_PLAN, "plan_sha256": sha256(FLEET_SIZING_PLAN_FILE),
            "results_dir": str(results_dir), "output_dir": str(output_dir), "variants_run_here": not compare_only,
            "main_run": main.summary.get("provenance"),
            "files": {str(path): sha256(path) for run in (main, *variants.values()) for path in run.files()},
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "fleet_sizing.json").write_text(json.dumps(finite(report), indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS,
                        help="the main rolling run, a default run of the adopted design (default: storm_join/results)")
    parser.add_argument("--output-dir", type=Path, default=FLEET_SIZING_RESULTS,
                        help="where the variants and fleet_sizing.json go: storm_join/results/fleet_sizing (default) "
                             "or a folder outside storm_join/results")
    parser.add_argument("--compare-only", action="store_true",
                        help="compare the variants already saved in --output-dir instead of running them")
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv",
                        help="the input table the variants read; it must be the main run's")
    parser.add_argument("--features", type=Path, default=CANDIDATE_FEATURES,
                        help="the candidate features the variants read; they must be the main run's")
    args = parser.parse_args()
    regression.guard_output_dir(args.output_dir, fleet_variant=True)
    report = run(args.results_dir, args.output_dir, args.compare_only, args.input, args.features)
    decision = report["decision"]
    oracle = decision["perfect_foresight_mean_loss"]
    print(f"k = {report['scale']['k']:.4f}; equal_crews, primary, 2018-2025 ({decision['storms']} storms): perfect "
          f"foresight's mean loss {oracle['main']:.2f} -> {oracle['variant']:.2f}, difference "
          f"{oracle['difference']:.2f} {oracle['difference_95ci']}")
    for name, values in decision["policies"].items():
        print(f"  {name}: {values['main']:.2f} -> {values['variant']:.2f} ({values['difference']:+.2f})")
    print(f"Decision: {decision['call']}")


if __name__ == "__main__":
    main()
