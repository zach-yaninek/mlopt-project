"""Apply the pre-registered adoption rule to the forecast candidates' runs.

Run from the project root with `python -m storm_join.candidate_report` after the
no-candidate run and the candidate runs (forecast_candidates_plan.md). It reads
`results/candidates/baseline/` and every `results/candidates/<ID>/` that exists
for C1-C5, and writes `report.json`, `candidates_decisions.csv` and
`candidates_policies.csv` to `results/candidates/`. A missing candidate folder is
reported as missing and never stops the others; `--root` reads and writes
another folder of runs.

1. Integrity. A candidate run must hold the no-candidate run's storms and match
   it, per storm and setting, in fleet, scored counties, realized demand, oracle
   loss and the unconditional, size_only and practitioner plans, within 1e-9;
   the plans are compared county by county in every setting
   (rolling_reference_crews.csv). C4 and C5 must also leave every policy but
   ridge unchanged. County labels, the forecast that sizes the fleets and the
   fixed split's rows are checked the same way, and P recomputed from each run's
   storms must match its own summary. Fixed-split outputs must come from the
   run's own candidate (or from no candidate, for the no-candidate run), and
   every run's recorded county_storm.csv and candidate_features.csv must be the
   ones the report reads (SHA-256). Any difference raises. Missing fixed-split
   outputs give warnings; other commits and uncommitted code are deviations.
2. Paired decision statistics for every candidate, setting, policy and period
   (2018-2022, 2023-2025 and 2018-2025), pairing each storm with the same policy
   in the no-candidate run: P = sum(U - L) / sum(U - O) and dP; the regret ratio
   sum(L - O) over the no-candidate sum; the change in tail regret, the CVaR at
   0.8 of L - O as in rolling_evaluation; P_w and dP_w with storm weights
   1 / max(fleet, realized demand); dP without the three storms with the largest
   primary U - O over 2018-2025; the leave-one-storm-out range of dP; and storm
   wins, ties and losses, where a loss change of at most 1e-9 ties. The composite
   Q weights the forecast-using policies as the adoption rule does. For each
   setting and period one matrix numpy.random.default_rng(0).integers(0, n,
   size=(2000, n)) resamples the period's n scored storms, in rolling_storms.csv
   order, for every candidate, policy and statistic. Intervals are the 2.5th and
   97.5th percentiles of the finite draws; a draw whose sum(U - O), or weighted
   sum, is at most 1e-9 is dropped.
3. The adoption rule, applied mechanically: Paths A and B, guardrails G1-G3, the
   decision, the 'confirmed' label by Holm at 0.05 over the five candidates, the
   'forecast improvement, decision-neutral' label (undetermined when the fixed
   split's predictions are missing), and the combination of the adopted
   candidates.
4. Forecast metrics of each candidate's point forecast against the current one,
   and for C1-C3 of the random forest's against the current forest's:
   storm-balanced RMSE and MSE ratios in customers and fractions; storm totals in
   crews (MALE, the mean log ratio, the calibration slope of ln(T + 1) on
   ln(T_hat + 1), and the storms with T_hat + 1 > 4(T + 1)); within-storm
   Spearman; and the total-variation distance of demand shares. Rolling forecasts
   are scored per season and per period; the fixed split's validation (seen) and
   test (unseen) storms each get their own default_rng(0) matrix.
5. Crew diagnostics in the primary setting, from rolling_counties.csv: in slack
   storms, where realized demand does not exceed the fleet, the share of the
   fleet sent and the idle crews; the shares of crews sent to unscored counties
   and to scored counties that end under 1% out; and diagnostic 4(c), the rows
   whose forecast looked weak but which lost at least half their customers.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .regression import CANDIDATE_FEATURES, CANDIDATE_RESULTS, CANDIDATES, FEATURE_NAMES, RESULTS, provenance
from .rolling_evaluation import (
    BASELINE_COUNTY_COLUMNS, BASELINE_STORM_COLUMNS, BASELINE_TOLERANCE, BOOTSTRAP_DRAWS, POLICIES, PRIMARY,
    REFERENCE_CREW_COLUMNS, REFERENCE_CREW_KEYS, REFERENCE_CREWS_FILE, SEED, TAIL_LEVEL, all_settings, same_value,
)
from .rolling_robustness import reciprocal


BASELINE = "baseline"
CANDIDATE_IDS = tuple(CANDIDATES)
FEATURE_CANDIDATES = tuple(name for name, entry in CANDIDATES.items() if entry.point == "ridge")
POINT_CANDIDATES = tuple(name for name, entry in CANDIDATES.items() if entry.point != "ridge")
TOLERANCE = BASELINE_TOLERANCE
SEEN, UNSEEN, FULL = "2018-2022", "2023-2025", "2018-2025"
PERIODS = {SEEN: (2018, 2022), UNSEEN: (2023, 2025), FULL: (2018, 2025)}
ANCHOR = POLICIES.index("unconditional")
# The primary quantity Q: family weights over the ten forecast-using policies for C1-C3, the point rule alone for
# C4-C5. G1's families; a family's dP is the equal-weight mean of its members' dP.
FEATURE_WEIGHTS = {"ridge": 1 / 4, "quantile": 1 / 4, "knn": 1 / 12, "tree": 1 / 12, "rf": 1 / 12,
                   "storm_scenarios": 1 / 20, "cvar_80": 1 / 20, "cvar_90": 1 / 20, "cvar_95": 1 / 20,
                   "robust": 1 / 20}
POINT_WEIGHTS = {"ridge": 1.0}
FAMILIES = {"ridge": ("ridge",), "quantile": ("quantile",), "knn_tree_rf": ("knn", "tree", "rf"),
            "scenarios": ("storm_scenarios", "cvar_80", "cvar_90", "cvar_95", "robust")}
DROP_TOP = 3
A1_PERCENTILE, LOWER, UPPER = 10.0, 2.5, 97.5
B3_FLOOR = -0.02
HOLM_ALPHA = 0.05
COMBINE_MARGIN = 0.005
TOTAL_UNIT = 1000.0  # storm totals in crews of 1,000 customers (clarification 7)
MIN_RANK_COUNTIES = 3
MIN_SEASON_STORMS = 5
UNDER_OUT = 0.01
WEAK_WIND_KT, HEAVY_SHARE = 52.5, 0.5
ROLLING_FILES = ("rolling_storms.csv", "rolling_counties.csv", "rolling_forecasts.csv", REFERENCE_CREWS_FILE,
                 "rolling_summary.json")
PREDICTION_FILES = {"regression": "regression_predictions.csv", "neighbor": "neighbor_predictions.csv"}
METRIC_FILES = {"regression": "regression_metrics.json", "neighbor": "neighbor_metrics.json"}
FRACTION_SUFFIX = "_predicted_fraction_out"
LOG1P_COLUMN = "log1p" + FRACTION_SUFFIX
SPLIT_LABELS = {"validation": "seen", "test": "unseen"}
ADOPT, NOT_ADOPTED, MISSING = "ADOPT", "not adopted", "missing"
CONFIRMED, NOT_CONFIRMED, NEUTRAL = "confirmed", "adopted, not confirmed", "forecast improvement, decision-neutral"
UNDETERMINED = "not adopted, decision-neutral label undetermined"
FIXED_SPLIT_MISSING = "the fixed split's regression predictions are missing from the candidate or the no-candidate run"
FORECAST_METRICS = ("male", "mean_log_ratio", "calibration_slope", "over_4x", "spearman", "tv")
# candidates_policies.csv columns; the crew columns are filled for the primary setting only.
CREW_COLUMNS = ("slack_storms", *(f"{key}_{side}" for key in ("slack_sent_share", "slack_idle_crews",
                                                               "unscored_crew_share", "under_1pct_crew_share")
                                  for side in ("candidate", "baseline")))
POLICY_STATISTICS = ("P_candidate", "P_baseline", "dP", "regret_ratio", "tail_regret_candidate",
                     "tail_regret_baseline", "d_tail_regret", "Pw_candidate", "Pw_baseline", "dPw")
POLICY_FIELDS = ("candidate", "setting", "policy", "period", "storms",
                 *(f"{name}{suffix}" for name in POLICY_STATISTICS for suffix in ("", "_lo", "_hi")),
                 "dP_drop_top3", "loo_dP_min", "loo_dP_min_without", "loo_dP_max", "loo_dP_max_without",
                 "storm_wins", "storm_ties", "storm_losses", *CREW_COLUMNS)

# How the code reads the plan where it is silent. Each line is saved in report.json.
INTERPRETATIONS = (
    "U and O in every candidate's P and dP come from the no-candidate run; they are checked equal within 1e-9.",
    "The regret ratio also drops draws whose no-candidate regret sum is at most 1e-9. Tail regret is the CVaR at 0.8 "
    "of per-storm regret with equal storm weights, computed for each run within each draw; its change is candidate "
    "minus no-candidate.",
    "dP without the three largest-gap storms and the leave-one-storm-out range are point values. Leaving out a storm "
    "whose removal leaves sum(U - O) at most 1e-9 gives no value. The composite Q also gets these, from each storm's "
    "weighted loss change.",
    "'Entirely below 0' and 'entirely above 1 (0)' are strict: an upper bound below 0, a lower bound above 1 (0). A "
    "guardrail statistic without finite draws fails, and a path test on an undefined statistic fails.",
    "Holm: a missing candidate, or an undefined p-value, counts as p = 1, so the family keeps five p-values; shares "
    "of draws count finite draws only. Ties in p keep candidate order, which cannot change Holm's outcome.",
    "Combination, point rule: an adopted log1p candidate qualifies when its ridge dP exceeds the chosen feature "
    "candidate's (0 if none); a qualifying candidate replaces the point forecast. When C4 and C5 both qualify, C5 "
    "replaces it only if its ridge dP is at least 0.005 above C4's, otherwise C4 does; an adopted candidate that does "
    "not qualify never blocks one that does. Equal dQ_P among single-feature candidates goes to the lower ID.",
    "Forecast metrics: within-storm Spearman correlates forecast customers out (fraction x customers served) with "
    "the capped excess on storms with at least 3 scored counties, undefined when either side is constant. TV needs "
    "T > 0 and a positive forecast total. Both changes average over storms where both forecasts define the metric. "
    "The calibration slope is the OLS slope of ln(T + 1) on ln(T_hat + 1) across storms.",
    "Rolling per-season intervals use default_rng(0) over that season's scored storms, in rolling_storms.csv order, "
    "for seasons with at least 5 scored storms. Fixed-split storms are ordered by first appearance in the "
    "no-candidate predictions file; every row there is scored.",
    "G3 and the decision-neutral rolling comparison pair the candidate run's candidate_fraction with the "
    "no-candidate run's current_fraction, which equals the candidate run's current_fraction (checked). The RF "
    "comparison is reported for C1-C3 only; for C4-C5 the forest is checked unchanged.",
    "Crew diagnostics cover the period's scored storms in the primary setting, for every policy (the point rule is "
    "'ridge'). Sent share: the mean over slack storms with a positive fleet of the crews sent to the whole roster "
    "over the fleet. Idle crews: the sum over slack storms of max(crews - demand, 0) on scored counties, with demand "
    "the capped excess / 1,000. The unscored and under-1% shares pool crews over storms; under 1% means capped excess "
    "below 1% of customers served.",
    "Diagnostic 4(c): scored rows of the period's storms with max_50kt_overlap_share = 0, "
    "max_overlapping_forecast_wind_kt <= 52.5 and capped excess at least half of customers served; the mean "
    "forecast fraction is a plain row mean, and the covered share is sum(min(ridge crews, demand)) / sum(demand).",
    "The decision-neutral label needs the fixed split's regression predictions in both runs. Without them its "
    "fixed-split conditions cannot be evaluated: a candidate that is not adopted and meets every other condition is "
    "labeled 'not adopted, decision-neutral label undetermined', any failed condition still gives 'not adopted', and "
    "a warning names the missing files.",
    "Integrity also covers each storm's roster size and the reference plans' unscored shares, the reference plans' "
    "crews county by county in every setting (rolling_reference_crews.csv) and their primary-setting crews in "
    "rolling_counties.csv, rolling_forecasts.csv (keys, scored flags, customers, labels and current_fraction), the "
    "fixed split's rows, and the summary: it must name the candidate, and P recomputed from rolling_storms.csv must "
    "equal its rolling_summary.json within 1e-9. The no-candidate run must name no candidate and have "
    "candidate_fraction equal to current_fraction, and its reference crews must cover every setting and roster "
    "county and equal rolling_counties.csv in the primary setting.",
    "Fixed-split outputs come in pairs, predictions with metrics. A candidate's metrics must carry its registry entry "
    "and its design's feature names (the linear extras for regression.py, the neighbor extras for "
    "neighbor_prediction.py), and only a log1p candidate's regression predictions may hold the log1p model, which "
    "they must; the no-candidate run's metrics carry no candidate and the 11 base features. Any other pairing raises. "
    "C1-C3 are expected to have both fixed-split runs and C4-C5 the regression run; a missing one gives a warning.",
    "Provenance (protocol item 1): every candidate run records the commit and the SHA-256 of county_storm.csv and "
    "candidate_features.csv, and the no-candidate run does so when it writes under results/candidates. Each recorded "
    "input hash must equal the report's county_storm.csv, and the features hash of each run that read the features "
    "the report's features file, or the report raises. A run made at another commit than the no-candidate rolling "
    "run, a run with uncommitted storm_join code changes, a no-candidate output without a record, and another "
    "features hash recorded by a run that does not read the features (the no-candidate run, C4) are listed as "
    "deviations.",
    "The fixed split's validation storms get their own default_rng(0) intervals too; validation is labeled seen.",
)
LABELS = {
    ADOPT: "Path A or Path B holds and guardrails G1-G3 all hold",
    CONFIRMED: "adopted, and the adopting path's 2018-2025 statistic (dQ_P for A, dQ_Pw for B) survives Holm at "
               "0.05 across the five candidates",
    NOT_CONFIRMED: "adopted, but the adopting path's statistic does not survive Holm",
    NEUTRAL: "not adopted, with lower fraction and customer MSE and a negative MALE change on the fixed-split "
             "2023-2025 test and the rolling 2023-2025 storms, and B3; it may replace the reference forecast that "
             "regression.py and neighbor_prediction.py report, but not the forecasts the policies use",
    UNDETERMINED: "not adopted and meets every decision-neutral condition that can be evaluated, but the fixed "
                  "split's regression predictions are missing, so the decision-neutral label cannot be decided",
    NOT_ADOPTED: "every other evaluated candidate",
    MISSING: "no complete run folder, so not evaluated; its Holm p-value counts as 1",
}


# ------------------------------------------------------------------------------------------------- reading

def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(Path(path).read_text())


@dataclass
class Run:
    """One run's rolling outputs and, when present, its fixed-split predictions and metrics."""

    name: str
    folder: Path
    storms: list
    counties: list
    forecasts: list
    reference_crews: list
    summary: dict
    predictions: dict
    metrics: dict

    @classmethod
    def load(cls, folder, name):
        folder = Path(folder)

        def optional(file_name, reader):
            return reader(folder / file_name) if (folder / file_name).exists() else None

        return cls(name, folder, read_csv(folder / "rolling_storms.csv"), read_csv(folder / "rolling_counties.csv"),
                   read_csv(folder / "rolling_forecasts.csv"), read_csv(folder / REFERENCE_CREWS_FILE),
                   read_json(folder / "rolling_summary.json"),
                   {kind: optional(file_name, read_csv) for kind, file_name in PREDICTION_FILES.items()},
                   {kind: optional(file_name, read_json) for kind, file_name in METRIC_FILES.items()})

    @property
    def is_baseline(self):
        return self.name == BASELINE

    def provenance(self):
        """The run's provenance records by output (rolling, regression, neighbor): a candidate's sit in its
        'candidate' block, the no-candidate run's at the top. None where an output or its record is absent."""
        def record(container):
            if container is None:
                return None
            block = container if self.is_baseline else (container.get("candidate") or {})
            return block.get("provenance")

        return {"rolling": record(self.summary), **{kind: record(metrics) for kind, metrics in self.metrics.items()}}


def missing_files(folder):
    return [name for name in ROLLING_FILES if not (Path(folder) / name).exists()]


def keyed(rows, fields, label):
    """Rows by their key fields; a repeated key raises."""
    table = {}
    for row in rows:
        key = tuple(str(row[field]) for field in fields)
        if key in table:
            raise ValueError(f"{label} repeats the key {key}")
        table[key] = row
    return table


def is_scored(value):
    return str(value) in ("1", "True", "true")


def number(value):
    """A CSV cell as a float; empty cells are NaN."""
    return float(value) if value not in (None, "") else np.nan


# ---------------------------------------------------------------------------------------------- integrity

def row_differences(label, rows, reference, fields, columns):
    """Where ``rows`` and the no-candidate ``reference`` differ in their keys, or in ``columns`` beyond 1e-9."""
    here, there = keyed(rows, fields, label), keyed(reference, fields, f"the no-candidate {label}")
    problems = []
    if here.keys() != there.keys():
        missing, extra = sorted(there.keys() - here.keys()), sorted(here.keys() - there.keys())
        problems.append(f"{label}: {len(missing)} no-candidate keys missing (e.g. {missing[:3]}) and {len(extra)} "
                        f"extra keys (e.g. {extra[:3]})")
    absent = [column for column in columns
              if (rows and column not in rows[0]) or (reference and column not in reference[0])]
    if absent:
        problems.append(f"{label} lacks the columns {absent}")
    for key, base in there.items():
        if key in here:
            problems += [f"{label} {key} {column}: {here[key][column]!r} here, {base[column]!r} without a candidate"
                         for column in columns if column not in absent and not same_value(here[key][column],
                                                                                         base[column])]
    return problems


def summary_prescriptiveness(run):
    """Raise unless P recomputed from the run's rolling_storms.csv equals its rolling_summary.json, per setting
    and policy (as rolling_evaluation.bootstrap_summary computes it); return the largest difference."""
    saved, largest, problems = run.summary.get("settings_results", {}), 0.0, []
    scored = {}
    for row in run.storms:
        if int(row["scored_counties"] or 0):
            scored.setdefault(row["setting"], []).append(row)
    for setting, rows in scored.items():
        losses = np.array([[float(row[f"{name}_loss"]) for name in POLICIES] for row in rows])
        oracle = np.array([float(row["oracle_loss"]) for row in rows])
        means = losses.mean(axis=0)
        gap = means[ANCHOR] - oracle.mean()
        values = (means[ANCHOR] - means) / gap if gap > TOLERANCE else np.full(len(POLICIES), np.nan)
        for name, value in zip(POLICIES, values):
            expected = saved.get(setting, {}).get("policies", {}).get(name, {}).get("prescriptiveness")
            if expected is None and not np.isfinite(value):
                continue
            if expected is None or not np.isfinite(value) or abs(value - expected) > TOLERANCE:
                problems.append(f"{setting} {name}: {value} from rolling_storms.csv, {expected} in the summary")
            else:
                largest = max(largest, abs(value - expected))
    if problems:
        raise ValueError(f"{run.folder}: rolling_summary.json does not match rolling_storms.csv: "
                         + "; ".join(problems[:5]))
    return largest


def reference_crew_problems(run):
    """The reference plans' crews must cover every setting and roster county of rolling_counties.csv, and equal its
    crews in the primary setting."""
    counties = keyed(run.counties, ("season", "storm_id", "fips_code"), f"{run.folder}/rolling_counties.csv")
    crews = keyed(run.reference_crews, REFERENCE_CREW_KEYS, f"{run.folder}/{REFERENCE_CREWS_FILE}")
    expected = {(setting.name, *key) for setting in all_settings() for key in counties}
    problems = []
    if crews.keys() != expected:
        missing, extra = sorted(expected - crews.keys()), sorted(crews.keys() - expected)
        problems.append(f"{REFERENCE_CREWS_FILE} lacks {len(missing)} setting-county keys (e.g. {missing[:3]}) and has "
                        f"{len(extra)} others (e.g. {extra[:3]})")
    for key, row in counties.items():
        primary = crews.get((PRIMARY.name, *key))
        if primary is not None:
            problems += [f"{REFERENCE_CREWS_FILE} {key} {column}: {primary[column]!r}, rolling_counties.csv "
                         f"{row[column]!r}" for column in REFERENCE_CREW_COLUMNS
                         if not same_value(primary[column], row[column])]
    return problems


def expected_fixed_split(entry):
    """The fixed-split runs the protocol expects: both for the no-candidate run and C1-C3, regression for C4-C5."""
    return tuple(PREDICTION_FILES) if entry is None or entry.point == "ridge" else ("regression",)


def fixed_split_problems(run, entry):
    """Problems with a run's fixed-split outputs, and the kinds it lacks entirely.

    Predictions and metrics come in pairs. The metrics must describe the run (no candidate block without a
    candidate, the registry entry with one) and its design's feature names, and the regression predictions hold
    the log1p model exactly when the candidate is a log1p candidate.
    """
    problems, missing = [], []
    for kind, file_name in PREDICTION_FILES.items():
        predictions, metrics, metrics_name = run.predictions[kind], run.metrics[kind], METRIC_FILES[kind]
        if predictions is None and metrics is None:
            missing.append(kind)
            continue
        if predictions is None or metrics is None:
            problems.append(f"{metrics_name if metrics is None else file_name} is missing beside "
                            f"{file_name if metrics is None else metrics_name}")
            continue
        described = metrics.get("candidate")
        if entry is None and described is not None:
            problems.append(f"{metrics_name} describes candidate {described.get('id')!r}")
        elif entry is not None:
            expected = entry.describe()
            found = {key: (described or {}).get(key) for key in expected}
            if found != expected:
                problems.append(f"{metrics_name} describes {found if described else 'no candidate'}, not candidate "
                                f"{entry.id} {expected}")
        extras = () if entry is None else entry.linear if kind == "regression" else entry.neighbor
        if metrics.get("feature_names") != [*FEATURE_NAMES, *extras]:
            problems.append(f"{metrics_name} has the features {metrics.get('feature_names')}, not "
                            f"{[*FEATURE_NAMES, *extras]}")
        wants_log1p = kind == "regression" and entry is not None and entry.point == "log1p"
        if bool(predictions) and (LOG1P_COLUMN in predictions[0]) != wants_log1p:
            problems.append(f"{file_name} {'lacks' if wants_log1p else 'holds'} the log1p model")
    return problems, missing


def fixed_split_warnings(label, missing, entry):
    """Warnings for the fixed-split runs the protocol expects that a run lacks."""
    return [f"{label} lacks {PREDICTION_FILES[kind]} and {METRIC_FILES[kind]}: the fixed split's {kind} comparison "
            + ("and the decision-neutral label's fixed-split conditions " if kind == "regression" else "")
            + "cannot be evaluated" for kind in missing if kind in expected_fixed_split(entry)]


def code_changes(record):
    """Tracked storm_join files whose content differed from the recorded commit, outputs under results aside."""
    return [path for path in record.get("storm_join_files_changed_since_commit") or []
            if not path.startswith("storm_join/results/")]


def check_provenance(label, records, inputs, required, baseline_commit=None):
    """Raise unless every provenance record names the report's input table and features file; return deviations.

    ``records`` maps a run's outputs to their records (None where absent); ``required`` lists the outputs that must
    have one. Each record's input SHA-256 must equal the report's county_storm.csv, and its features SHA-256, when
    recorded, the report's features file. A commit other than ``baseline_commit``, uncommitted storm_join code
    changes, and absent records that are not required are returned as deviations.
    """
    problems, deviations = [], []
    for output, record in records.items():
        if record is None:
            (problems if output in required else deviations).append(
                f"{label} {output} output records no provenance")
            continue
        if record.get("input_sha256") != inputs["input_sha256"]:
            problems.append(f"{label} {output} ran on an input with SHA-256 {record.get('input_sha256')}, not "
                            f"{inputs['input']} ({inputs['input_sha256']})")
        features = record.get("features_sha256")
        if record.get("features_read") and features is None:
            problems.append(f"{label} {output} read candidate features but records no SHA-256 for them")
        if features is not None and inputs["features_sha256"] is not None and features != inputs["features_sha256"]:
            # A run that read the features is refused; one that only recorded their hash is not affected by them.
            (problems if record.get("features_read") else deviations).append(
                f"{label} {output} recorded candidate features with SHA-256 {features}, not {inputs['features']} "
                f"({inputs['features_sha256']})" + ("" if record.get("features_read") else ", which it does not read"))
        if baseline_commit is not None and record.get("commit") != baseline_commit:
            deviations.append(f"{label} {output} ran at commit {record.get('commit')}, the no-candidate rolling run "
                              f"at {baseline_commit}")
        if code_changes(record):
            deviations.append(f"{label} {output} ran with uncommitted changes to {code_changes(record)}")
    if problems:
        raise ValueError(f"{label} does not record the inputs this report reads: " + "; ".join(problems[:5]))
    return deviations


def check_baseline(run):
    """The no-candidate run must be one: no candidate in its summary or fixed-split metrics, its ridge plan on the
    current forecast, and its reference crews covering every setting and roster county."""
    problems = []
    if run.summary.get("candidate") is not None:
        problems.append(f"its rolling_summary.json describes candidate {run.summary['candidate'].get('id')!r}")
    if any(not same_value(row["candidate_fraction"], row["current_fraction"]) for row in run.forecasts):
        problems.append("its rolling_forecasts.csv has a candidate_fraction that differs from current_fraction")
    problems += reference_crew_problems(run)
    fixed_problems, missing = fixed_split_problems(run, None)
    problems += fixed_problems
    if problems:
        raise ValueError(f"{run.folder} is not a complete no-candidate run: " + "; ".join(problems[:5]))
    return {"summary_largest_P_difference": summary_prescriptiveness(run),
            "reference_crew_rows": len(run.reference_crews), "fixed_split_missing": missing}


def check_integrity(candidate, run, baseline):
    """Raise unless the candidate run reproduces everything the plan holds fixed (protocol item 1).

    Per storm and setting: the storm set, fleet, scored counties, realized demand, oracle loss and the
    unconditional, size_only and practitioner plans, county by county in every setting; the current forecast that
    sizes the fleets; the fixed split's rows, which must come from this candidate's runs. C4 and C5 change only the
    ridge slot, so every other policy, and the forest's forecast, must match too.
    """
    point_only = CANDIDATES[candidate].point != "ridge"
    others = [name for name in POLICIES if name != "ridge"]
    storm_columns = list(BASELINE_STORM_COLUMNS)
    county_columns = list(BASELINE_COUNTY_COLUMNS)
    forecast_columns = ["scored", "customers_served", "observed_excess_customers_out", "current_fraction"]
    if point_only:
        storm_columns += [f"{name}_{field}" for name in others for field in ("loss", "unscored_share")]
        county_columns += [f"{name}_crews" for name in others]
        forecast_columns.append("rf_fraction")
    storm_columns, county_columns = list(dict.fromkeys(storm_columns)), list(dict.fromkeys(county_columns))
    problems = []
    described = (run.summary.get("candidate") or {}).get("id")
    if described != candidate:
        problems.append(f"rolling_summary.json describes candidate {described!r}")
    problems += row_differences("rolling_storms.csv", run.storms, baseline.storms, ("setting", "season", "storm_id"),
                                storm_columns)
    problems += row_differences("rolling_counties.csv", run.counties, baseline.counties,
                                ("season", "storm_id", "fips_code"), county_columns)
    problems += row_differences(REFERENCE_CREWS_FILE, run.reference_crews, baseline.reference_crews,
                                REFERENCE_CREW_KEYS, REFERENCE_CREW_COLUMNS)
    problems += row_differences("rolling_forecasts.csv", run.forecasts, baseline.forecasts,
                                ("season", "storm_id", "fips_code"), forecast_columns)
    fixed_problems, missing = fixed_split_problems(run, CANDIDATES[candidate])
    problems += fixed_problems
    for kind, file_name in PREDICTION_FILES.items():
        if run.predictions[kind] is not None and baseline.predictions[kind] is not None:
            problems += row_differences(file_name, run.predictions[kind], baseline.predictions[kind],
                                        ("split", "storm_id", "fips_code"),
                                        ("season", "customers_served", "actual_excess_customers_out"))
    if problems:
        raise ValueError(f"Candidate {candidate} in {run.folder} does not reproduce the no-candidate run "
                         f"({len(problems)} problems): " + "; ".join(problems[:5]))
    return {
        "tolerance": TOLERANCE,
        "storm_rows": len(run.storms), "county_rows": len(run.counties), "forecast_rows": len(run.forecasts),
        "reference_crew_rows": len(run.reference_crews),
        "storm_columns": storm_columns, "county_columns": county_columns, "forecast_columns": forecast_columns,
        "reference_crew_columns": list(REFERENCE_CREW_COLUMNS),
        "fixed_split_rows": {kind: None if rows is None else len(rows) for kind, rows in run.predictions.items()},
        "fixed_split_missing": missing,
        "summary_largest_P_difference": summary_prescriptiveness(run),
    }


# ------------------------------------------------------------------------------------------- resampling

def resamples(n, draws=BOOTSTRAP_DRAWS, seed=SEED):
    """Row 0 lists every storm once (the point estimate); rows 1.. are numpy.random.default_rng(seed).integers(0,
    n, size=(draws, n)), the storm resamples (clarification 4)."""
    if n == 0:
        return np.zeros((1, 0), dtype=int)
    return np.vstack([np.arange(n), np.random.default_rng(seed).integers(0, n, size=(draws, n))])


def multiplicities(index, n):
    """How often each storm appears in each row of ``index``."""
    rows = len(index)
    flat = (index + n * np.arange(rows)[:, None]).ravel()
    return np.bincount(flat, minlength=rows * n).reshape(rows, n).astype(float)


def by_draw(numerator, denominator):
    """numerator / denominator per draw, NaN where the denominator is at most 1e-9 (the draw is dropped)."""
    numerator, denominator = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    if numerator.ndim > denominator.ndim:
        denominator = denominator.reshape(denominator.shape + (1,) * (numerator.ndim - denominator.ndim))
    valid = denominator > TOLERANCE
    return np.where(valid, numerator / np.where(valid, denominator, 1.0), np.nan)


def tail_cvar(values, index, level=TAIL_LEVEL):
    """Per row of ``index`` and column of ``values`` (storms x columns), the CVaR at ``level`` of the sampled
    storms' values with equal weights: rolling_evaluation's tail metric, computed as risk_allocation.cvar does."""
    n = index.shape[1]
    if n == 0:
        return np.full((len(index), values.shape[1]), np.nan)
    probabilities = np.full(n, 1 / n)
    probabilities = probabilities / probabilities.sum()
    position = min(int(np.searchsorted(np.cumsum(probabilities), 1 - level)), n - 1)
    sampled = values[index]
    var = -np.partition(-sampled, position, axis=1)[:, position, :]
    return var + np.maximum(sampled - var[:, None, :], 0).transpose(0, 2, 1) @ probabilities / (1 - level)


def finite_draws(values):
    draws = np.asarray(values, dtype=float)[1:]
    return draws[np.isfinite(draws)]


def percentile(values, q):
    draws = finite_draws(values)
    return float(np.percentile(draws, q)) if len(draws) else float("nan")


def bootstrap_p_value(values):
    """Twice the smaller share of finite draws on either side of 0, at most 1 (clarification 5)."""
    draws = finite_draws(values)
    if not len(draws):
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))))


def describe(values, intervals=True):
    """A statistic's point value (row 0) and the 2.5th-97.5th percentile interval of its finite draws."""
    values = np.asarray(values, dtype=float)
    draws = finite_draws(values) if intervals else np.array([])
    return {"value": float(values[0]),
            "interval": [float(np.percentile(draws, LOWER)), float(np.percentile(draws, UPPER))] if len(draws)
            else None}


def describe_columns(values):
    """describe() for every column of a (1 + draws) x columns array; one percentile call when no draw is dropped."""
    values = np.asarray(values, dtype=float)
    draws = values[1:]
    if not len(draws) or not np.isfinite(draws).all():
        return [describe(column) for column in values.T]
    bounds = np.percentile(draws, [LOWER, UPPER], axis=0)
    return [{"value": float(point), "interval": [float(low), float(high)]}
            for point, low, high in zip(values[0], bounds[0], bounds[1])]


def describe_composite(values):
    return {**describe(values), "percentile_10": percentile(values, A1_PERCENTILE),
            "percentile_2_5": percentile(values, LOWER), "p_value": bootstrap_p_value(values),
            "finite_draws": int(len(finite_draws(values)))}


# ------------------------------------------------------------------------------------------ the adoption rule

def composite_weights(candidate):
    """Policy weights of Q: the family weights for C1-C3, the point rule alone for C4-C5."""
    return dict(FEATURE_WEIGHTS if CANDIDATES[candidate].point == "ridge" else POINT_WEIGHTS)


def weight_vector(candidate):
    weights = composite_weights(candidate)
    return np.array([weights.get(name, 0.0) for name in POLICIES])


def changed_families(candidate):
    """G1's families among the policies the candidate changes."""
    return dict(FAMILIES) if CANDIDATES[candidate].point == "ridge" else {"ridge": FAMILIES["ridge"]}


def holm(p_values, alpha=HOLM_ALPHA):
    """Holm's step-down test at ``alpha`` over every candidate's p-value; a missing or undefined one counts as 1."""
    names = list(p_values)
    values = {name: float(p) if p is not None and np.isfinite(p) else 1.0 for name, p in p_values.items()}
    order = sorted(names, key=lambda name: (values[name], names.index(name)))
    result, rejecting = {}, True
    for rank, name in enumerate(order, start=1):
        threshold = alpha / (len(order) - rank + 1)
        rejecting = rejecting and values[name] <= threshold
        result[name] = {"p_value": values[name], "rank": rank, "threshold": threshold, "rejected": rejecting}
    return result


def combine(outcomes):
    """The adoption rule's combination of adopted candidates.

    ``outcomes`` maps candidate IDs to {"adopted", "dQ_P", "ridge_dP"}: adoption, and dQ_P and the ridge policy's
    dP in the primary setting over 2018-2025. Fleet sizing always stays on the 11-feature Ridge.
    """
    adopted = [name for name in CANDIDATE_IDS if (outcomes.get(name) or {}).get("adopted")]
    features = [name for name in adopted if name in FEATURE_CANDIDATES]
    singles = [name for name in features if name != "C3"]
    best_single = max(singles, key=lambda name: np.nan_to_num(outcomes[name]["dQ_P"], nan=-np.inf)) if singles \
        else None
    if "C3" in features and all(outcomes["C3"]["dQ_P"] >= outcomes[name]["dQ_P"] + COMBINE_MARGIN
                                for name in singles):
        feature = "C3"
    else:
        feature = best_single
    reference = outcomes[feature]["ridge_dP"] if feature else 0.0
    against = f"{feature or 'no feature candidate'} ({reference:.4f})"
    points = [name for name in adopted if name in POINT_CANDIDATES]
    # An adopted log1p candidate qualifies when its ridge dP exceeds the reference; the 0.005 margin only decides
    # between C4 and C5 when both qualify, so a candidate that does not qualify never blocks one that does.
    qualifying = [name for name in points if outcomes[name]["ridge_dP"] > reference]
    if len(qualifying) == 2:
        chosen = "C5" if outcomes["C5"]["ridge_dP"] >= outcomes["C4"]["ridge_dP"] + COMBINE_MARGIN else "C4"
        point_rule = (f"C4 and C5 ridge dP exceed {against}; C5 is "
                      + ("at least 0.005 above C4" if chosen == "C5" else "not 0.005 above C4, so C4 replaces it"))
    elif qualifying:
        chosen = qualifying[0]
        others = [name for name in points if name not in qualifying]
        point_rule = (f"{chosen} ridge dP exceeds {against}"
                      + "".join(f"; adopted {name}'s does not" for name in others))
    else:
        chosen = None
        point_rule = ("no log1p candidate adopted" if not points else
                      f"no adopted log1p candidate's ridge dP ({', '.join(points)}) exceeds {against}")
    return {
        "adopted": adopted,
        "feature_policies": feature,
        "feature_rule": ("none adopted" if not features else
                         "the only adopted feature candidate" if feature == "C3" and not singles else
                         "C3 beats every adopted single feature by at least 0.005" if feature == "C3" else
                         "largest dQ_P over 2018-2025 among adopted single features"),
        "log1p_adopted": points,
        "log1p_qualifying": qualifying,
        "log1p_candidate": chosen,
        "point_forecast": chosen or feature or "current",
        "point_rule": point_rule,
        "reference_ridge_dP": reference,
        "fleet_sizing": "the baseline 11-feature Ridge",
    }


# ----------------------------------------------------------------------------------- decision statistics

@dataclass
class Sample:
    """One setting and period: its scored storms, the no-candidate arrays and the shared resamples."""

    keys: list
    names: list
    losses: np.ndarray
    oracle: np.ndarray
    fleet: np.ndarray
    demand: np.ndarray
    weights: np.ndarray
    index: np.ndarray
    count: np.ndarray
    keep: np.ndarray
    baseline: dict


def loss_matrix(rows, keys):
    return np.array([[float(rows[key][f"{name}_loss"]) for name in POLICIES] for key in keys],
                    dtype=float).reshape(len(keys), len(POLICIES))


def baseline_statistics(losses, oracle, weights, index, count):
    """The no-candidate run's P, P_w and tail regret per policy over the point sample and the draws."""
    unconditional = losses[:, ANCHOR]
    gap = unconditional - oracle
    regret = losses - oracle[:, None]
    return {
        "P": by_draw(count @ (unconditional[:, None] - losses), count @ gap),
        "Pw": by_draw(count @ (weights[:, None] * (unconditional[:, None] - losses)), count @ (weights * gap)),
        "regret": count @ regret,
        "tail_regret": tail_cvar(regret, index),
    }


def paired_statistics(sample, losses):
    """Per policy, the candidate's paired statistics over the point sample (row 0) and the draws (rows 1..)."""
    base, oracle, weights, count = sample.losses, sample.oracle, sample.weights, sample.count
    unconditional = base[:, ANCHOR]
    gap, gain = unconditional - oracle, base - losses
    regret = losses - oracle[:, None]
    tail = tail_cvar(regret, sample.index)
    return {
        "P_candidate": by_draw(count @ (unconditional[:, None] - losses), count @ gap),
        "P_baseline": sample.baseline["P"],
        "dP": by_draw(count @ gain, count @ gap),
        "regret_ratio": by_draw(count @ regret, sample.baseline["regret"]),
        "tail_regret_candidate": tail,
        "tail_regret_baseline": sample.baseline["tail_regret"],
        "d_tail_regret": tail - sample.baseline["tail_regret"],
        "Pw_candidate": by_draw(count @ (weights[:, None] * (unconditional[:, None] - losses)),
                                count @ (weights * gap)),
        "Pw_baseline": sample.baseline["Pw"],
        "dPw": by_draw(count @ (weights[:, None] * gain), count @ (weights * gap)),
    }


def leave_one_out(gain, gap, keys, names):
    """Per column of ``gain`` (storms x columns), the smallest and largest dP with one storm left out."""
    values = by_draw(gain.sum(axis=0)[None, :] - gain, gap.sum() - gap) if len(gap) else np.zeros((0, gain.shape[1]))
    result = []
    for column in values.T:
        if not np.isfinite(column).any():
            result.append({"min": None, "min_without": None, "max": None, "max_without": None})
            continue
        low, high = int(np.nanargmin(column)), int(np.nanargmax(column))
        result.append({"min": float(column[low]), "min_without": f"{names[low]} ({keys[low][1]})",
                       "max": float(column[high]), "max_without": f"{names[high]} ({keys[high][1]})"})
    return result


def storm_record(gain):
    """Storm wins, ties and losses of the candidate (gain = no-candidate loss minus candidate loss)."""
    return {"wins": (gain > TOLERANCE).sum(axis=0), "ties": (np.abs(gain) <= TOLERANCE).sum(axis=0),
            "losses": (gain < -TOLERANCE).sum(axis=0)}


def dropped_dp(gain, gap, keep):
    total = gap[keep].sum()
    return gain[keep].sum(axis=0) / total if total > TOLERANCE else np.full(gain.shape[1], np.nan)


def decision_report(candidate, run, context):
    """Every paired decision statistic of one candidate: per setting and period, the policies, G1's families
    and the composite Q, as JSON-ready blocks and the raw composite and family draws the rule needs."""
    q = weight_vector(candidate)
    families = changed_families(candidate)
    columns = {family: [POLICIES.index(name) for name in members] for family, members in families.items()}
    report, raw = {}, {}
    for setting in context.settings:
        rows = keyed([row for row in run.storms if row["setting"] == setting], ("season", "storm_id"),
                     f"{run.folder}/rolling_storms.csv ({setting})")
        report[setting] = {}
        for period in PERIODS:
            sample = context.samples[setting, period]
            losses = loss_matrix(rows, sample.keys)
            statistics = paired_statistics(sample, losses)
            gain, gap = sample.losses - losses, sample.losses[:, ANCHOR] - sample.oracle
            dropped = dropped_dp(gain, gap, sample.keep)
            loo = leave_one_out(gain, gap, sample.keys, sample.names)
            record = storm_record(gain)
            described = {key: describe_columns(values) for key, values in statistics.items()}
            policies = {}
            for column, name in enumerate(POLICIES):
                policies[name] = {
                    **{key: blocks[column] for key, blocks in described.items()},
                    "dP_drop_top3": float(dropped[column]),
                    "leave_one_out_dP": loo[column],
                    "storm_record": {key: int(values[column]) for key, values in record.items()},
                }
            composite = {key: statistics[key] @ q for key in ("dP", "dPw", "P_candidate", "P_baseline",
                                                               "Pw_candidate", "Pw_baseline")}
            composite_gain = gain @ q
            family_draws = {family: statistics["dP"][:, members].mean(axis=1) for family, members in columns.items()}
            raw[setting, period] = {"dQ_P": composite["dP"], "dQ_Pw": composite["dPw"],
                                    "dQ_P_drop_top3": float(dropped @ q), "families": family_draws}
            report[setting][period] = {
                "storms": len(sample.keys),
                "storms_without_drop_top3": int(sample.keep.sum()),
                "composite": {
                    "dQ_P": describe_composite(composite["dP"]),
                    "dQ_Pw": describe_composite(composite["dPw"]),
                    **{f"Q_{key}": describe(composite[key]) for key in ("P_candidate", "P_baseline", "Pw_candidate",
                                                                        "Pw_baseline")},
                    "dQ_P_drop_top3": float(dropped @ q),
                    "leave_one_out_dQ_P": leave_one_out(composite_gain[:, None], gap, sample.keys, sample.names)[0],
                    "storm_record": {key: int(values[0]) for key, values in storm_record(composite_gain[:, None])
                                     .items()},
                },
                "families": {family: describe(values) for family, values in family_draws.items()},
                "policies": policies,
            }
    return report, raw


# --------------------------------------------------------------------------------------- forecast metrics

def storm_metrics(storm, customers, observed, fraction, storms):
    """Per-storm forecast metrics over scored counties; ``storm`` gives each county's storm position."""
    predicted = fraction * customers
    rows = np.bincount(storm, minlength=storms).astype(float)

    def total(values):
        return np.bincount(storm, weights=values, minlength=storms)

    with np.errstate(divide="ignore", invalid="ignore"):
        table = {"rows": rows, "mse_customers": total((predicted - observed) ** 2) / rows,
                 "mse_fractions": total((fraction - observed / customers) ** 2) / rows,
                 "total": total(observed) / TOTAL_UNIT, "forecast_total": total(predicted) / TOTAL_UNIT}
    spearman, distance = np.full(storms, np.nan), np.full(storms, np.nan)
    order = np.argsort(storm, kind="stable")
    bounds = np.searchsorted(storm[order], np.arange(storms + 1))
    for position in range(storms):
        members = order[bounds[position]:bounds[position + 1]]
        forecast, actual = predicted[members], observed[members]
        if len(members) >= MIN_RANK_COUNTIES and np.ptp(forecast) > 0 and np.ptp(actual) > 0:
            spearman[position] = spearmanr(forecast, actual).statistic
        if actual.sum() > 0 and forecast.sum() > 0:
            distance[position] = 0.5 * np.abs(forecast / forecast.sum() - actual / actual.sum()).sum()
    table["spearman"], table["tv"] = spearman, distance
    return table


def slopes(x, y):
    """The OLS slope of y on x within each row; NaN where x does not vary."""
    x, y = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    spread = (x * x).sum(axis=1)
    return np.where(spread > 1e-12, (x * y).sum(axis=1) / np.where(spread > 1e-12, spread, 1.0), np.nan)


def forecast_statistics(current, candidate, index):
    """Paired statistics of two per-storm metric tables over the point sample (row 0) and the draws."""
    n = len(current["rows"])
    count = multiplicities(index, n)
    size = count.sum(axis=1)
    tables = {"current": current, "candidate": candidate}
    statistics = {}
    for scale in ("customers", "fractions"):
        mse = {name: by_draw(count @ table[f"mse_{scale}"], size) for name, table in tables.items()}
        for name, values in mse.items():
            statistics[f"rmse_{scale}_{name}"] = np.sqrt(values)
        statistics[f"mse_ratio_{scale}"] = by_draw(mse["candidate"], mse["current"])
    actual = np.log(current["total"] + 1)
    for name, table in tables.items():
        predicted = np.log(table["forecast_total"] + 1)
        statistics[f"male_{name}"] = by_draw(count @ np.abs(predicted - actual), size)
        statistics[f"mean_log_ratio_{name}"] = by_draw(count @ (predicted - actual), size)
        statistics[f"calibration_slope_{name}"] = slopes(predicted[index], actual[index]) if n else np.array([np.nan])
        statistics[f"over_4x_{name}"] = count @ (table["forecast_total"] + 1 > 4 * (table["total"] + 1))
    counts = {"storms": n}
    for metric in ("spearman", "tv"):
        common = np.isfinite(current[metric]) & np.isfinite(candidate[metric])
        counts[f"{metric}_storms"] = int(common.sum())
        for name, table in tables.items():
            statistics[f"{metric}_{name}"] = by_draw(count[:, common] @ table[metric][common],
                                                     count[:, common].sum(axis=1))
    for metric in FORECAST_METRICS:
        statistics[f"{metric}_change"] = statistics[f"{metric}_candidate"] - statistics[f"{metric}_current"]
    return statistics, counts


def describe_forecasts(statistics, counts, intervals):
    return {**counts, "intervals": bool(intervals),
            **{name: describe(values, intervals) for name, values in statistics.items()}}


@dataclass
class ForecastRows:
    """Scored rows of a forecasts table, in the no-candidate run's order."""

    keys: list
    storms: list
    customers: np.ndarray
    observed: np.ndarray

    @classmethod
    def from_rolling(cls, rows):
        scored = [row for row in rows if is_scored(row["scored"])]
        return cls([(row["season"], row["storm_id"], row["fips_code"]) for row in scored],
                   [(row["season"], row["storm_id"]) for row in scored],
                   np.array([float(row["customers_served"]) for row in scored]),
                   np.array([float(row["observed_excess_customers_out"]) for row in scored]))

    def column(self, rows, name, fields=("season", "storm_id", "fips_code")):
        table = keyed(rows, fields, "forecast rows")
        return np.array([float(table[key][name]) for key in self.keys])

    def tables(self, storms, values):
        """Per-storm metrics of one forecast over ``storms``, in that order."""
        position = {key: i for i, key in enumerate(storms)}
        located = np.array([position.get(key, -1) for key in self.storms], dtype=int)
        mask = located >= 0
        return storm_metrics(located[mask], self.customers[mask], self.observed[mask], values[mask], len(storms))


def subset(table, positions):
    return {name: values[positions] for name, values in table.items()}


def rolling_forecast_report(candidate, run, context):
    """The candidate's point forecast (and for C1-C3 the forest's) against the current one, per period with
    clarification 4's draws and per season; returns the report and the statistics the rule needs."""
    frame, base = context.forecast_rows, context.baseline.forecasts
    pairs = {"point": ("current_fraction (no-candidate run)", frame.column(base, "current_fraction"),
                       "candidate_fraction", frame.column(run.forecasts, "candidate_fraction"))}
    if CANDIDATES[candidate].point == "ridge":
        pairs["rf"] = ("rf_fraction (no-candidate run)", frame.column(base, "rf_fraction"),
                       "rf_fraction (candidate run)", frame.column(run.forecasts, "rf_fraction"))
    report, raw = {}, {}
    storms = context.samples[PRIMARY.name, FULL].keys
    position = {key: i for i, key in enumerate(storms)}
    seasons = sorted({key[0] for key in storms}, key=int)
    for name, (current_label, current, candidate_label, values) in pairs.items():
        tables = (context.current_tables(name, current), frame.tables(storms, values))
        periods = {}
        for period in PERIODS:
            sample = context.samples[PRIMARY.name, period]
            positions = [position[key] for key in sample.keys]
            statistics, counts = forecast_statistics(*(subset(table, positions) for table in tables), sample.index)
            raw[name, period] = statistics
            periods[period] = describe_forecasts(statistics, counts, True)
        by_season = {}
        for season in seasons:
            positions = [i for i, key in enumerate(storms) if key[0] == season]
            intervals = len(positions) >= MIN_SEASON_STORMS
            index = resamples(len(positions)) if intervals else np.arange(len(positions))[None, :]
            by_season[season] = describe_forecasts(*forecast_statistics(
                *(subset(table, positions) for table in tables), index), intervals)
        report[name] = {"current": current_label, "candidate": candidate_label, "periods": periods,
                        "seasons": by_season}
    return report, raw


def fixed_split_report(candidate, run, context):
    """Each model column of the candidate's fixed-split predictions against the same model without a candidate
    (log1p against the current Ridge), with validation storms labeled seen and test storms unseen."""
    baseline, report, raw = context.baseline, {}, {}
    for kind, file_name in PREDICTION_FILES.items():
        rows, base_rows = run.predictions[kind], baseline.predictions[kind]
        if rows is None or base_rows is None:
            missing = [where for where, table in (("candidate", rows), ("no-candidate", base_rows)) if table is None]
            report[kind] = {"status": "missing", "reason": f"no {file_name} in the {' and '.join(missing)} run"}
            continue
        models = [column[:-len(FRACTION_SUFFIX)] for column in rows[0] if column.endswith(FRACTION_SUFFIX)]
        current_models = {column[:-len(FRACTION_SUFFIX)] for column in base_rows[0] if column.endswith(FRACTION_SUFFIX)}
        splits = {}
        for split, label in SPLIT_LABELS.items():
            base_split = [row for row in base_rows if row["split"] == split]
            if not base_split:
                continue
            storms = list(dict.fromkeys(row["storm_id"] for row in base_split))
            position = np.array([storms.index(row["storm_id"]) for row in base_split])
            customers = np.array([float(row["customers_served"]) for row in base_split])
            observed = np.array([float(row["actual_excess_customers_out"]) for row in base_split])
            table = keyed([row for row in rows if row["split"] == split], ("storm_id", "fips_code"), file_name)
            keys = [(row["storm_id"], row["fips_code"]) for row in base_split]
            index = resamples(len(storms))
            results = {}
            for model in models:
                reference = model if model in current_models else "ridge" if model == "log1p" else None
                if reference not in current_models:
                    results[model] = {"status": "no current model to compare"}
                    continue
                cache = context.fixed_tables
                if (kind, split, reference) not in cache:
                    current = np.array([float(row[reference + FRACTION_SUFFIX]) for row in base_split])
                    cache[kind, split, reference] = storm_metrics(position, customers, observed, current, len(storms))
                values = np.array([float(table[key][model + FRACTION_SUFFIX]) for key in keys])
                statistics, counts = forecast_statistics(
                    cache[kind, split, reference], storm_metrics(position, customers, observed, values, len(storms)),
                    index)
                raw[kind, split, model] = statistics
                results[model] = {"current_model": reference, **describe_forecasts(statistics, counts, True)}
            splits[split] = {"label": label, "storms": len(storms), "rows": len(base_split), "models": results}
        report[kind] = splits
    return report, raw


# ---------------------------------------------------------------------------------------- crew diagnostics

@dataclass
class CountyRows:
    """The primary setting's roster counties of the scored storms, in the no-candidate run's order."""

    keys: list
    storms: list
    scored: np.ndarray
    customers: np.ndarray
    observed: np.ndarray
    weak: np.ndarray

    @classmethod
    def build(cls, rows, scored_storms, table):
        rows = [row for row in rows if (row["season"], row["storm_id"]) in scored_storms]
        keys = [(row["season"], row["storm_id"], row["fips_code"]) for row in rows]
        customers = np.array([float(row["customers_served"]) for row in rows])
        observed = np.array([number(row["observed_excess_customers_out"]) for row in rows])
        scored = np.array([is_scored(row["scored"]) for row in rows], dtype=bool)
        attributes = []
        for row, served in zip(rows, customers):
            entry = table.get((row["storm_id"], row["fips_code"]))
            if entry is None:
                raise ValueError(f"county_storm.csv has no row for {row['storm_id']} {row['fips_code']}")
            if abs(float(entry["customers_served"]) - served) > TOLERANCE:
                raise ValueError(f"county_storm.csv gives {row['storm_id']} {row['fips_code']} "
                                 f"{entry['customers_served']} customers, the rolling run {served}")
            attributes.append((float(entry["max_50kt_overlap_share"]),
                               float(entry["max_overlapping_forecast_wind_kt"])))
        attributes = np.array(attributes, dtype=float).reshape(len(rows), 2)
        with np.errstate(invalid="ignore"):
            weak = (scored & (attributes[:, 0] == 0) & (attributes[:, 1] <= WEAK_WIND_KT)
                    & (observed >= HEAVY_SHARE * customers))
        return cls(keys, [key[:2] for key in keys], scored, customers, observed, weak)

    def crews(self, rows):
        table = keyed(rows, ("season", "storm_id", "fips_code"), "rolling_counties.csv")
        return np.array([[float(table[key][f"{name}_crews"]) for name in POLICIES] for key in self.keys],
                        dtype=float).reshape(len(self.keys), len(POLICIES))


def crew_statistics(counties, crews, storms, fleet, demand):
    """Crew diagnostics of every policy (columns of ``crews``) over one period's storms."""
    position = {key: i for i, key in enumerate(storms)}
    located = np.array([position.get(key, -1) for key in counties.storms], dtype=int)
    mask = located >= 0
    crews, located = crews[mask], located[mask]
    scored, customers, observed = counties.scored[mask], counties.customers[mask], counties.observed[mask]
    need = np.where(scored, np.nan_to_num(observed) / PRIMARY.customers_per_crew, 0.0)
    sent = np.zeros((len(storms), crews.shape[1]))
    idle = np.zeros((len(storms), crews.shape[1]))
    np.add.at(sent, located, crews)
    np.add.at(idle, located[scored], np.maximum(crews[scored] - need[scored, None], 0))
    slack = ~(demand > fleet)
    usable = slack & (fleet > TOLERANCE)
    total = crews.sum(axis=0)
    with np.errstate(invalid="ignore"):
        under = scored & (observed < UNDER_OUT * customers)
    return {
        "slack_storms": int(slack.sum()),
        "slack_sent_share": (sent[usable] / fleet[usable, None]).mean(axis=0) if usable.any()
        else np.full(crews.shape[1], np.nan),
        "slack_idle_crews": idle[slack].sum(axis=0),
        "unscored_crew_share": by_draw(crews[~scored].sum(axis=0), total),
        "under_1pct_crew_share": by_draw(crews[under].sum(axis=0), total),
    }


def crew_report(run, context):
    """Crew diagnostics per policy and period, candidate against the no-candidate run, and diagnostic 4(c)."""
    counties = context.county_rows
    candidate_crews, base_crews = counties.crews(run.counties), context.base_crews
    ridge = POLICIES.index("ridge")
    current_fraction = context.forecast_column(context.baseline.forecasts, "current_fraction")
    candidate_fraction = context.forecast_column(run.forecasts, "candidate_fraction")
    crews, weak_rows = {}, {}
    for period in PERIODS:
        sample = context.samples[PRIMARY.name, period]
        here = crew_statistics(counties, candidate_crews, sample.keys, sample.fleet, sample.demand)
        there = crew_statistics(counties, base_crews, sample.keys, sample.fleet, sample.demand)
        crews[period] = {name: {"slack_storms": here["slack_storms"],
                                **{f"{key}_{side}": float(values[key][column])
                                   for key in ("slack_sent_share", "slack_idle_crews", "unscored_crew_share",
                                               "under_1pct_crew_share")
                                   for side, values in (("candidate", here), ("baseline", there))}}
                         for column, name in enumerate(POLICIES)}
        members = set(sample.keys)
        weak = counties.weak & np.array([key in members for key in counties.storms], dtype=bool)
        need = np.nan_to_num(counties.observed[weak]) / PRIMARY.customers_per_crew
        covered = {side: float(np.minimum(values[weak, ridge], need).sum() / need.sum()) if need.sum() > 0 else None
                   for side, values in (("current", base_crews), ("candidate", candidate_crews))}
        weak_rows[period] = {
            "rows": int(weak.sum()), "storms": len({key for key, flag in zip(counties.storms, weak) if flag}),
            "mean_forecast_fraction_current": float(current_fraction[weak].mean()) if weak.any() else None,
            "mean_forecast_fraction_candidate": float(candidate_fraction[weak].mean()) if weak.any() else None,
            "demand_crews": float(need.sum()),
            "demand_covered_by_point_rule_current": covered["current"],
            "demand_covered_by_point_rule_candidate": covered["candidate"],
        }
    return crews, weak_rows


# ------------------------------------------------------------------------------------------------ context

class Context:
    """The no-candidate run's storm sets, resamples, statistics and county rows, shared by every candidate, and the
    inputs the report reads (``inputs``: the county table's and features file's paths and SHA-256)."""

    def __init__(self, baseline, county_table, inputs=None):
        self.baseline = baseline
        self.inputs = inputs
        self.baseline_commit = (baseline.provenance()["rolling"] or {}).get("commit")
        self.settings = [setting.name for setting in all_settings()]
        present = list(dict.fromkeys(row["setting"] for row in baseline.storms))
        if sorted(present) != sorted(self.settings):
            raise ValueError(f"The no-candidate run must hold the settings {self.settings}, not {present}")
        self.samples = {}
        for setting in self.settings:
            rows = keyed([row for row in baseline.storms if row["setting"] == setting], ("season", "storm_id"),
                         f"rolling_storms.csv ({setting})")
            scored = [key for key, row in rows.items() if int(row["scored_counties"] or 0)]
            for period, (first, last) in PERIODS.items():
                keys = [key for key in scored if first <= int(key[0]) <= last]
                losses = loss_matrix(rows, keys)
                oracle = np.array([float(rows[key]["oracle_loss"]) for key in keys])
                fleet = np.array([float(rows[key]["fleet"]) for key in keys])
                demand = np.array([float(rows[key]["realized_demand"]) for key in keys])
                weights = reciprocal(np.maximum(fleet, demand))
                index = resamples(len(keys))
                count = multiplicities(index, len(keys))
                self.samples[setting, period] = Sample(
                    keys, [rows[key]["storm_name"] for key in keys], losses, oracle, fleet, demand, weights, index,
                    count, np.ones(len(keys), dtype=bool), baseline_statistics(losses, oracle, weights, index, count))
        full = self.samples[PRIMARY.name, FULL]
        gap = full.losses[:, ANCHOR] - full.oracle
        top = np.argsort(-gap, kind="stable")[:DROP_TOP]
        self.drop_top = [{"season": int(full.keys[i][0]), "storm_id": full.keys[i][1], "storm_name": full.names[i],
                          "unconditional_minus_oracle": float(gap[i])} for i in top]
        dropped = {full.keys[i] for i in top}
        for sample in self.samples.values():
            sample.keep = np.array([key not in dropped for key in sample.keys], dtype=bool)
        self.forecast_rows = ForecastRows.from_rolling(baseline.forecasts)
        scored_storms = set(full.keys)
        if set(self.forecast_rows.storms) != scored_storms:
            raise ValueError("The storms with scored rows in rolling_forecasts.csv differ from the scored storms in "
                             "rolling_storms.csv")
        self.county_rows = CountyRows.build(baseline.counties, scored_storms, county_table)
        if set(self.county_rows.storms) != scored_storms:
            raise ValueError("rolling_counties.csv does not hold every scored storm")
        self.base_crews = self.county_rows.crews(baseline.counties)
        self._current_tables, self.fixed_tables = {}, {}

    def current_tables(self, name, values):
        """Per-storm metrics of a no-candidate forecast over the scored storms, computed once."""
        if name not in self._current_tables:
            self._current_tables[name] = self.forecast_rows.tables(self.samples[PRIMARY.name, FULL].keys, values)
        return self._current_tables[name]

    def forecast_column(self, rows, name):
        """A rolling_forecasts.csv column aligned with the county rows."""
        table = keyed(rows, ("season", "storm_id", "fips_code"), "rolling_forecasts.csv")
        return np.array([float(table[key][name]) for key in self.county_rows.keys])


# ------------------------------------------------------------------------------------------- per candidate

def criterion(statistic, value, rule, passes):
    return {"statistic": statistic, "value": value, "rule": rule, "passes": bool(passes)}


def interval_of(values):
    return describe(values)["interval"]


def adoption(candidate, raw, forecasts, fixed, context):
    """Paths A and B, guardrails G1-G3 and the decision-neutral conditions for one candidate (labels after Holm)."""
    full, unseen = raw[PRIMARY.name, FULL], raw[PRIMARY.name, UNSEEN]
    a1, a3, a4 = percentile(full["dQ_P"], A1_PERCENTILE), float(full["dQ_P_drop_top3"]), float(full["dQ_Pw"][0])
    b1, b3 = percentile(full["dQ_Pw"], LOWER), percentile(full["dQ_P"], LOWER)
    a2, b2 = float(unseen["dQ_P"][0]), float(unseen["dQ_Pw"][0])
    tests = {
        "A1": criterion("10th percentile of dQ_P, primary, 2018-2025", a1, "> 0", a1 > 0),
        "A2": criterion("dQ_P, primary, 2023-2025", a2, ">= 0", a2 >= 0),
        "A3": criterion("dQ_P without the three largest-gap storms, primary, 2018-2025", a3, ">= 0", a3 >= 0),
        "A4": criterion("dQ_Pw, primary, 2018-2025", a4, ">= 0", a4 >= 0),
        "B1": criterion("2.5th percentile of dQ_Pw, primary, 2018-2025", b1, "> 0", b1 > 0),
        "B2": criterion("dQ_Pw, primary, 2023-2025", b2, ">= 0", b2 >= 0),
        "B3": criterion("2.5th percentile of dQ_P, primary, 2018-2025", b3, f"> {B3_FLOOR}", b3 > B3_FLOOR),
    }
    path_a = all(tests[name]["passes"] for name in ("A1", "A2", "A3", "A4"))
    path_b = all(tests[name]["passes"] for name in ("B1", "B2", "B3"))
    families = {}
    for family, values in full["families"].items():
        interval = interval_of(values)
        families[family] = {**describe(values), "passes": interval is not None and interval[1] >= 0}
    settings = {}
    for setting in context.settings:
        if setting != PRIMARY.name:
            values = raw[setting, FULL]["dQ_P"]
            interval = interval_of(values)
            settings[setting] = {**describe(values), "passes": interval is not None and interval[1] >= 0}
    point = forecasts["point", FULL]
    ratio, male = describe(point["mse_ratio_customers"]), describe(point["male_change"])
    g3 = (ratio["interval"] is not None and male["interval"] is not None
          and not ratio["interval"][0] > 1 and not male["interval"][0] > 0)
    guardrails = {
        "G1": {"passes": all(entry["passes"] for entry in families.values()),
               "rule": "no changed family's 95% interval for dP lies entirely below 0 (primary, 2018-2025)",
               "families": families},
        "G2": {"passes": all(entry["passes"] for entry in settings.values()),
               "rule": "no other setting's 95% interval for dQ_P over 2018-2025 lies entirely below 0",
               "settings": settings},
        "G3": {"passes": bool(g3),
               "rule": "rolling 2018-2025: the customer-MSE ratio's 95% interval not entirely above 1 and the MALE "
                       "change's not entirely above 0",
               "mse_ratio_customers": ratio, "male_change": male},
    }
    adopted = (path_a or path_b) and all(entry["passes"] for entry in guardrails.values())
    path = ("A" if path_a else "B") if adopted else None
    statistic = "dQ_Pw" if path == "B" else "dQ_P"
    model = "ridge" if CANDIDATES[candidate].point == "ridge" else "log1p"
    conditions = {}
    for scope, statistics in (("fixed_split_test", fixed.get(("regression", "test", model))),
                              ("rolling_2023_2025", forecasts["point", UNSEEN])):
        for name, rule in (("mse_ratio_fractions", "< 1"), ("mse_ratio_customers", "< 1"), ("male_change", "< 0")):
            described = f"{name}, {scope.replace('_', ' ')}" + (f" ({model})" if scope.startswith("fixed") else "")
            if statistics is None:  # the fixed split's predictions are missing: the condition cannot be evaluated
                conditions[f"{scope}_{name}"] = {**criterion(described, None, rule, False), "passes": None,
                                                 "reason": FIXED_SPLIT_MISSING}
                continue
            value = float(statistics[name][0])
            conditions[f"{scope}_{name}"] = criterion(described, value, rule, value < (1 if rule == "< 1" else 0))
    conditions["B3"] = tests["B3"]
    outcomes = [entry["passes"] for entry in conditions.values()]
    # Not adopted and every condition holds: the label. A failed condition rules it out; otherwise conditions that
    # cannot be evaluated leave it undetermined (None).
    neutral = (False if adopted or False in outcomes else True if all(outcomes) else None)
    return {
        "path_A": {"holds": path_a, "tests": {name: tests[name] for name in ("A1", "A2", "A3", "A4")}},
        "path_B": {"holds": path_b, "tests": {name: tests[name] for name in ("B1", "B2", "B3")}},
        "guardrails": guardrails,
        "adopted": bool(adopted), "adopting_path": path,
        "holm_statistic": f"{statistic}, primary, 2018-2025",
        "p_value": bootstrap_p_value(full[statistic]),
        "decision_neutral": {"holds": neutral, "point_model": model, "conditions": conditions},
        "dQ_P_2018_2025": float(full["dQ_P"][0]),
    }


def evaluate(candidate, folder, context):
    """Every statistic and the rule's tests for one candidate run; integrity and provenance failures raise."""
    run = Run.load(folder, candidate)
    integrity = check_integrity(candidate, run, context.baseline)
    records = run.provenance()
    present = ["rolling", *(kind for kind, metrics in run.metrics.items() if metrics is not None)]
    deviations = check_provenance(f"Candidate {candidate}", {output: records[output] for output in present},
                                  context.inputs, present, context.baseline_commit)
    warnings = fixed_split_warnings(f"Candidate {candidate}", integrity["fixed_split_missing"], CANDIDATES[candidate])
    decisions, raw = decision_report(candidate, run, context)
    forecasts, forecast_raw = rolling_forecast_report(candidate, run, context)
    fixed, fixed_raw = fixed_split_report(candidate, run, context)
    crews, weak_rows = crew_report(run, context)
    rule = adoption(candidate, raw, forecast_raw, fixed_raw, context)
    rule["ridge_dP_2018_2025"] = decisions[PRIMARY.name][FULL]["policies"]["ridge"]["dP"]["value"]
    if rule["decision_neutral"]["holds"] is None:
        warnings.append(f"Candidate {candidate}'s decision-neutral label is undetermined: {FIXED_SPLIT_MISSING}")
    return {
        "status": "evaluated", "folder": str(run.folder), "registry": CANDIDATES[candidate].describe(),
        "provenance": {**records, "baseline_check": (run.summary.get("candidate") or {}).get("baseline_check")},
        "deviations": deviations, "warnings": warnings,
        "integrity": integrity, "composite_weights": composite_weights(candidate),
        "changed_families": {family: list(members) for family, members in changed_families(candidate).items()},
        "decision_statistics": decisions, "crews": crews, "diagnostic_4c": weak_rows,
        "forecasts": {"rolling": forecasts, "fixed_split": fixed}, "adoption": rule,
    }


def label(rule, rejected):
    if rule["adopted"]:
        return CONFIRMED if rejected else NOT_CONFIRMED
    holds = rule["decision_neutral"]["holds"]
    return NEUTRAL if holds else UNDETERMINED if holds is None else NOT_ADOPTED


# ----------------------------------------------------------------------------------------------- outputs

def plain(value):
    """A JSON-ready copy: numpy scalars as Python numbers, NaN and infinities as None."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def flat(prefix, block):
    """A described statistic as value, lower and upper columns."""
    interval = block.get("interval") or (None, None)
    return {prefix: block.get("value"), f"{prefix}_lo": interval[0], f"{prefix}_hi": interval[1]}


def policy_rows(candidate, entry):
    """candidates_policies.csv rows: one per setting, policy and period."""
    rows = []
    for setting, periods in entry["decision_statistics"].items():
        for period, block in periods.items():
            for policy, values in block["policies"].items():
                row = {"candidate": candidate, "setting": setting, "policy": policy, "period": period,
                       "storms": block["storms"]}
                for key in POLICY_STATISTICS:
                    row.update(flat(key, values[key]))
                loo = values["leave_one_out_dP"]
                row.update({"dP_drop_top3": values["dP_drop_top3"], "loo_dP_min": loo["min"],
                            "loo_dP_min_without": loo["min_without"], "loo_dP_max": loo["max"],
                            "loo_dP_max_without": loo["max_without"],
                            **{f"storm_{key}": value for key, value in values["storm_record"].items()}})
                crews = entry["crews"][period][policy] if setting == PRIMARY.name else {}
                row.update({key: crews.get(key) for key in CREW_COLUMNS})
                rows.append(row)
    return rows



def decision_row(candidate, entry, settings):
    """candidates_decisions.csv: every path and guardrail statistic, the flags, the decision and the label."""
    row = {"candidate": candidate, "status": entry["status"]}
    if entry["status"] != "evaluated":
        return {**row, "decision": entry["decision"], "label": entry["label"], "reason": entry.get("reason")}
    rule = entry["adoption"]
    composite = entry["decision_statistics"][PRIMARY.name]
    row.update({
        **flat("dQ_P_2018_2025", composite[FULL]["composite"]["dQ_P"]),
        **flat("dQ_Pw_2018_2025", composite[FULL]["composite"]["dQ_Pw"]),
        **flat("dQ_P_2023_2025", composite[UNSEEN]["composite"]["dQ_P"]),
        **flat("dQ_Pw_2023_2025", composite[UNSEEN]["composite"]["dQ_Pw"]),
        **flat("dQ_P_2018_2022", composite[SEEN]["composite"]["dQ_P"]),
        **flat("dQ_Pw_2018_2022", composite[SEEN]["composite"]["dQ_Pw"]),
    })
    for path in ("path_A", "path_B"):
        for name, test in rule[path]["tests"].items():
            row[f"{name}_value"], row[f"{name}_pass"] = test["value"], test["passes"]
        row[path] = rule[path]["holds"]
    guardrails = rule["guardrails"]
    for family in FAMILIES:
        entry_family = guardrails["G1"]["families"].get(family)
        row.update({f"G1_{family}_dP": None, f"G1_{family}_dP_lo": None, f"G1_{family}_dP_hi": None,
                    f"G1_{family}_pass": None} if entry_family is None else
                   {**flat(f"G1_{family}_dP", entry_family), f"G1_{family}_pass": entry_family["passes"]})
    row["G1"] = guardrails["G1"]["passes"]
    for setting in settings:
        if setting != PRIMARY.name:
            values = guardrails["G2"]["settings"][setting]
            row.update({**flat(f"G2_{setting}_dQ_P", values), f"G2_{setting}_pass": values["passes"]})
    row["G2"] = guardrails["G2"]["passes"]
    row.update({**flat("G3_mse_ratio_customers", guardrails["G3"]["mse_ratio_customers"]),
                **flat("G3_male_change", guardrails["G3"]["male_change"]), "G3": guardrails["G3"]["passes"]})
    row.update({"adopted": rule["adopted"], "adopting_path": rule["adopting_path"],
                "holm_statistic": rule["holm_statistic"], "p_value": rule["p_value"],
                **{f"holm_{key}": value for key, value in rule["holm"].items() if key != "p_value"}})
    for name, test in rule["decision_neutral"]["conditions"].items():
        row[f"neutral_{name}_value"], row[f"neutral_{name}_pass"] = test["value"], test["passes"]
    row.update({"decision_neutral": rule["decision_neutral"]["holds"],
                "ridge_dP_2018_2025": rule["ridge_dP_2018_2025"], "decision": entry["decision"],
                "label": entry["label"], "reason": None, "warnings": "; ".join(entry["warnings"]),
                "deviations": "; ".join(entry["deviations"])})
    return row


def write_table(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in plain(row).items()})


def county_table(path):
    rows = read_csv(path)
    needed = {"storm_id", "fips_code", "customers_served", "max_50kt_overlap_share", "max_overlapping_forecast_wind_kt"}
    if rows and needed - set(rows[0]):
        raise ValueError(f"{path} lacks the columns {sorted(needed - set(rows[0]))}")
    return keyed(rows, ("storm_id", "fips_code"), str(path))


def run(root=CANDIDATE_RESULTS, input_path=RESULTS / "county_storm.csv", output_dir=None, candidates=CANDIDATE_IDS,
        features_path=CANDIDATE_FEATURES):
    """Read the no-candidate run and each candidate run under ``root``, apply the adoption rule and write the
    report and its tables to ``output_dir`` (default ``root``).

    Every run's recorded input must be ``input_path`` and its recorded features ``features_path`` (by SHA-256).
    """
    root = Path(root)
    output_dir = Path(output_dir) if output_dir is not None else root
    if output_dir.resolve() == RESULTS.resolve():
        raise SystemExit("The candidate report never writes into storm_join/results itself; use "
                         f"{CANDIDATE_RESULTS}")
    folder = root / BASELINE
    if not folder.is_dir() or missing_files(folder):
        raise SystemExit(f"The no-candidate run in {folder} is missing or incomplete "
                         f"({', '.join(missing_files(folder)) if folder.is_dir() else 'no folder'}); run it first")
    report_provenance = provenance(input_path, features_path)
    inputs = {"input": str(input_path), "input_sha256": report_provenance["input_sha256"],
              "features": str(features_path), "features_sha256": report_provenance["features_sha256"]}
    baseline = Run.load(folder, BASELINE)
    baseline_check = check_baseline(baseline)
    baseline_records = baseline.provenance()
    present = ["rolling", *(kind for kind, metrics in baseline.metrics.items() if metrics is not None)]
    deviations = check_provenance("The no-candidate run", {output: baseline_records[output] for output in present},
                                  inputs, (), (baseline_records["rolling"] or {}).get("commit"))
    if inputs["features_sha256"] is None:
        deviations.append(f"The features file {features_path} does not exist, so the runs' features SHA-256 are not "
                          "checked")
    warnings = fixed_split_warnings("The no-candidate run", baseline_check["fixed_split_missing"], None)
    context = Context(baseline, county_table(input_path), inputs)
    entries = {}
    for candidate in candidates:
        path = root / candidate
        absent = missing_files(path) if path.is_dir() else None
        if absent is None or absent:
            entries[candidate] = {"status": MISSING, "folder": str(path), "decision": MISSING, "label": MISSING,
                                  "reason": "no folder" if absent is None else f"lacks {', '.join(absent)}"}
            continue
        entries[candidate] = evaluate(candidate, path, context)
    tests = holm({candidate: entries[candidate]["adoption"]["p_value"]
                  if candidate in entries and entries[candidate]["status"] == "evaluated" else None
                  for candidate in CANDIDATE_IDS})
    for candidate, entry in entries.items():
        if entry["status"] == "evaluated":
            rule = entry["adoption"]
            rule["holm"] = tests[candidate]
            entry["decision"] = ADOPT if rule["adopted"] else NOT_ADOPTED
            entry["label"] = label(rule, tests[candidate]["rejected"])
    outcomes = {candidate: {"adopted": entry["adoption"]["adopted"],
                            "dQ_P": entry["adoption"]["dQ_P_2018_2025"],
                            "ridge_dP": entry["adoption"]["ridge_dP_2018_2025"]}
                for candidate, entry in entries.items() if entry["status"] == "evaluated"}
    report = {
        "protocol": __doc__.split("\n\n", 1)[1].strip(),
        "plan": "storm_join/forecast_candidates_plan.json (rendered with its clarifications in "
                "forecast_candidates_plan.md)",
        "interpretations": list(INTERPRETATIONS),
        "root": str(root),
        "provenance": report_provenance,
        "inputs": {"baseline": str(folder), "county_storm": str(input_path),
                   "county_storm_sha256": inputs["input_sha256"], "features": inputs["features"],
                   "features_sha256": inputs["features_sha256"], "baseline_check": baseline_check,
                   "baseline_provenance": baseline_records},
        "warnings": warnings + [text for entry in entries.values() for text in entry.get("warnings", ())],
        "deviations": deviations + [text for entry in entries.values() for text in entry.get("deviations", ())],
        "settings": [vars(setting) for setting in all_settings()],
        "periods": {name: list(years) for name, years in PERIODS.items()},
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": SEED,
                      "storms": {setting: {period: len(context.samples[setting, period].keys) for period in PERIODS}
                                 for setting in context.settings},
                      "storm_order": {period: [key[1] for key in context.samples[PRIMARY.name, period].keys]
                                      for period in PERIODS},
                      "same_order_in_every_setting": all(
                          context.samples[setting, period].keys == context.samples[PRIMARY.name, period].keys
                          for setting in context.settings for period in PERIODS)},
        "drop_top3_storms": context.drop_top,
        "composite_weights": {"C1-C3": FEATURE_WEIGHTS, "C4-C5": POINT_WEIGHTS},
        "families": {family: list(members) for family, members in FAMILIES.items()},
        "labels": LABELS,
        "holm": {"alpha": HOLM_ALPHA, "tests": tests},
        "candidates": entries,
        "combination": combine(outcomes),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(plain(report), indent=1, allow_nan=False) + "\n")
    decisions = [decision_row(candidate, entries[candidate], context.settings) for candidate in candidates]
    # Evaluated rows carry every column, in order; a missing candidate's row fills only a few.
    fields = dict.fromkeys(field for row in sorted(decisions, key=lambda row: row["status"] != "evaluated")
                           for field in row)
    write_table(output_dir / "candidates_decisions.csv", decisions, fields)
    write_table(output_dir / "candidates_policies.csv",
                [row for candidate in candidates if entries[candidate]["status"] == "evaluated"
                 for row in policy_rows(candidate, entries[candidate])], POLICY_FIELDS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=CANDIDATE_RESULTS,
                        help="folder holding baseline/ and the candidate folders (default results/candidates)")
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv",
                        help="the county-storm table every run must have read; also read for diagnostic 4(c)")
    parser.add_argument("--features", type=Path, default=CANDIDATE_FEATURES,
                        help="the candidate features file the runs must have recorded (default "
                             "results/candidate_features.csv)")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: the --root folder")
    args = parser.parse_args()
    report = run(args.root, args.input, args.output_dir, features_path=args.features)
    for text in report["warnings"]:
        print(f"WARNING: {text}")
    for text in report["deviations"]:
        print(f"DEVIATION: {text}")
    for candidate, entry in report["candidates"].items():
        if entry["status"] != "evaluated":
            print(f"{candidate}: missing ({entry['reason']})")
            continue
        rule = entry["adoption"]
        composite = entry["decision_statistics"][PRIMARY.name][FULL]["composite"]
        paths = ", ".join(f"Path {path[-1]} {'holds' if rule[path]['holds'] else 'fails'}"
                          for path in ("path_A", "path_B"))
        guardrails = ", ".join(f"{name} {'passes' if test['passes'] else 'fails'}"
                               for name, test in rule["guardrails"].items())
        print(f"{candidate}: {entry['decision']} ({entry['label']}); {paths}; {guardrails}; dQ_P 2018-2025 "
              f"{composite['dQ_P']['value']:+.4f} (10th percentile {composite['dQ_P']['percentile_10']:+.4f}), "
              f"dQ_Pw {composite['dQ_Pw']['value']:+.4f}; p {rule['holm']['p_value']:.4f} (Holm rank "
              f"{rule['holm']['rank']}, threshold {rule['holm']['threshold']:.4f})")
    combination = report["combination"]
    print(f"Combination: feature policies {combination['feature_policies'] or 'unchanged'} "
          f"({combination['feature_rule']}); point forecast {combination['point_forecast']} "
          f"({combination['point_rule']}); fleets stay on {combination['fleet_sizing']}")


if __name__ == "__main__":
    main()
