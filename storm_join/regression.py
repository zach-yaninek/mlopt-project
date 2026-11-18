"""Fit and evaluate regularized outage forecasts on storm-held-out splits.

Run from the project root with `python -m storm_join.regression`. The models
predict the fraction of a county's customers out at the storm's excess peak:
the peak over the outcome window minus the county's pre-storm baseline,
divided by its customers served. A forecast in customers multiplies that
fraction by customers served. Every storm receives equal total weight when
fitting scales and coefficients and when measuring forecast error.

The models use the adopted forecast design by default: the pre-registered
evaluation (forecast_candidates_plan.json) adopted candidate C3, so Ridge,
Lasso and Elastic Net append its linear extras, pw_sq and ha_q90, read from
storm_join/results/candidate_features.csv (ADOPTED_CANDIDATE below). Such a
run records the design and its provenance (the commit and the SHA-256 of the
input table and the features file). A features file whose sidecar
(candidate_features.json, written by `python -m storm_join.candidate_features`)
records another input table, or another features file, is refused before any
work. ``--original`` runs the pre-adoption 11-feature design, which needs an
--output-dir outside storm_join/results: storm_join/results and its folders
hold the adopted design's outputs.

Pass ``--candidate C1`` (C1-C5) to run a pre-registered forecast candidate:
C1-C3 append candidate columns to the original 11-feature linear design, and
C4-C5 report a log1p Ridge beside the original models. Candidate runs write
under storm_join/results/candidates/<ID>/, never into storm_join/results
itself. The evaluation's no-candidate run is the original design, written to
storm_join/results/candidates/baseline (--original --output-dir). Candidate
runs, and no-candidate runs under results/candidates, record the commit and the
SHA-256 of the input table and the features file.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge


RESULTS = Path(__file__).resolve().parent / "results"
CANDIDATE_RESULTS = RESULTS / "candidates"
BASELINE_RESULTS = CANDIDATE_RESULTS / "baseline"
# The saved censored-label sensitivity run (STORM_JOIN_EXCLUDE_CENSORED=1, primary setting), which notebook 04 reads.
SENSITIVITY_RESULTS = RESULTS / "sensitivity_censored"
# The fleet-sizing variants of the rolling evaluation and their report (fleet_sizing_plan.md, written by
# `python -m storm_join.fleet_sizing`). Only variant runs write there, and the main pipeline never reads them.
FLEET_SIZING_RESULTS = RESULTS / "fleet_sizing"
CANDIDATE_FEATURES = RESULTS / "candidate_features.csv"
FEATURE_NAMES = (
    "log_customers_served",
    "log_land_area_km2",
    "max_34kt_overlap_share",
    "max_50kt_overlap_share",
    "first_34kt_overlap_hours",
    "max_overlapping_forecast_wind_kt",
    "available_34kt_forecast_steps",
    "log_fcst_closest_approach_km",
    "fcst_closest_approach_hours",
    "fcst_vmax_at_closest_approach_kt",
    "fcst_forward_speed_kmh",
)
TARGET = "peak_excess_customers_out"
EXPOSURE = "customers_served"
SPLIT_YEARS = {
    "train": range(2015, 2021),
    "validation": range(2021, 2023),
    "test": range(2023, 2026),
}
ALPHAS = (0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
MODELS = {
    "ridge": (Ridge, ({},)),
    "lasso": (Lasso, ({},)),
    "elastic_net": (ElasticNet, tuple({"l1_ratio": ratio} for ratio in (0.1, 0.25, 0.5, 0.75, 0.9))),
}
# Export STORM_JOIN_EXCLUDE_CENSORED=1 before running a model command to fit without lower-bound (censored)
# peaks, as a sensitivity check. Scored rows keep them; outputs then need their own --output-dir.
EXCLUDE_CENSORED = os.environ.get("STORM_JOIN_EXCLUDE_CENSORED", "") == "1"
EXCLUSIONS = (
    "at_or_after_conus_landfall",
    "overlapping_outage_window",
    "untracked_county",
    "feed_gap",
    "censored_peak",
    "unknown_outcome",
    "no_clean_baseline",
    "missing_customers",
)
# Pre-registered candidate columns, read from candidate_features.csv by attach_candidate_features.
CANDIDATE_COLUMNS = ("pw_peak_kt", "ha_q90_frac")
LOG1P_ALPHA = 0.001
HA_Q90_OFFSET = 1e-4


def _candidate_value(row, column):
    try:
        return row[column]
    except KeyError:
        raise ValueError(f"Row {row.get('storm_id')} {row.get('fips_code')} has no {column}; attach "
                         "candidate_features.csv with attach_candidate_features first") from None


def _pw_peak_kt(row):
    """Parametric peak county wind (kt). It is never filled: a missing or non-finite value raises."""
    raw = _candidate_value(row, "pw_peak_kt")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = np.nan
    if not np.isfinite(value):
        raise ValueError(f"pw_peak_kt is missing or non-finite ({raw!r}) for {row['storm_id']} {row['fips_code']}")
    return value


def _ha_q90(row):
    """x_ha_q90 = log10(min(Q90, 1) + 1e-4), or NaN where Q90 is missing so the fit-time fill applies."""
    raw = _candidate_value(row, "ha_q90_frac")
    if raw is None or str(raw).strip() == "":
        return np.nan
    value = float(raw)
    if not np.isfinite(value):
        return np.nan
    if value < 0:
        raise ValueError(f"Negative ha_q90_frac {raw!r} for {row['storm_id']} {row['fips_code']}")
    return float(np.log10(min(value, 1.0) + HA_Q90_OFFSET))


# Candidate columns appended after the 11 base features, as functions of a row with candidate features attached.
EXTRA_TRANSFORMS = {
    "pw_sq": lambda row: max(_pw_peak_kt(row) - 34.0, 0.0) ** 2 / 100.0,
    "pw": _pw_peak_kt,
    "ha_q90": _ha_q90,
}
# Extras whose missing values take the storm-weighted median over the fitting rows of the model being fitted.
FILLED_EXTRAS = ("ha_q90",)


@dataclass(frozen=True)
class Candidate:
    """One pre-registered forecast candidate (forecast_candidates_plan.json).

    ``linear`` extras feed Ridge, Lasso and Elastic Net, the Ridge behind the rolling 'ridge' policy and the
    linear quantile regression; ``neighbor`` extras feed kNN, CART, the random forest and the joint scenarios.
    ``point`` is the model behind the rolling 'ridge' slot: "ridge" (Ridge on the linear design) or "log1p"
    (Log1pRidge on the base columns plus ``point_extras``). Fleets always come from the 11-feature base Ridge.
    """

    id: str
    linear: tuple
    neighbor: tuple
    point: str
    point_extras: tuple = ()

    @property
    def point_design(self):
        """Extras of the model behind the rolling 'ridge' slot."""
        return self.linear if self.point == "ridge" else self.point_extras

    @property
    def extras(self):
        """Every extra the candidate uses, in first-use order."""
        return tuple(dict.fromkeys((*self.linear, *self.neighbor, *self.point_design)))

    def describe(self):
        return {"id": self.id, "linear_extras": list(self.linear), "neighbor_extras": list(self.neighbor),
                "point_model": self.point, "point_extras": list(self.point_design),
                **({"log1p_alpha": LOG1P_ALPHA} if self.point == "log1p" else {})}


CANDIDATES = {
    "C1": Candidate("C1", ("pw_sq",), ("pw",), "ridge"),
    "C2": Candidate("C2", ("ha_q90",), ("ha_q90",), "ridge"),
    "C3": Candidate("C3", ("pw_sq", "ha_q90"), ("pw", "ha_q90"), "ridge"),
    "C4": Candidate("C4", (), (), "log1p"),
    "C5": Candidate("C5", (), (), "log1p", ("ha_q90",)),
}

# The adopted forecast design, the one place that defines it. The pre-registered evaluation adopted C3 (PW + HX) by
# Path A with the label 'adopted, not confirmed' (its p-value does not survive Holm at 0.05 across the five
# candidates), and the combination rule chose C3 for the feature policies and the point forecast; no log1p candidate
# was adopted (storm_join/results/candidates/report.json, 'candidates' and 'combination'). Main runs use its linear and
# neighbor designs for every forecast; ``design="original"`` (--original) runs the pre-adoption 11-feature design.
# Adoption never changes fleet sizing: the 11-feature base Ridge remains the problem definition. The main pipeline
# never reads results/candidates; the label and source below are recorded in every main output's 'design' block.
ADOPTED_CANDIDATE = "C3"
ADOPTION_LABEL = "adopted, not confirmed"
ADOPTION_SOURCE = ("storm_join/results/candidates/report.json: the pre-registered evaluation of "
                   "storm_join/forecast_candidates_plan.json adopted C3 by Path A, not confirmed by Holm at 0.05, "
                   "and its combination chose C3 for the feature policies and the point forecast")
ADOPTED, ORIGINAL = "adopted", "original"
DESIGNS = (ADOPTED, ORIGINAL)


def candidate_entry(candidate):
    """The registry entry for a candidate ID (or entry); None for the no-candidate baseline."""
    if candidate is None or isinstance(candidate, Candidate):
        return candidate
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate!r}; choose from {list(CANDIDATES)}")
    return CANDIDATES[candidate]


def resolve_design(design=None, candidate=None):
    """A run's forecast design, 'adopted' or 'original'.

    Without a candidate, None means the adopted design. A candidate (C1-C5) is defined relative to the original
    11-feature design, so a candidate run is 'original', and asking for 'adopted' with a candidate is an error.
    """
    entry = candidate_entry(candidate)
    if design is None:
        return ADOPTED if entry is None else ORIGINAL
    if design not in DESIGNS:
        raise ValueError(f"Unknown design {design!r}; choose from {list(DESIGNS)}")
    if entry is not None and design == ADOPTED:
        raise ValueError(f"Candidate {entry.id} is defined relative to the original design, not the adopted one")
    return design


def forecast_entry(candidate=None, design=None):
    """The registry entry whose extras a run's forecasts use: the candidate's in a candidate run, the adopted
    candidate's (ADOPTED_CANDIDATE) in a main run, and None for the original 11-feature design."""
    entry = candidate_entry(candidate)
    return CANDIDATES[ADOPTED_CANDIDATE] if resolve_design(design, entry) == ADOPTED else entry


def adopted_design_record(**details):
    """The 'design' block of a main run's outputs: the adopted candidate, its label, extras and fill rule, that
    fleets come from the 11-feature base Ridge, and the run's own ``details`` (its feature names and fills)."""
    entry = CANDIDATES[ADOPTED_CANDIDATE]
    return {
        "name": ADOPTED, "candidate": entry.id, "label": ADOPTION_LABEL, "source": ADOPTION_SOURCE,
        "linear_extras": list(entry.linear), "neighbor_extras": list(entry.neighbor), "point_model": entry.point,
        "point_extras": list(entry.point_design),
        "linear_models": "Ridge, Lasso and Elastic Net in regression.py, the Ridge behind the rolling 'ridge' plan, "
                         "the linear quantile regression behind 'quantile', and the backtest's Ridge point forecast",
        "neighbor_models": "kNN, CART and the random forest (neighbor_prediction.py, the rolling knn, tree and rf "
                           "plans, the backtest's neighbor plans) and the joint storm scenarios behind "
                           "storm_scenarios, cvar_80, cvar_90, cvar_95 and robust",
        "fill_rule": "pw_peak_kt is never filled; a missing ha_q90_frac takes the storm-weighted median of x_ha_q90 "
                     "over the fitting rows of the model being fitted (values and counts under 'fills')",
        "fleets": "every fleet is sized by the 11-feature base Ridge, the problem definition; adoption never changes "
                  "fleet sizing, the fixed-split backtest's 25-crew budget, or the unconditional, size_only, "
                  "practitioner and oracle policies",
        "original_design": "pass --original (design='original') for the pre-adoption 11-feature design",
        **details,
    }


def features_sidecar(path):
    """Where candidate_features.py records what a features file was built from: next to it, same stem, .json."""
    return Path(path).with_suffix(".json")


def check_candidate_features(input_path, features_path):
    """Refuse a candidate features file that is stale for the table ``input_path``.

    candidate_features.py writes a sidecar next to its output (features_sidecar) with the SHA-256 of the
    county_storm.csv it read and of the features file it wrote. When the sidecar exists, both must match the files
    given here: otherwise the features were built from another table, or the file changed after it was built, and
    the run stops before any work. A features file without a sidecar (a synthetic table) is not checked. Returns
    the sidecar's record, or None without one.
    """
    features = Path(features_path)
    sidecar = features_sidecar(features)
    if not sidecar.is_file() or not features.is_file():
        return None
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except ValueError:
        record = None
    record = record if isinstance(record, dict) else {}
    table, written = sha256(input_path), sha256(features)
    problems = []
    if record.get("input_sha256") != table:
        problems.append(f"it was built from a table with SHA-256 {record.get('input_sha256')}, but {input_path} has "
                        f"SHA-256 {table}")
    if record.get("features_sha256") != written:
        problems.append(f"the file changed after it was built (SHA-256 {written}, recorded "
                        f"{record.get('features_sha256')})")
    if problems:
        command = "python -m storm_join.candidate_features"
        if Path(input_path).resolve() != (RESULTS / "county_storm.csv").resolve():
            command += f" --input {input_path}"
        if features.resolve() != CANDIDATE_FEATURES.resolve():
            command += f" --output {features}"
        raise ValueError(f"Stale candidate features {features} (sidecar {sidecar}): {'; '.join(problems)}. Rerun "
                         f"`{command}` to rebuild them from this table")
    return record


def read_table(input_path, features_path=None):
    """The rows of a county-storm table. With ``features_path``, each row also carries that file's candidate feature
    columns, once check_candidate_features has confirmed the file was built from this table."""
    if features_path is not None:
        check_candidate_features(input_path, features_path)
    with Path(input_path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    return rows if features_path is None else attach_candidate_features(rows, features_path)


def attach_candidate_features(rows, path=CANDIDATE_FEATURES):
    """Return copies of ``rows`` carrying the candidate feature columns of ``path``.

    The (storm_id, fips_code) keys of the rows and of the file must match one to one. Read a table with
    read_table, which also checks the file's sidecar against the table.
    """
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = {"storm_id", "fips_code", *CANDIDATE_COLUMNS} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks the columns {sorted(missing)}")
        extra_columns = [name for name in reader.fieldnames if name not in ("storm_id", "fips_code")]
        table = {}
        for record in reader:
            key = (record["storm_id"], record["fips_code"])
            if key in table:
                raise ValueError(f"Duplicate candidate feature key {key} in {path}")
            table[key] = {name: record[name] for name in extra_columns}
    keys = [(row["storm_id"], row["fips_code"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate county-storm keys in the rows given candidate features")
    unmatched, unused = set(keys) - table.keys(), table.keys() - set(keys)
    if unmatched or unused:
        raise ValueError(f"Candidate feature keys must match the table one to one: {len(unmatched)} rows have no "
                         f"candidate features and {len(unused)} feature rows match no table row, e.g. "
                         f"{sorted(unmatched)[:3]} {sorted(unused)[:3]}")
    clashes = [name for name in extra_columns if rows and name in rows[0]]
    if clashes:
        raise ValueError(f"The rows already hold candidate columns {clashes}")
    return [{**row, **table[key]} for row, key in zip(rows, keys)]


def weighted_median(values, weights):
    """The lower weighted median: the smallest value whose cumulative weight reaches half the total."""
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


@dataclass(frozen=True)
class Design:
    """Model inputs: the 11 base columns, then candidate extras from EXTRA_TRANSFORMS.

    ``fills`` pairs each fillable extra with its fill, the storm-weighted median of that column over the fitting
    rows of the model being fitted; validation, query and test rows take the same fill. Build one with
    ``Design.fit(fitting_rows, extras)``. The default instance is the 11-column base design.
    """

    extras: tuple = ()
    fills: tuple = ()

    @classmethod
    def fit(cls, rows, extras=()):
        """Fix the fills of every fillable extra on the fitting rows."""
        extras = tuple(extras)
        if len(set(extras)) != len(extras) or any(name not in EXTRA_TRANSFORMS for name in extras):
            raise ValueError(f"Unknown or repeated candidate extras {extras}; choose from {list(EXTRA_TRANSFORMS)}")
        fills = []
        for name in extras:
            if name not in FILLED_EXTRAS:
                continue
            values = np.array([EXTRA_TRANSFORMS[name](row) for row in rows], dtype=float)
            known = np.isfinite(values)
            if not known.any():
                raise ValueError(f"No fitting row has a value for {name}, so there is no fill")
            weights = storm_weights([row["storm_id"] for row in rows])
            fills.append((name, weighted_median(values[known], weights[known])))
        return cls(extras, tuple(fills))

    @property
    def feature_names(self):
        return (*FEATURE_NAMES, *self.extras)

    def missing(self, rows):
        """How many of ``rows`` take each fillable extra's fill."""
        return {name: int(sum(not np.isfinite(EXTRA_TRANSFORMS[name](row)) for row in rows)) for name, _ in self.fills}

    def matrix(self, rows):
        """The feature matrix of ``rows``, with missing fillable extras filled from the fitting rows."""
        features = np.asarray([features_for(row, self.extras) for row in rows], dtype=float)
        features = features.reshape(len(rows), len(self.feature_names))
        for name, value in self.fills:
            column = features[:, len(FEATURE_NAMES) + self.extras.index(name)]
            column[~np.isfinite(column)] = value
        return features


@dataclass(frozen=True)
class LinearForecast:
    """A regularized equation whose predictions and coefficients use target units."""

    target_mean: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    fitting_target_scale: float
    coefficients: np.ndarray

    def predict(self, features):
        standardized = (features - self.feature_mean) / self.feature_scale
        return np.maximum(0, self.target_mean + standardized @ self.coefficients)

    def equation(self, feature_names):
        """Report coefficients in both standardized and input-feature units."""
        input_coefficients = self.coefficients / self.feature_scale
        return {
            "standardized_intercept": self.target_mean,
            "input_unit_intercept": float(self.target_mean - self.feature_mean @ input_coefficients),
            "fitting_target_scale": self.fitting_target_scale,
            "features": {
                name: {
                    "fit_mean": float(mean),
                    "fit_scale": float(scale),
                    "standardized_coefficient": float(coefficient),
                    "input_unit_coefficient": float(input_coefficient),
                }
                for name, mean, scale, coefficient, input_coefficient in zip(
                    feature_names, self.feature_mean, self.feature_scale, self.coefficients, input_coefficients
                )
            },
        }


def storm_weights(storm_ids):
    """Return row weights that sum to one and divide evenly across storms."""
    counts = Counter(storm_ids)
    return np.array([1 / (len(counts) * counts[storm]) for storm in storm_ids])


def standardization(features, weights):
    """Storm-weighted feature means and SDs; a constant column keeps its value as the mean and gets unit scale."""
    feature_mean = weights @ features
    constant = np.ptp(features, axis=0) == 0
    feature_mean[constant] = features[0, constant]
    scale = np.sqrt(weights @ (features - feature_mean)**2)
    scale[scale == 0] = 1.0
    return feature_mean, scale


def prepare_fit(features, target, weights):
    """Fit weighted feature and response scales, returning a common fit function."""
    feature_mean, scale = standardization(features, weights)
    design = (features - feature_mean) / scale
    target_mean = float(weights @ target)
    target_scale = float(np.sqrt(weights @ (target - target_mean)**2)) or 1.0
    standardized_target = (target - target_mean) / target_scale

    def fit(name, parameters):
        estimator_type, _ = MODELS[name]
        settings = {} if name == "ridge" else {
            "max_iter": 200_000, "tol": 1e-6, "selection": "random", "random_state": 0
        }
        estimator = estimator_type(fit_intercept=False, **settings, **parameters)
        estimator.fit(design, standardized_target, sample_weight=weights)
        return LinearForecast(target_mean, feature_mean, scale, target_scale, estimator.coef_ * target_scale)

    return fit


@dataclass(frozen=True)
class Log1pRidge:
    """Ridge on log(1 + excess customers out) with a smearing back-transform (candidate C4; C5 adds x_ha_q90).

    Features are standardized as ``prepare_fit`` does and the target t = ln(1 + e) by its storm-weighted mean
    and SD; Ridge(alpha, no intercept) is fitted with the storm weights. For linear index eta and fitting
    residuals r_j, a county with n customers served gets e_hat = sum_j w_j min(max(exp(eta + r_j) - 1, 0), n)
    customers out, so every forecast lies in [0, n]. The alpha is fixed at 0.001, with no selection.
    """

    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: float
    target_scale: float
    coefficients: np.ndarray
    residuals: np.ndarray
    weights: np.ndarray
    alpha: float = LOG1P_ALPHA

    @classmethod
    def fit(cls, features, excess, weights, alpha=LOG1P_ALPHA):
        """Fit on capped excess customers out with storm weights that sum to one."""
        features, weights = np.asarray(features, dtype=float), np.asarray(weights, dtype=float)
        target = np.log1p(np.asarray(excess, dtype=float))
        feature_mean, scale = standardization(features, weights)
        design = (features - feature_mean) / scale
        target_mean = float(weights @ target)
        target_scale = float(np.sqrt(weights @ (target - target_mean)**2)) or 1.0
        estimator = Ridge(alpha=alpha, fit_intercept=False)
        estimator.fit(design, (target - target_mean) / target_scale, sample_weight=weights)
        coefficients = estimator.coef_ * target_scale
        residuals = target - (target_mean + design @ coefficients)
        return cls(feature_mean, scale, target_mean, target_scale, coefficients, residuals, weights, alpha)

    def index(self, features):
        """The linear index eta on the log1p scale."""
        return self.target_mean + ((np.asarray(features, dtype=float) - self.feature_mean) / self.feature_scale) \
            @ self.coefficients

    def predict_excess(self, features, customers):
        """The smearing mean of excess customers out, each term capped at the county's customers served."""
        customers = np.asarray(customers, dtype=float)
        terms = np.expm1(self.index(features)[:, None] + self.residuals[None, :])
        return np.minimum(np.maximum(terms, 0.0), customers[:, None]) @ self.weights

    def predict_fraction(self, features, customers):
        """Forecast fractions of customers served, in [0, 1]."""
        return self.predict_excess(features, customers) / np.asarray(customers, dtype=float)

    def equation(self, feature_names):
        """Standardized coefficients and scales on the log1p scale."""
        return {
            "alpha": self.alpha,
            "target": "ln(1 + capped excess customers out)",
            "target_mean": self.target_mean,
            "target_scale": self.target_scale,
            "residual_sd": float(np.sqrt(self.weights @ self.residuals**2)),
            "features": {
                name: {"fit_mean": float(mean), "fit_scale": float(scale), "standardized_coefficient": float(value)}
                for name, mean, scale, value in zip(feature_names, self.feature_mean, self.feature_scale,
                                                    self.coefficients)
            },
        }


def errors(actual, predicted, weights):
    """Calculate weighted errors in the units of the inputs."""
    residual = predicted - actual
    return {
        "rmse": float(np.sqrt(weights @ residual**2)),
        "mae": float(weights @ np.abs(residual)),
        "bias": float(weights @ residual),
    }


def evaluate(rows, target, predictions):
    """Report overall storm-balanced errors and each storm's row-level errors."""
    storm_ids = [row["storm_id"] for row in rows]
    weights = storm_weights(storm_ids)
    storm_indices = {}
    for index, storm in enumerate(storm_ids):
        storm_indices.setdefault(storm, []).append(index)
    per_storm = []
    for storm, indices in sorted(storm_indices.items()):
        uniform = np.full(len(indices), 1 / len(indices))
        per_storm.append({
            "storm_id": storm,
            "rows": len(indices),
            **{name: errors(target[indices], predicted[indices], uniform) for name, predicted in predictions.items()},
        })
    return {
        "storm_balanced": {name: errors(target, predicted, weights) for name, predicted in predictions.items()},
        "per_storm": per_storm,
    }


def evaluate_scales(rows, customers, exposure, fraction_predictions):
    """Score customer-scale forecasts at the top level and fractions under "fraction"."""
    report = evaluate(rows, customers, {name: values * exposure for name, values in fraction_predictions.items()})
    report["fraction"] = evaluate(rows, fraction_out(customers, exposure), fraction_predictions)
    return report


def features_for(row, extras=()):
    """Use forecast-time features and county attributes that predate every split.

    ``extras`` names candidate columns from EXTRA_TRANSFORMS, appended after the 11 base columns; a missing
    fillable extra comes back as NaN for ``Design.matrix`` to fill.
    """
    base = (
        np.log1p(float(row[EXPOSURE])),
        np.log1p(float(row["land_area_km2"])),
        float(row["max_34kt_overlap_share"]),
        float(row["max_50kt_overlap_share"]),
        float(row["first_34kt_overlap_hours"]),
        float(row["max_overlapping_forecast_wind_kt"]),
        float(row["available_34kt_forecast_steps"]),
        np.log1p(float(row["fcst_closest_approach_km"])),
        float(row["fcst_closest_approach_hours"]),
        float(row["fcst_vmax_at_closest_approach_kt"]),
        float(row["fcst_forward_speed_kmh"]),
    )
    if not extras:
        return base
    return base + tuple(EXTRA_TRANSFORMS[name](row) for name in extras)


def _positive(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(number) and number > 0


def exclusion_reason(row):
    """Assign one auditable reason to each excluded row in declared priority order."""
    flags = {name: row[name] for name in ("issue_at_or_after_conus_landfall", "overlapping_outage_window", "county_tracked")}
    if any(value not in ("0", "1") for value in flags.values()):
        raise ValueError(f"Expected binary landfall, overlap, and tracking flags, got {flags}")
    checks = (
        flags["issue_at_or_after_conus_landfall"] == "1",
        flags["overlapping_outage_window"] == "1",
        flags["county_tracked"] == "0",
        bool(row["feed_gap"]),
        EXCLUDE_CENSORED and row.get("peak_censored") == "1",
        not row["peak_customers_out"],
        not row["background_peak_customers_out"],
        not _positive(row[EXPOSURE]),
    )
    return next((reason for reason, excluded in zip(EXCLUSIONS, checks) if excluded), None)


def candidate_output_dir(candidate=None):
    """Where the pre-registered runs write: results/candidates/<ID>, or results/candidates/baseline."""
    entry = candidate_entry(candidate)
    return BASELINE_RESULTS if entry is None else CANDIDATE_RESULTS / entry.id


def _within(path, folder):
    return path == folder or folder in path.parents


def guard_output_dir(output_dir, candidate=None, design=None, fleet_variant=False):
    """Refuse runs that would overwrite the main results in storm_join/results, or mix runs of another design in.

    A censored-label sensitivity run, and any candidate run, needs its own --output-dir. A candidate run that
    writes inside storm_join/results must use results/candidates/<ID>, and a no-candidate run inside
    results/candidates must use results/candidates/baseline with the original design, the pre-registered
    evaluation's baseline. Everywhere else, storm_join/results and every folder in it (sensitivity_censored,
    leave_out and any other) hold the adopted design's outputs, so an original-design run writes outside
    storm_join/results or into results/candidates/baseline, nowhere else. results/sensitivity_censored holds the
    censored-label sensitivity run, so only a run with STORM_JOIN_EXCLUDE_CENSORED=1 writes there: without the switch
    (the prefix forgotten) a run would silently replace it with an ordinary fit. results/fleet_sizing holds the
    fleet-sizing variants of the rolling evaluation and their report (fleet_sizing_plan.md): a run that sizes fleets
    another way (``fleet_variant``) writes there or outside storm_join/results, and no other run writes there.
    """
    output, results = Path(output_dir).resolve(), RESULTS.resolve()
    if EXCLUDE_CENSORED and output == results:
        raise SystemExit("STORM_JOIN_EXCLUDE_CENSORED=1 is a sensitivity check; pass --output-dir so it does not "
                         "overwrite the main results in storm_join/results")
    entry = candidate_entry(candidate)
    design = resolve_design(design, entry)
    expected = candidate_output_dir(entry).resolve()
    if entry is not None and output == results:
        raise SystemExit(f"Candidate {entry.id} never writes into storm_join/results itself; pass --output-dir "
                         f"{expected}")
    if (entry is not None and _within(output, results)) or _within(output, CANDIDATE_RESULTS.resolve()):
        if not _within(output, expected):
            raise SystemExit(f"{'Candidate ' + entry.id if entry else 'A no-candidate run'} inside storm_join/results "
                             f"writes to {expected}, not {output}")
        if entry is None and design != ORIGINAL:
            raise SystemExit(f"The no-candidate run under {CANDIDATE_RESULTS} is the pre-registered baseline, which "
                             "uses the original 11-feature design: pass --original")
    elif entry is None and design == ORIGINAL and _within(output, results):
        raise SystemExit(f"storm_join/results and every folder in it hold the adopted design's outputs, so the original "
                         f"design never writes to {output}; pass an --output-dir outside storm_join/results, or "
                         f"{BASELINE_RESULTS} for the pre-registered evaluation's baseline")
    if not EXCLUDE_CENSORED and _within(output, SENSITIVITY_RESULTS.resolve()):
        raise SystemExit(f"{SENSITIVITY_RESULTS} holds the censored-label sensitivity run, fitted without the "
                         "lower-bound labels; set STORM_JOIN_EXCLUDE_CENSORED=1 for that command, or pass another "
                         "--output-dir")
    fleet_sizing = FLEET_SIZING_RESULTS.resolve()
    if fleet_variant and _within(output, results) and not _within(output, fleet_sizing):
        raise SystemExit(f"A fleet-sizing variant writes inside {FLEET_SIZING_RESULTS} or outside storm_join/results, "
                         f"never to {output}; pass such an --output-dir (python -m storm_join.fleet_sizing runs the "
                         "pre-registered variants)")
    if not fleet_variant and _within(output, fleet_sizing):
        raise SystemExit(f"{FLEET_SIZING_RESULTS} holds the fleet-sizing variants of the rolling evaluation "
                         "(fleet_sizing_plan.md), which only a variant run (--fleet-forecast adopted or --fleet-scale "
                         f"other than 1) writes; pass another --output-dir, not {output}")


def guard_outside_candidates(path, command):
    """Refuse ``path`` inside results/candidates for ``command``, which takes no part in the pre-registered evaluation.

    results/candidates holds that evaluation's frozen runs. Only regression, neighbor_prediction and
    rolling_evaluation write there, into its baseline and candidate folders (guard_output_dir); every other command
    refuses the whole folder before any work.
    """
    if _within(Path(path).resolve(), CANDIDATE_RESULTS.resolve()):
        raise SystemExit(f"{command} never writes inside {CANDIDATE_RESULTS}, which holds the pre-registered "
                         "evaluation's runs (only regression, neighbor_prediction and rolling_evaluation write there); "
                         f"pass a folder outside it, not {path}")


def load_splits(input_path, features_path=None):
    """Load county–storm rows and audit all filters without changing the source.

    With ``features_path``, every row first gets the candidate feature columns of that file, whose keys must
    match the whole input table one to one and whose sidecar, if any, must name this table (read_table).
    """
    year_to_split = {year: split for split, years in SPLIT_YEARS.items() for year in years}
    eligible = {split: [] for split in SPLIT_YEARS}
    audit = {
        split: {"years": [years.start, years.stop - 1], "input_rows": 0, "excluded_rows": dict.fromkeys(EXCLUSIONS, 0)}
        for split, years in SPLIT_YEARS.items()
    }
    input_storms = {split: set() for split in SPLIT_YEARS}
    storm_seasons = {}
    seen_keys = set()
    rows_outside_period = 0
    rows = read_table(input_path, features_path)
    for row in rows:
        storm, year = row["storm_id"], int(row["season"])
        key = (storm, row["fips_code"])
        if key in seen_keys or storm_seasons.setdefault(storm, year) != year:
            raise ValueError(f"Duplicate county–storm key or inconsistent storm season for {key}")
        seen_keys.add(key)
        split = year_to_split.get(year)
        if split is None:
            rows_outside_period += 1
            continue
        input_storms[split].add(storm)
        audit[split]["input_rows"] += 1
        reason = exclusion_reason(row)
        if reason == "censored_peak" and split == "test":
            reason = None  # the sensitivity switch drops censored labels from fitting, never from scoring
        if reason is None:
            eligible[split].append(row)
        else:
            audit[split]["excluded_rows"][reason] += 1

    for split, rows in eligible.items():
        if not rows:
            raise ValueError(f"No eligible rows in the {split} split")
        audit[split].update({
            "input_storms": len(input_storms[split]),
            "included_rows": len(rows),
            "included_storms": len({row["storm_id"] for row in rows}),
        })
    return eligible, audit, rows_outside_period


def capped_excess(row):
    """Excess peak customers out, capped at customers served: the label every model and policy is scored on.

    EAGLE-I counts occasionally exceed a county's customers where utility reports overlap, so the
    fraction target is capped at one and the count it implies is capped at customers served.
    """
    return min(int(row[TARGET]), int(float(row[EXPOSURE])))


def modeling_arrays(rows, design=None):
    """Extract the numerical design, excess peak customers out capped at customers served, and storm weights.

    ``design`` (a fitted Design) appends candidate extras, filled as its fitting rows fixed; the default is the
    11 base columns. Only the base columns must be nonnegative: x_ha_q90 is a negative log10.
    """
    features = (Design() if design is None else design).matrix(rows)
    target = np.asarray([capped_excess(row) for row in rows], dtype=float)
    base = features[:, :len(FEATURE_NAMES)]
    if not np.all(np.isfinite(features)) or np.any(base < 0) or np.any(target < 0):
        raise ValueError("Unexpected missing, non-finite, or negative modeling values")
    return features, target, storm_weights([row["storm_id"] for row in rows])


def exposure_array(rows):
    """Return customers served for each row."""
    exposure = np.asarray([float(row[EXPOSURE]) for row in rows], dtype=float)
    if not np.all(np.isfinite(exposure)) or np.any(exposure <= 0):
        raise ValueError("Customers served must be positive and finite")
    return exposure


def fraction_out(customers, exposure):
    """Convert customers out to a fraction of customers served, capped at one."""
    return np.clip(customers / exposure, 0, 1)


def predict_models(models, features):
    """Predict fractions from each fitted equation and the shared weighted training mean."""
    reference = next(iter(models.values()))
    return {
        **{name: np.minimum(model.predict(features), 1) for name, model in models.items()},
        "intercept_only": np.full(len(features), min(reference.target_mean, 1.0)),
    }


def prediction_rows(split, rows, actual, exposure, fraction_predictions):
    """Write each forecast and the benchmark in customers and as a fraction of customers served."""
    for index, (row, observed, served) in enumerate(zip(rows, actual, exposure)):
        yield {
            "split": split,
            "storm_id": row["storm_id"],
            "season": row["season"],
            "fips_code": row["fips_code"],
            "county": row["county"],
            "decision_issued_utc": row["decision_issued_utc"],
            "reported_intervals": row["reported_intervals"],
            "expected_intervals": row["expected_intervals"],
            "customers_served": int(served),
            "actual_excess_customers_out": int(observed),
            "actual_fraction_out": float(min(observed / served, 1)),
            **{
                field: value
                for name, predicted in fraction_predictions.items()
                for field, value in (
                    (f"{name}_predicted_fraction_out", float(predicted[index])),
                    (f"{name}_predicted_excess_customers_out", float(predicted[index] * served)),
                )
            },
        }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(input_path, features_path=None, features_read=False):
    """The commit, tracked storm_join files changed since it, and the SHA-256 of the input table and features.

    ``features_read`` says whether the run read ``features_path``. A run that does not read it still records its
    hash (None when the file does not exist), so every run of the evaluation names the inputs it belongs to.
    """
    root = Path(__file__).resolve().parent.parent

    def git(*arguments):
        try:
            return subprocess.run(["git", "--no-optional-locks", *arguments], cwd=root, capture_output=True,
                                  text=True, check=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    changed = git("diff", "--name-only", "HEAD", "--", "storm_join")
    features = None if features_path is None else Path(features_path)
    return {
        "commit": git("rev-parse", "HEAD"),
        "storm_join_files_changed_since_commit": None if changed is None else changed.split(),
        "input": str(input_path), "input_sha256": sha256(input_path),
        "features": None if features is None else str(features),
        "features_sha256": sha256(features) if features is not None and features.is_file() else None,
        "features_read": bool(features_read),
    }


def run_provenance(input_path, entry, features_path=None):
    """Provenance of a pre-registered run (protocol item 1) or of a main run on the adopted design: the commit and
    the SHA-256 of the input table and of the candidate features file (``features_path``, default
    results/candidate_features.csv), whether or not the run reads it. ``entry`` is the registry entry whose extras
    the run's forecasts use (None for the original design)."""
    features = CANDIDATE_FEATURES if features_path is None else Path(features_path)
    return provenance(input_path, features, features_read=entry is not None and bool(entry.extras))


def records_baseline_provenance(output_dir):
    """A no-candidate run records its provenance only under results/candidates, where it is the pre-registered
    baseline; the main results and other runs keep their committed format."""
    return _within(Path(output_dir).resolve(), CANDIDATE_RESULTS.resolve())


def candidate_features_path(entry, features_path=None):
    """The candidate features file a candidate reads, or None when it needs no candidate column."""
    if entry is None or not entry.extras:
        return None
    return CANDIDATE_FEATURES if features_path is None else Path(features_path)


def fill_report(design, fit_rows, other_rows):
    """The fill values a design fixed on its fitting rows, and how many rows of each set took them."""
    return {"fill_values": dict(design.fills), "fit_rows_filled": design.missing(fit_rows),
            **{f"{name}_rows_filled": design.missing(rows) for name, rows in other_rows.items()}}


def run(input_path, output_dir, candidate=None, features_path=None, design=None):
    """Tune each model on validation storms, refit, then evaluate test storms once.

    By default Ridge, Lasso and Elastic Net use the adopted design's linear extras, and the outputs record the design
    and its provenance; ``design="original"`` fits the pre-adoption 11 base columns. With a candidate, the models use
    its linear design (C1-C3), relative to the original design, and C4-C5 add the log1p model, fitted on 2015-2020 for
    validation and 2015-2022 for test, beside the original models. A candidate run, and a no-candidate run under
    results/candidates, records its provenance.
    """
    guard_output_dir(output_dir, candidate, design)
    entry = candidate_entry(candidate)
    forecast = forecast_entry(entry, design)
    read_path = candidate_features_path(forecast, features_path)
    splits, audit, rows_outside_period = load_splits(input_path, read_path)
    linear = () if forecast is None else forecast.linear
    train_design = Design.fit(splits["train"], linear)
    train_x, train_y, train_weight = modeling_arrays(splits["train"], train_design)
    val_x, val_y, val_weight = modeling_arrays(splits["validation"], train_design)
    train_n, val_n = exposure_array(splits["train"]), exposure_array(splits["validation"])
    train_fit = prepare_fit(train_x, fraction_out(train_y, train_n), train_weight)
    val_fraction = fraction_out(val_y, val_n)
    val_scores, selected, validation_models = {}, {}, {}
    for name, (_, extra_parameters) in MODELS.items():
        candidates = [{"alpha": alpha, **extra} for alpha in ALPHAS for extra in extra_parameters]
        scores = []
        for parameters in candidates:
            predicted = np.minimum(train_fit(name, parameters).predict(val_x), 1)
            scores.append({"parameters": parameters,
                           "storm_balanced_rmse": errors(val_y, predicted * val_n, val_weight)["rmse"],
                           "storm_balanced_fraction_rmse": errors(val_fraction, predicted, val_weight)["rmse"]})
        val_scores[name] = scores
        selected[name] = min(scores, key=lambda item: item["storm_balanced_rmse"])["parameters"]
        validation_models[name] = train_fit(name, selected[name])
    val_predictions = predict_models(validation_models, val_x)

    refit_rows = splits["train"] + splits["validation"]
    refit_design = Design.fit(refit_rows, linear)
    refit_x, refit_y, refit_weight = modeling_arrays(refit_rows, refit_design)
    refit = prepare_fit(refit_x, fraction_out(refit_y, exposure_array(refit_rows)), refit_weight)
    final_models = {name: refit(name, parameters) for name, parameters in selected.items()}
    test_x, test_y, _ = modeling_arrays(splits["test"], refit_design)
    test_n = exposure_array(splits["test"])
    test_predictions = predict_models(final_models, test_x)
    log1p_models = {}
    if forecast is not None and forecast.point == "log1p":
        point_train = Design.fit(splits["train"], forecast.point_extras)
        log1p_models["train_only"] = (point_train, Log1pRidge.fit(
            modeling_arrays(splits["train"], point_train)[0], train_y, train_weight))
        val_predictions["log1p"] = log1p_models["train_only"][1].predict_fraction(
            modeling_arrays(splits["validation"], point_train)[0], val_n)
        point_refit = Design.fit(refit_rows, forecast.point_extras)
        log1p_models["train_and_validation"] = (point_refit, Log1pRidge.fit(
            modeling_arrays(refit_rows, point_refit)[0], refit_y, refit_weight))
        test_predictions["log1p"] = log1p_models["train_and_validation"][1].predict_fraction(
            modeling_arrays(splits["test"], point_refit)[0], test_n)
    metrics = {
        "target": TARGET,
        "modeled_quantity": f"{TARGET} / {EXPOSURE}, capped at one",
        "fitting": "equal total weight per storm, weighted feature and target scaling on the fitting rows only",
        "selection": "storm-balanced validation RMSE in customers out; fraction-scale RMSE recorded alongside",
        "capped_fraction_rows": {split: int(np.sum(np.asarray([float(row[TARGET]) for row in rows])
                                                   > exposure_array(rows)))
                                 for split, rows in splits.items()},
        "evaluation": "forecast fractions clipped to [0, 1]; top-level errors in customers out, "
                      "fraction-scale errors under 'fraction'",
        "feature_names": list(train_design.feature_names),
        "split_audit": audit,
        "input_rows_outside_split_years": rows_outside_period,
        "validation_penalty_grid": val_scores,
        "selected_parameters": selected,
        "validation": evaluate_scales(splits["validation"], val_y, val_n, val_predictions),
        "test": evaluate_scales(splits["test"], test_y, test_n, test_predictions),
        "train_only_equations": {name: model.equation(train_design.feature_names)
                                 for name, model in validation_models.items()},
        "train_and_validation_equations": {name: model.equation(refit_design.feature_names)
                                           for name, model in final_models.items()},
    }
    if forecast is None and records_baseline_provenance(output_dir):
        metrics["provenance"] = run_provenance(input_path, None, features_path)
    if entry is None and forecast is not None:
        metrics["design"] = adopted_design_record(
            feature_names=list(train_design.feature_names),
            fills={"train_only": fill_report(train_design, splits["train"], {"validation": splits["validation"]}),
                   "train_and_validation": fill_report(refit_design, refit_rows, {"test": splits["test"]})})
        metrics["provenance"] = run_provenance(input_path, forecast, features_path)
    if entry is not None:
        metrics["candidate"] = {
            **entry.describe(),
            "provenance": run_provenance(input_path, entry, features_path),
            "linear_fills": {"train_only": fill_report(train_design, splits["train"],
                                                       {"validation": splits["validation"]}),
                             "train_and_validation": fill_report(refit_design, refit_rows, {"test": splits["test"]})},
        }
        if log1p_models:
            metrics["candidate"]["log1p_equations"] = {
                name: model.equation(design.feature_names) for name, (design, model) in log1p_models.items()}
            metrics["candidate"]["log1p_fills"] = {
                "train_only": fill_report(log1p_models["train_only"][0], splits["train"],
                                          {"validation": splits["validation"]}),
                "train_and_validation": fill_report(log1p_models["train_and_validation"][0], refit_rows,
                                                    {"test": splits["test"]}),
            }
    forecasts = [
        *prediction_rows("validation", splits["validation"], val_y, val_n, val_predictions),
        *prediction_rows("test", splits["test"], test_y, test_n, test_predictions),
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        forecast_path = Path(temp) / "regression_predictions.csv"
        metrics_path = Path(temp) / "regression_metrics.json"
        with forecast_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(forecasts[0]))
            writer.writeheader()
            writer.writerows(forecasts)
        metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        forecast_path.replace(output_dir / forecast_path.name)
        metrics_path.replace(output_dir / metrics_path.name)
    return metrics


def add_design_arguments(parser, candidates=True):
    """The --original and --features options shared by the model commands, and --candidate where ``candidates``."""
    parser.add_argument("--original", action="store_true",
                        help=f"run the pre-adoption 11-feature design instead of the adopted {ADOPTED_CANDIDATE}; it "
                             "needs an --output-dir outside storm_join/results"
                             + (", or storm_join/results/candidates/baseline for the pre-registered evaluation's "
                                "baseline" if candidates else ""))
    if candidates:
        parser.add_argument("--candidate", choices=list(CANDIDATES),
                            help="pre-registered forecast candidate to run, relative to the original design")
    parser.add_argument("--features", type=Path, default=CANDIDATE_FEATURES,
                        help="candidate features file, read by the adopted design"
                             + (" and by C1-C3 and C5" if candidates else "")
                             + "; refused if its sidecar (same stem, .json) names another input table or file")


def requested_design(args):
    """The design a command line asks for: 'original' with --original, else None (adopted, or a candidate's)."""
    return ORIGINAL if args.original else None


def main():
    """Run the baseline with the project dataset or a supplied CSV of the same schema."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: storm_join/results, or storm_join/results/candidates/<ID> with --candidate")
    add_design_arguments(parser)
    args = parser.parse_args()
    output_dir = args.output_dir or (RESULTS if args.candidate is None else candidate_output_dir(args.candidate))
    guard_output_dir(output_dir, args.candidate, requested_design(args))
    metrics = run(args.input, output_dir, candidate=args.candidate, features_path=args.features,
                  design=requested_design(args))
    test = metrics["test"]
    print("Test storm-balanced RMSE: customers out | fraction of customers served")
    for name, model_errors in test["storm_balanced"].items():
        print(f"  {name}: {model_errors['rmse']:,.0f} | {test['fraction']['storm_balanced'][name]['rmse']:.4f}")


if __name__ == "__main__":
    main()
