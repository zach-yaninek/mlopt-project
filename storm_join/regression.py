"""Fit and evaluate regularized outage forecasts on storm-held-out splits.

Run from the project root with `python -m storm_join.regression`. The models
predict the fraction of a county's customers out at the storm's excess peak:
the peak over the outcome window minus the county's pre-storm baseline,
divided by its customers served. A forecast in customers multiplies that
fraction by customers served. Every storm receives equal total weight when
fitting scales and coefficients and when measuring forecast error.
"""

import argparse
import csv
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge


RESULTS = Path(__file__).resolve().parent / "results"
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


def prepare_fit(features, target, weights):
    """Fit weighted feature and response scales, returning a common fit function."""
    feature_mean = weights @ features
    constant = np.ptp(features, axis=0) == 0
    feature_mean[constant] = features[0, constant]
    centered = features - feature_mean
    scale = np.sqrt(weights @ centered**2)
    scale[scale == 0] = 1.0
    design = centered / scale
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


def features_for(row):
    """Use forecast-time features and county attributes that predate every split."""
    return (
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


def guard_output_dir(output_dir):
    """Refuse to write a censored-label sensitivity run over the main results."""
    if EXCLUDE_CENSORED and Path(output_dir).resolve() == RESULTS.resolve():
        raise SystemExit("STORM_JOIN_EXCLUDE_CENSORED=1 is a sensitivity check; pass --output-dir so it does not "
                         "overwrite the main results in storm_join/results")


def load_splits(input_path):
    """Load county–storm rows and audit all filters without changing the source."""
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
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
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


def modeling_arrays(rows):
    """Extract the numerical design, excess peak customers out capped at customers served, and storm weights."""
    features = np.asarray([features_for(row) for row in rows], dtype=float)
    target = np.asarray([capped_excess(row) for row in rows], dtype=float)
    if not np.all(np.isfinite(features)) or np.any(features < 0) or np.any(target < 0):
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


def run(input_path, output_dir):
    """Tune each model on validation storms, refit, then evaluate test storms once."""
    splits, audit, rows_outside_period = load_splits(input_path)
    train_x, train_y, train_weight = modeling_arrays(splits["train"])
    val_x, val_y, val_weight = modeling_arrays(splits["validation"])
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
    refit_x, refit_y, refit_weight = modeling_arrays(refit_rows)
    refit = prepare_fit(refit_x, fraction_out(refit_y, exposure_array(refit_rows)), refit_weight)
    final_models = {name: refit(name, parameters) for name, parameters in selected.items()}
    test_x, test_y, _ = modeling_arrays(splits["test"])
    test_n = exposure_array(splits["test"])
    test_predictions = predict_models(final_models, test_x)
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
        "feature_names": list(FEATURE_NAMES),
        "split_audit": audit,
        "input_rows_outside_split_years": rows_outside_period,
        "validation_penalty_grid": val_scores,
        "selected_parameters": selected,
        "validation": evaluate_scales(splits["validation"], val_y, val_n, val_predictions),
        "test": evaluate_scales(splits["test"], test_y, test_n, test_predictions),
        "train_only_equations": {name: model.equation(FEATURE_NAMES) for name, model in validation_models.items()},
        "train_and_validation_equations": {name: model.equation(FEATURE_NAMES) for name, model in final_models.items()},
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


def main():
    """Run the baseline with the project dataset or a supplied CSV of the same schema."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    guard_output_dir(args.output_dir)
    metrics = run(args.input, args.output_dir)
    test = metrics["test"]
    print("Test storm-balanced RMSE: customers out | fraction of customers served")
    for name, model_errors in test["storm_balanced"].items():
        print(f"  {name}: {model_errors['rmse']:,.0f} | {test['fraction']['storm_balanced'][name]['rmse']:.4f}")


if __name__ == "__main__":
    main()
