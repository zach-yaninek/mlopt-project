"""Fit and evaluate regularized outage forecasts on storm-held-out splits.

Run from the project root with `python -m storm_join.regression`. The models
predict observed peak customers out. Every storm receives equal total weight
when fitting scales and coefficients and when measuring forecast error.
"""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge


RESULTS = Path(__file__).resolve().parent / "results"
FEATURE_NAMES = (
    "log_population_2010",
    "log_land_area_km2",
    "max_34kt_overlap_share",
    "max_50kt_overlap_share",
    "max_64kt_overlap_share",
    "first_34kt_overlap_hours",
    "initial_34kt_overlap_share",
    "max_overlapping_forecast_wind_kt",
    "available_34kt_forecast_steps",
    "population_2010_x_max_34kt_overlap_share",
)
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
MIN_COVERAGE = 0.75
EXCLUSIONS = (
    "at_or_after_conus_landfall",
    "overlapping_outage_window",
    "missing_peak",
    "insufficient_observation_coverage",
    "missing_population",
)


@dataclass(frozen=True)
class LinearForecast:
    """A regularized equation whose predictions and coefficients use customer counts."""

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
            "fitting_target_scale_customers": self.fitting_target_scale,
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
    """Calculate weighted errors in customers out."""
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


def features_for(row):
    """Use forecast-time features and Census attributes predating every split."""
    population = float(row["population_2010"])
    area = float(row["land_area_km2"])
    overlap_34 = float(row["max_34kt_overlap_share"])
    return (
        np.log1p(population),
        np.log1p(area),
        overlap_34,
        float(row["max_50kt_overlap_share"]),
        float(row["max_64kt_overlap_share"]),
        float(row["first_34kt_overlap_hours"]),
        float(row["initial_34kt_overlap_share"]),
        float(row["max_overlapping_forecast_wind_kt"]),
        float(row["available_34kt_forecast_steps"]),
        population * overlap_34,
    )


def exclusion_reason(row):
    """Assign one auditable reason to each excluded row in declared priority order."""
    observed, expected = int(row["observed_intervals"]), int(row["expected_intervals"])
    if expected <= 0 or not 0 <= observed <= expected:
        raise ValueError("Invalid expected or observed interval count")
    landfall = row["issue_at_or_after_conus_landfall"]
    conflict = row["overlapping_outage_window"]
    if landfall not in ("0", "1") or conflict not in ("0", "1"):
        raise ValueError("Expected binary landfall and overlapping-window flags")
    checks = (
        landfall == "1",
        conflict == "1",
        not row["peak_customers_out"],
        observed / expected < MIN_COVERAGE,
        not row["population_2010"],
    )
    return next((reason for reason, excluded in zip(EXCLUSIONS, checks) if excluded), None)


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


def modeling_arrays(rows):
    """Extract the numerical design and observed target from eligible rows."""
    features = np.asarray([features_for(row) for row in rows], dtype=float)
    target = np.asarray([int(row["peak_customers_out"]) for row in rows], dtype=float)
    if not np.all(np.isfinite(features)) or np.any(features < 0) or np.any(target < 0):
        raise ValueError("Unexpected missing, non-finite, or negative modeling values")
    return features, target, storm_weights([row["storm_id"] for row in rows])


def predict_models(models, features):
    """Predict from each fitted equation and the shared weighted training mean."""
    reference = next(iter(models.values()))
    return {
        **{name: model.predict(features) for name, model in models.items()},
        "intercept_only": np.full(len(features), reference.target_mean),
    }


def prediction_rows(split, rows, actual, predictions):
    """Write each regularized forecast and the benchmark for the same held-out rows."""
    for index, (row, observed) in enumerate(zip(rows, actual)):
        yield {
            "split": split,
            "storm_id": row["storm_id"],
            "season": row["season"],
            "fips_code": row["fips_code"],
            "county": row["county"],
            "decision_issued_utc": row["decision_issued_utc"],
            "observed_intervals": row["observed_intervals"],
            "expected_intervals": row["expected_intervals"],
            "actual_peak_customers_out": int(observed),
            **{
                f"{name}_predicted_peak_customers_out": float(predicted[index])
                for name, predicted in predictions.items()
            },
        }


def run(input_path, output_dir):
    """Tune each model on validation storms, refit, then evaluate test storms once."""
    splits, audit, rows_outside_period = load_splits(input_path)
    train_x, train_y, train_weight = modeling_arrays(splits["train"])
    val_x, val_y, val_weight = modeling_arrays(splits["validation"])
    train_fit = prepare_fit(train_x, train_y, train_weight)
    val_scores, selected, validation_models = {}, {}, {}
    for name, (_, extra_parameters) in MODELS.items():
        candidates = [{"alpha": alpha, **extra} for alpha in ALPHAS for extra in extra_parameters]
        scores = []
        for parameters in candidates:
            model = train_fit(name, parameters)
            score = errors(val_y, model.predict(val_x), val_weight)["rmse"]
            scores.append({"parameters": parameters, "storm_balanced_rmse": score})
        val_scores[name] = scores
        selected[name] = min(scores, key=lambda item: item["storm_balanced_rmse"])["parameters"]
        validation_models[name] = train_fit(name, selected[name])
    val_predictions = predict_models(validation_models, val_x)

    refit_rows = splits["train"] + splits["validation"]
    refit_x, refit_y, refit_weight = modeling_arrays(refit_rows)
    refit = prepare_fit(refit_x, refit_y, refit_weight)
    final_models = {name: refit(name, parameters) for name, parameters in selected.items()}
    test_x, test_y, _ = modeling_arrays(splits["test"])
    test_predictions = predict_models(final_models, test_x)
    metrics = {
        "target": "peak_customers_out",
        "fitting": "equal total weight per storm, weighted feature and target scaling on the fitting rows only",
        "evaluation": "inverse-scaled forecasts clipped at zero, errors in customers out",
        "minimum_observed_interval_share": MIN_COVERAGE,
        "feature_names": list(FEATURE_NAMES),
        "split_audit": audit,
        "input_rows_outside_split_years": rows_outside_period,
        "validation_penalty_grid": val_scores,
        "selected_parameters": selected,
        "validation": evaluate(splits["validation"], val_y, val_predictions),
        "test": evaluate(splits["test"], test_y, test_predictions),
        "train_only_equations": {name: model.equation(FEATURE_NAMES) for name, model in validation_models.items()},
        "train_and_validation_equations": {name: model.equation(FEATURE_NAMES) for name, model in final_models.items()},
    }
    forecasts = [
        *prediction_rows("validation", splits["validation"], val_y, val_predictions),
        *prediction_rows("test", splits["test"], test_y, test_predictions),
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
    metrics = run(args.input, args.output_dir)
    test = metrics["test"]["storm_balanced"]
    print("Test storm-balanced RMSE in customers out")
    for name, model_errors in test.items():
        print(f"  {name}: {model_errors['rmse']:,.0f}")


if __name__ == "__main__":
    main()
