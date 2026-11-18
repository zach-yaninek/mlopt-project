"""Fit Lecture 10 neighbor-weighted outage forecasts and export scenarios.

Run from the project root with `python -m storm_join.neighbor_prediction`.
The input, eligibility filters, chronological splits, and storm-balanced
error metrics are shared with the regularized regressions. The features
share the 11 base columns; the extras differ by design (below).
Neighbors carry their fraction of customers out. Each scenario rescales that
fraction to the query county's customers served.

By default the models use the adopted forecast design (regression.py,
ADOPTED_CANDIDATE): the 11 base columns plus C3's neighbor extras, pw and
ha_q90, and the metrics record the design and its provenance. ``--original``
fits the pre-adoption 11 base columns and needs an --output-dir outside
storm_join/results, or results/candidates/baseline (below).

``--candidate C1`` (C1-C5) fits on that pre-registered candidate's neighbor
design, relative to the original design, and writes under
storm_join/results/candidates/<ID>/. Runs under results/candidates/ skip the
large neighbor_weights.csv, as --skip-weights does. The evaluation's
no-candidate run is the original design, written to results/candidates/baseline
(--original --output-dir); there, as in candidate runs, the metrics record the
commit and the SHA-256 of the input table and the features file.
"""

import argparse
import csv
import json
from itertools import chain, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.preprocessing import StandardScaler

from .neighbors import fit_neighbors
from .regression import (
    CANDIDATE_RESULTS, RESULTS, TARGET, Design, add_design_arguments, adopted_design_record, candidate_entry,
    candidate_features_path, candidate_output_dir, capped_excess, errors, evaluate_scales, exposure_array,
    fill_report, forecast_entry, fraction_out, guard_output_dir, load_splits, modeling_arrays, prediction_rows,
    records_baseline_provenance, requested_design, run_provenance,
)


GRIDS = {
    "knn": [{"k": k} for k in (5, 10, 15, 25, 40, 60)],
    "tree": [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth, leaf in product((1, 2, 3, 5, None), (3, 5, 10, 20))
    ],
    "rf": [
        {"max_depth": depth, "min_samples_leaf": leaf, "max_features": features, "n_estimators": 300}
        for depth, leaf, features in product((3, 6, None), (3, 8, 16), (0.5, 0.8))
    ],
}
SEED = 0


def feature_views(fit, query):
    """Fit Euclidean distance scales on the fitting rows only."""
    scaler = StandardScaler().fit(fit)
    return {"knn": (scaler.transform(fit), scaler.transform(query)), "tree": (fit, query), "rf": (fit, query)}


def fit_weights(name, parameters, views, target):
    """Return the conditional empirical probabilities for every query row."""
    fit, query = views[name]
    model = fit_neighbors(name, fit, target, random_state=SEED, **parameters)
    weights = model.weights(query)
    if (weights.shape != (len(query), len(fit)) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError(f"Invalid {name} scenario weights")
    return weights


def select_models(views, fit_fraction, validation_customers, validation_exposure, validation_storm_weights):
    """Tune each model against validation storm-balanced RMSE in customers out."""
    selected, scores, validation_weights = {}, {}, {}
    validation_fraction = fraction_out(validation_customers, validation_exposure)
    for name, grid in GRIDS.items():
        best = float("inf")
        scores[name] = []
        for parameters in grid:
            if parameters.get("k", 0) > len(fit_fraction):
                continue
            weights = fit_weights(name, parameters, views, fit_fraction)
            predicted = weights @ fit_fraction
            rmse = errors(validation_customers, predicted * validation_exposure, validation_storm_weights)["rmse"]
            scores[name].append({
                "parameters": parameters, "storm_balanced_rmse": rmse,
                "storm_balanced_fraction_rmse": errors(validation_fraction, predicted, validation_storm_weights)["rmse"],
            })
            if rmse < best:
                best = rmse
                selected[name] = parameters
                validation_weights[name] = weights
        if name not in selected:
            raise ValueError(f"No {name} candidates fit the training sample")
    return selected, scores, validation_weights


def score_split(rows, actual, exposure, fit_fraction, fit_storm_weights, scenario_weights):
    """Score weighted mean fractions in both scales and report the effective number of scenarios."""
    predictions = {name: weights @ fit_fraction for name, weights in scenario_weights.items()}
    predictions["intercept_only"] = np.full(len(rows), fit_storm_weights @ fit_fraction)
    report = evaluate_scales(rows, actual, exposure, predictions)
    report["effective_scenarios"] = {}
    for name, weights in scenario_weights.items():
        effective = 1 / np.sum(weights**2, axis=1)
        report["effective_scenarios"][name] = {"minimum": float(effective.min()), "median": float(np.median(effective))}
    return predictions, report


def scenario_rows(split, query_rows, query_exposure, fitting_rows, fit_fraction, weights_by_model):
    """Yield nonzero weights keyed by held-out county–storm and training scenario."""
    for name, matrix in weights_by_model.items():
        for query_index, scenario_index in zip(*np.nonzero(matrix)):
            query = query_rows[query_index]
            scenario = fitting_rows[scenario_index]
            yield {
                "split": split,
                "model": name,
                "query_storm_id": query["storm_id"],
                "query_fips_code": query["fips_code"],
                "scenario_storm_id": scenario["storm_id"],
                "scenario_fips_code": scenario["fips_code"],
                "scenario_source_excess_customers_out": capped_excess(scenario),
                "scenario_fraction_out": float(fit_fraction[scenario_index]),
                "scenario_excess_customers_out": float(fit_fraction[scenario_index] * query_exposure[query_index]),
                "weight": float(matrix[query_index, scenario_index]),
            }


def write_csv(path, rows):
    """Write records without materializing the long table of nonzero weights."""
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def skips_weights(output_dir):
    """Runs under results/candidates/ never write neighbor_weights.csv."""
    output, candidates = Path(output_dir).resolve(), CANDIDATE_RESULTS.resolve()
    return output == candidates or candidates in output.parents


def run(input_path, output_dir, candidate=None, features_path=None, write_weights=True, design=None):
    """Fit and tune on earlier storms, then export validation and test scenarios.

    By default every model uses the adopted design's neighbor design, the 11 base columns plus its neighbor extras
    filled from the fitting rows, and the metrics record the design and its provenance; ``design="original"`` uses
    the 11 base columns. With a candidate, every model uses the candidate's neighbor design, relative to the
    original design. ``write_weights`` False, or an output under results/candidates/, skips neighbor_weights.csv.
    A candidate run, and a no-candidate run under results/candidates, records its provenance.
    """
    guard_output_dir(output_dir, candidate, design)
    entry = candidate_entry(candidate)
    forecast = forecast_entry(entry, design)
    read_path = candidate_features_path(forecast, features_path)
    write_weights = write_weights and not skips_weights(output_dir)
    splits, audit, outside = load_splits(input_path, read_path)
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    extras = () if forecast is None else forecast.neighbor
    train_design = Design.fit(train, extras)
    train_x, train_y, train_storm_weights = modeling_arrays(train, train_design)
    val_x, val_y, val_storm_weights = modeling_arrays(validation, train_design)
    train_n, val_n = exposure_array(train), exposure_array(validation)
    train_f = fraction_out(train_y, train_n)
    selected, scores, val_weights = select_models(
        feature_views(train_x, val_x), train_f, val_y, val_n, val_storm_weights)
    val_predictions, val_report = score_split(validation, val_y, val_n, train_f, train_storm_weights, val_weights)

    refit = train + validation
    refit_design = Design.fit(refit, extras)
    refit_x, refit_y, refit_storm_weights = modeling_arrays(refit, refit_design)
    refit_f = fraction_out(refit_y, exposure_array(refit))
    test_x, test_y, _ = modeling_arrays(test, refit_design)
    test_n = exposure_array(test)
    test_views = feature_views(refit_x, test_x)
    test_weights = {name: fit_weights(name, params, test_views, refit_f) for name, params in selected.items()}
    test_predictions, test_report = score_split(test, test_y, test_n, refit_f, refit_storm_weights, test_weights)
    metrics = {
        "target": TARGET,
        "modeled_quantity": "fraction of customers served, capped at one",
        "feature_names": list(train_design.feature_names),
        "random_state": SEED,
        "training": "equal row mass within the Lecture 10 neighborhoods, unweighted tree fitting on fractions",
        "knn_distance": "Euclidean distance with fitting-only feature standardization",
        "forest_weights": "average of normalized leaf memberships over the full fitting set in each tree",
        "scenarios": "each neighbor's fraction out times the query county's customers served",
        "evaluation": "storm-balanced errors in customers out, with fraction-scale errors under 'fraction'; "
                      "tuning on validation RMSE in customers out",
        "split_audit": audit,
        "input_rows_outside_split_years": outside,
        "selected_parameters": selected,
        "validation_grid": scores,
        "validation": val_report,
        "test": test_report,
    }
    if forecast is None and records_baseline_provenance(output_dir):
        metrics["provenance"] = run_provenance(input_path, None, features_path)
    if entry is None and forecast is not None:
        metrics["design"] = adopted_design_record(
            feature_names=list(train_design.feature_names),
            fills={"train_only": fill_report(train_design, train, {"validation": validation}),
                   "train_and_validation": fill_report(refit_design, refit, {"test": test})},
            neighbor_weights_written=write_weights)
        metrics["provenance"] = run_provenance(input_path, forecast, features_path)
    if entry is not None:
        metrics["candidate"] = {
            **entry.describe(),
            "provenance": run_provenance(input_path, entry, features_path),
            "neighbor_fills": {"train_only": fill_report(train_design, train, {"validation": validation}),
                               "train_and_validation": fill_report(refit_design, refit, {"test": test})},
            "neighbor_weights_written": write_weights,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        paths = {name: Path(temp) / f"neighbor_{name}" for name in ("predictions.csv", "weights.csv", "metrics.json")}
        write_csv(paths["predictions.csv"], chain(
            prediction_rows("validation", validation, val_y, val_n, val_predictions),
            prediction_rows("test", test, test_y, test_n, test_predictions),
        ))
        if write_weights:
            write_csv(paths["weights.csv"], chain(
                scenario_rows("validation", validation, val_n, train, train_f, val_weights),
                scenario_rows("test", test, test_n, refit, refit_f, test_weights),
            ))
        else:
            del paths["weights.csv"]
        paths["metrics.json"].write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in paths.values():
            path.replace(output_dir / path.name)
    return metrics


def main():
    """Fit all three methods and print the held-out RMSE."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: storm_join/results, or storm_join/results/candidates/<ID> with --candidate")
    add_design_arguments(parser)
    parser.add_argument("--skip-weights", action="store_true", help="do not write the large neighbor_weights.csv")
    args = parser.parse_args()
    output_dir = args.output_dir or (RESULTS if args.candidate is None else candidate_output_dir(args.candidate))
    guard_output_dir(output_dir, args.candidate, requested_design(args))
    metrics = run(args.input, output_dir, candidate=args.candidate, features_path=args.features,
                  write_weights=not args.skip_weights, design=requested_design(args))
    print("Test storm-balanced RMSE: customers out | fraction of customers served")
    for name, model_errors in metrics["test"]["storm_balanced"].items():
        print(f"  {name}: {model_errors['rmse']:,.0f} | {metrics['test']['fraction']['storm_balanced'][name]['rmse']:.4f}")


if __name__ == "__main__":
    main()
