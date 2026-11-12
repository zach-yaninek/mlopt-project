"""Backtest Lecture 10 scenario weights for expected-loss crew allocation.

Run from the project root with `python -m storm_join.allocation_backtest`.
The Julia executable must have JuMP and a licensed Gurobi installation.
"""

import argparse
import csv
import json
import subprocess
from datetime import datetime
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .neighbor_prediction import GRIDS, feature_views, fit_weights, write_csv
from .regression import ALPHAS, RESULTS, SPLIT_YEARS, errors, features_for, load_splits, modeling_arrays, prepare_fit


CUSTOMERS_PER_CREW = 1_000
FLEET_BUDGET = 25
SHORTAGE_COST = 4
IDLE_COST = 1
TOLERANCE = 1e-8
SOLVER = Path(__file__).with_name("solve_expected_allocation.jl")


def forecast_rosters(input_path, years):
    """Group every forecast row by advisory and sort counties by FIPS."""
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["season"]) in years]
    rows.sort(key=lambda row: (row["decision_issued_utc"], row["storm_id"], row["fips_code"]))
    rosters = {
        key: list(group)
        for key, group in groupby(rows, key=lambda row: (row["decision_issued_utc"], row["storm_id"]))
    }
    if len(rosters) != len({storm_id for _, storm_id in rosters}):
        raise ValueError("Expected one forecast advisory per storm")
    return {storm_id: counties for (_, storm_id), counties in rosters.items()}


def forecast_design(fit_rows, rosters):
    """Align fitting arrays with the full query roster and verify chronology."""
    query_rows = [row for counties in rosters.values() for row in counties]
    latest_outcome = max(datetime.fromisoformat(row["outage_window_end_exclusive_utc"]) for row in fit_rows)
    first_query = min(datetime.fromisoformat(row["decision_issued_utc"]) for row in query_rows)
    if latest_outcome > first_query or {row["storm_id"] for row in fit_rows} & rosters.keys():
        raise ValueError("Each fitting outcome must close before the query block and belong to a prior storm")
    return modeling_arrays(fit_rows), np.asarray([features_for(row) for row in query_rows])


def solve_allocations(targets, weights, rosters, julia):
    """Send one expected-loss LP per candidate and storm to the batch solver."""
    roster_sizes = [len(counties) for counties in rosters.values()]
    offsets = np.r_[0, np.cumsum(roster_sizes)]
    plans = np.full((len(weights), offsets[-1]), np.nan)
    demand, target_index = np.unique(targets / CUSTOMERS_PER_CREW, return_inverse=True)

    with TemporaryDirectory(prefix="crew-allocation-") as temporary:
        input_file = Path(temporary) / "scenarios.csv"
        output_file = Path(temporary) / "dispatch.csv"
        with input_file.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("problem_id", "county_index", "demand_crews", "weight"))
            for candidate_index, matrix in enumerate(weights):
                for storm_index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
                    problem_id = 1 + candidate_index * len(rosters) + storm_index
                    for county_index, county_weights in enumerate(matrix[start:stop], 1):
                        mass = np.bincount(target_index, weights=county_weights, minlength=len(demand))
                        support = np.flatnonzero(mass > 0)
                        writer.writerows((problem_id, county_index, demand[i], mass[i]) for i in support)

        subprocess.run([
            julia, "--startup-file=no", "--compiled-modules=existing", str(SOLVER),
            str(input_file), str(output_file), str(FLEET_BUDGET), str(SHORTAGE_COST), str(IDLE_COST),
        ], check=True)
        with output_file.open(newline="") as stream:
            for row in csv.DictReader(stream):
                problem_id, county = int(row["problem_id"]), int(row["county_index"])
                candidate, storm_index = divmod(problem_id - 1, len(rosters))
                if not (0 <= candidate < len(weights) and 1 <= county <= roster_sizes[storm_index]):
                    raise ValueError(f"Unexpected dispatch key {(problem_id, county)}")
                index = offsets[storm_index] + county - 1
                if not np.isnan(plans[candidate, index]):
                    raise ValueError(f"Duplicate dispatch key {(problem_id, county)}")
                plans[candidate, index] = float(row["crews"])

    if not np.isfinite(plans).all() or np.any(plans < -TOLERANCE):
        raise ValueError("Invalid or incomplete dispatch returned by solver")
    if np.any(np.add.reduceat(plans, offsets[:-1], axis=1) > FLEET_BUDGET + TOLERANCE):
        raise ValueError("Dispatch exceeds the shared fleet")
    return np.maximum(plans, 0)


def unconditional_dispatch(targets, weights, rosters):
    """Use the same storm-balanced historical distribution for every county."""
    order = np.argsort(targets, kind="stable")
    quantile = SHORTAGE_COST / (SHORTAGE_COST + IDLE_COST)
    index = np.searchsorted(np.cumsum(weights[order]), quantile - 1e-12)
    demand_quantile = targets[order[index]] / CUSTOMERS_PER_CREW
    return np.concatenate([
        np.full(len(counties), min(demand_quantile, FLEET_BUDGET / len(counties)))
        for counties in rosters.values()
    ])


def proportional_dispatch(demand):
    """Minimize deterministic loss with a proportional split of a scarce fleet."""
    total = demand.sum()
    return demand * (FLEET_BUDGET / total) if total > FLEET_BUDGET else demand


def point_forecast_dispatch(forecast, rosters):
    """Convert forecast peaks to crew demand and split each storm's fleet."""
    boundaries = np.cumsum([len(counties) for counties in rosters.values()])[:-1]
    return np.concatenate([
        proportional_dispatch(demand) for demand in np.split(forecast / CUSTOMERS_PER_CREW, boundaries)
    ])


def score_allocations(rosters, eligible, plans):
    """Evaluate eligible outcomes and construct a perfect-foresight dispatch."""
    observed = {(row["storm_id"], row["fips_code"]): int(row["peak_customers_out"]) for row in eligible}
    scores = []
    oracle_plan = np.zeros(plans.shape[1])
    offset = 0
    for storm_id, counties in rosters.items():
        realized = np.array([observed.get((storm_id, row["fips_code"]), np.nan) for row in counties])
        mask = np.isfinite(realized)
        dispatch = plans[:, offset:offset + len(counties)]
        oracle_dispatch = oracle_plan[offset:offset + len(counties)]
        offset += len(counties)
        demand = realized[mask] / CUSTOMERS_PER_CREW
        losses, oracle = None, None
        if mask.any():
            residual = demand - dispatch[:, mask]
            losses = (SHORTAGE_COST * np.maximum(residual, 0) + IDLE_COST * np.maximum(-residual, 0)).sum(axis=1)
            oracle_dispatch[mask] = proportional_dispatch(demand)
            oracle = SHORTAGE_COST * max(demand.sum() - FLEET_BUDGET, 0)
            if np.any(losses < oracle - TOLERANCE):
                raise ValueError(f"A feasible dispatch beat the oracle for {storm_id}")
        scores.append({
            "storm_id": storm_id,
            "storm_name": counties[0]["storm_name"],
            "decision_issued_utc": counties[0]["decision_issued_utc"],
            "roster_counties": len(counties),
            "scored_counties": int(mask.sum()),
            "oracle_loss": oracle,
            "losses": losses,
        })
    return scores, oracle_plan


def mean_scores(scores):
    """Average total scored loss per storm, omitting storms with no eligible labels."""
    scored = [storm for storm in scores if storm["scored_counties"]]
    return np.mean([storm["losses"] for storm in scored], axis=0), float(np.mean([
        storm["oracle_loss"] for storm in scored
    ]))


def prescriptiveness(loss, baseline, oracle):
    """Return the fraction of the baseline-to-oracle gap closed by a policy."""
    return float((baseline - loss) / (baseline - oracle)) if baseline - oracle > TOLERANCE else None


def decision_rows(rosters, eligible, forecasts, dispatch):
    """Export test decisions and identify which observed peaks are scored."""
    scored = {(row["storm_id"], row["fips_code"]) for row in eligible}
    fields = ("storm_id", "storm_name", "fips_code", "county", "state_fips", "decision_issued_utc",
              "max_overlapping_forecast_wind_kt")
    for i, row in enumerate(row for counties in rosters.values() for row in counties):
        yield {
            **{field: row[field] for field in fields},
            "observed_peak_customers_out": row["peak_customers_out"],
            "scored": (row["storm_id"], row["fips_code"]) in scored,
            "fleet_budget": FLEET_BUDGET,
            **{f"{name}_forecast_customers_out": forecast[i] for name, forecast in forecasts.items()},
            **{f"{name}_crews": plan[i] for name, plan in dispatch.items()},
        }


def run(input_path, output_dir, julia="julia"):
    """Select on validation loss, then refit once and score the held-out storms."""
    eligible, audit, _ = load_splits(input_path)
    rosters = {split: forecast_rosters(input_path, SPLIT_YEARS[split]) for split in ("validation", "test")}
    settings = [(name, parameters) for name, grid in GRIDS.items() for parameters in grid]
    policy_names = [*GRIDS, "ridge", "unconditional"]

    print(f"Fitting and solving {len(settings)} candidates on the validation rosters", flush=True)
    (train_x, targets, prior), validation_roster_x = forecast_design(eligible["train"], rosters["validation"])
    views = feature_views(train_x, validation_roster_x)
    weights = [fit_weights(name, parameters, views, targets) for name, parameters in settings]
    plans = solve_allocations(targets, weights, rosters["validation"], julia)
    # Reproduce the forecast notebook's Ridge tuning on eligible validation rows.
    val_x, val_y, val_weights = modeling_arrays(eligible["validation"])
    ridge_fit = prepare_fit(train_x, targets, prior)
    ridge_parameters = min(
        ({"alpha": alpha} for alpha in ALPHAS),
        key=lambda p: errors(val_y, ridge_fit("ridge", p).predict(val_x), val_weights)["rmse"],
    )
    ridge_forecast = ridge_fit("ridge", ridge_parameters).predict(validation_roster_x)
    ridge_plan = point_forecast_dispatch(ridge_forecast, rosters["validation"])
    baseline = unconditional_dispatch(targets, prior, rosters["validation"])
    validation, _ = score_allocations(
        rosters["validation"], eligible["validation"], np.vstack([plans, ridge_plan, baseline]),
    )
    validation_losses, validation_oracle = mean_scores(validation)
    validation_baseline = float(validation_losses[-1])

    selected_indices = {}
    for name in GRIDS:
        indices = [i for i, (family, _) in enumerate(settings) if family == name]
        minimum = min(validation_losses[i] for i in indices)
        selected_indices[name] = next(i for i in indices if validation_losses[i] <= minimum + TOLERANCE)
    candidates = []
    for i, (name, parameters) in enumerate(settings):
        support = np.count_nonzero(weights[i] > 0, axis=1)
        candidates.append({
            "model": name,
            "parameters": json.dumps(parameters, sort_keys=True),
            "selected": i == selected_indices[name],
            "mean_realized_storm_loss": float(validation_losses[i]),
            "prescriptiveness": prescriptiveness(validation_losses[i], validation_baseline, validation_oracle),
            "weight_points_min": int(support.min()),
            "weight_points_median": float(np.median(support)),
            "weight_points_max": int(support.max()),
        })

    print("Refitting the selected models on training and validation outcomes", flush=True)
    selected_settings = [settings[i] for i in selected_indices.values()]
    fit_rows = eligible["train"] + eligible["validation"]
    (refit_x, targets, prior), test_roster_x = forecast_design(fit_rows, rosters["test"])
    views = feature_views(refit_x, test_roster_x)
    weights = [fit_weights(name, parameters, views, targets) for name, parameters in selected_settings]
    plans = solve_allocations(targets, weights, rosters["test"], julia)
    ridge_forecast = prepare_fit(refit_x, targets, prior)("ridge", ridge_parameters).predict(test_roster_x)
    ridge_plan = point_forecast_dispatch(ridge_forecast, rosters["test"])
    baseline = unconditional_dispatch(targets, prior, rosters["test"])
    test, oracle_plan = score_allocations(
        rosters["test"], eligible["test"], np.vstack([plans, ridge_plan, baseline]),
    )
    test_losses, test_oracle = mean_scores(test)
    test_baseline = float(test_losses[-1])
    benchmarks = {
        "validation": {"unconditional_loss": validation_baseline, "oracle_loss": validation_oracle},
        "test": {"unconditional_loss": test_baseline, "oracle_loss": test_oracle},
    }
    report = {
        "assumptions": {"customers_per_crew": CUSTOMERS_PER_CREW, "fleet_budget": FLEET_BUDGET,
                        "shortage_cost": SHORTAGE_COST, "idle_cost": IDLE_COST},
        "splits": audit,
        "benchmarks": benchmarks,
        "models": {
            name: {
                "parameters": parameters,
                "validation_candidates": len(GRIDS[name]),
                "validation_mean_realized_storm_loss": candidates[selected_indices[name]]["mean_realized_storm_loss"],
                "validation_prescriptiveness": candidates[selected_indices[name]]["prescriptiveness"],
                "validation_weight_points": {
                    key: candidates[selected_indices[name]][f"weight_points_{key}"]
                    for key in ("min", "median", "max")
                },
                "test_mean_realized_storm_loss": float(test_losses[i]),
                "test_prescriptiveness": prescriptiveness(test_losses[i], test_baseline, test_oracle),
            }
            for i, (name, parameters) in enumerate(selected_settings)
        },
    }
    report["models"]["ridge"] = {
        "parameters": ridge_parameters,
        "selection_criterion": "storm-balanced forecast RMSE",
        "validation_candidates": len(ALPHAS),
        "validation_weight_points": None,
        "validation_mean_realized_storm_loss": float(validation_losses[-2]),
        "validation_prescriptiveness": prescriptiveness(validation_losses[-2], validation_baseline, validation_oracle),
        "test_mean_realized_storm_loss": float(test_losses[-2]),
        "test_prescriptiveness": prescriptiveness(test_losses[-2], test_baseline, test_oracle),
    }
    storm_results = []
    for split, scores, indices in [
        ("validation", validation, [*selected_indices.values(), len(settings), len(settings) + 1]),
        ("test", test, range(len(policy_names))),
    ]:
        for score in scores:
            losses = score.pop("losses")
            storm_results.append({
                "split": split,
                **score,
                **{
                    f"{name}_loss": None if losses is None else losses[index]
                    for name, index in zip(policy_names, indices, strict=True)
                },
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "expected_allocation_validation.csv", candidates)
    write_csv(output_dir / "expected_allocation_storms.csv", storm_results)
    forecasts = {name: matrix @ targets for name, matrix in zip(GRIDS, weights, strict=True)}
    forecasts["ridge"] = ridge_forecast
    dispatch = dict(zip(policy_names, [*plans, ridge_plan, baseline], strict=True))
    dispatch["oracle"] = oracle_plan
    write_csv(output_dir / "expected_allocation_counties.csv", decision_rows(
        rosters["test"], eligible["test"], forecasts, dispatch,
    ))
    (output_dir / "expected_allocation_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["models"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--julia", default="julia", help="Julia executable with JuMP and Gurobi installed")
    args = parser.parse_args()
    run(args.input, args.output_dir, args.julia)


if __name__ == "__main__":
    main()
