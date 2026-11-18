"""Backtest Lecture 10 scenario weights for expected-loss crew allocation.

Run from the project root with `python -m storm_join.allocation_backtest`.
Each county's scenarios are its neighbors' fractions of customers out, scaled
by the county's customers served. The default solver is exact for the
separable expected loss. Pass ``--solver julia`` to solve the same LPs with
JuMP and a licensed Gurobi installation instead; on tied problems it may
return a different optimal plan.

Prescriptiveness is measured against the covariate-free policy of Bertsimas
and Kallus: every county receives the same pooled distribution of excess
demand. The size-only policy, which scales the pooled distribution of
fractions out by each county's customers served, is reported as a policy of
its own, so its P shows what county size alone is worth.

The forecast policies use the adopted forecast design by default
(regression.ADOPTED_CANDIDATE): the kNN, CART and random-forest plans its
neighbor design, the Ridge point forecast its linear design. The 25-crew
budget and the size-only, unconditional and perfect-foresight policies do not
depend on the design. ``--original`` runs the pre-adoption 11-feature design
and needs an --output-dir outside storm_join/results. The backtest takes no
part in the pre-registered evaluation, so it refuses any output folder inside
results/candidates. The SPO+ experiments build their features from the same
designs through design_arrays and group_rosters; the helpers' defaults stay the
11 base features, which ``--original`` uses.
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
from .regression import (
    ALPHAS, RESULTS, SPLIT_YEARS, Design, add_design_arguments, adopted_design_record, candidate_features_path,
    capped_excess, errors, exposure_array, fill_report, forecast_entry, fraction_out, guard_outside_candidates,
    guard_output_dir, load_splits, modeling_arrays, prepare_fit, read_table, requested_design, run_provenance,
)


CUSTOMERS_PER_CREW = 1_000
FLEET_BUDGET = 25
SHORTAGE_COST = 4
IDLE_COST = 1
TOLERANCE = 1e-8
SOLVER = Path(__file__).with_name("solve_expected_allocation.jl")


def forecast_rosters(input_path, years):
    """Group every forecast row by advisory and sort counties by FIPS."""
    with input_path.open(newline="", encoding="utf-8-sig") as stream:
        return group_rosters(csv.DictReader(stream), years)


def group_rosters(rows, years):
    """Group the rows of the given seasons by advisory, as forecast_rosters does for a file."""
    rows = [row for row in rows if int(row["season"]) in years]
    rows.sort(key=lambda row: (row["decision_issued_utc"], row["storm_id"], row["fips_code"]))
    rosters = {
        key: list(group)
        for key, group in groupby(rows, key=lambda row: (row["decision_issued_utc"], row["storm_id"]))
    }
    if len(rosters) != len({storm_id for _, storm_id in rosters}):
        raise ValueError("Expected one forecast advisory per storm")
    return {storm_id: counties for (_, storm_id), counties in rosters.items()}


def forecast_design(fit_rows, rosters, extras=()):
    """Align fitting arrays with the full query roster and verify chronology.

    Returns the fitting features, fractions of customers out, storm weights,
    and excess demand in crews, then the query features and customers served.
    ``extras`` appends candidate columns after the 11 base columns, with any
    fill fixed on the fitting rows; the default is the base design.
    """
    query_rows = [row for counties in rosters.values() for row in counties]
    latest_outcome = max(datetime.fromisoformat(row["outage_window_end_exclusive_utc"]) for row in fit_rows)
    first_query = min(datetime.fromisoformat(row["decision_issued_utc"]) for row in query_rows)
    if latest_outcome > first_query or {row["storm_id"] for row in fit_rows} & rosters.keys():
        raise ValueError("Each fitting outcome must close before the query block and belong to a prior storm")
    design = Design.fit(fit_rows, extras)
    features, customers, prior = modeling_arrays(fit_rows, design)
    query_x = design.matrix(query_rows)
    fraction = fraction_out(customers, exposure_array(fit_rows))
    return (features, fraction, prior, customers / CUSTOMERS_PER_CREW), (query_x, exposure_array(query_rows))


def design_arrays(fit_rows, rosters, extras):
    """One forecast design's fitted Design (its fills fixed on the fitting rows), fitting matrix and query matrix.

    With no extras these are the 11 base columns that forecast_design returns by default."""
    (fit_x, *_), (query_x, _) = forecast_design(fit_rows, rosters, extras)
    return Design.fit(fit_rows, extras), fit_x, query_x


def scenario_distributions(fit_fraction, weights, query_customers):
    """Yield each query county's demand support and probabilities in crew-equivalents."""
    fractions, index = np.unique(fit_fraction, return_inverse=True)
    for county_weights, customers in zip(weights, query_customers, strict=True):
        mass = np.bincount(index, weights=county_weights, minlength=len(fractions))
        support = np.flatnonzero(mass > 0)
        yield fractions[support] * customers / CUSTOMERS_PER_CREW, mass[support]


def expected_loss_dispatch(distributions, budget=FLEET_BUDGET, shortage=SHORTAGE_COST, idle=IDLE_COST):
    """Exactly minimize summed county expected losses under a shared fleet.

    Each county's expected shortage and idle loss is convex and piecewise
    linear, with slope ``-shortage + (shortage + idle) * P(D <= z)`` just above
    ``z``. Filling the most negative slopes first is exact for this separable
    problem and stops at each county's critical fractile. Segments with equal
    slopes share whatever fleet remains in proportion to their lengths, so
    tied counties are treated alike regardless of roster order.
    """
    segments = []
    for county, (demand, probability) in enumerate(distributions):
        order = np.argsort(demand, kind="stable")
        demand, probability = np.asarray(demand)[order], np.asarray(probability)[order]
        probability = probability / probability.sum()
        cumulative, start = 0.0, 0.0
        for point, mass in zip(demand, probability):
            if point > start:
                slope = round(-shortage + (shortage + idle) * cumulative, 12)
                if slope < 0:
                    segments.append((slope, county, point - start))
                start = point
            cumulative += mass
    segments.sort()
    allocation = np.zeros(len(distributions))
    remaining = float(budget)
    for _, tied in groupby(segments, key=lambda segment: segment[0]):
        if remaining <= 0:
            break
        tied = list(tied)
        total = sum(length for _, _, length in tied)
        share = min(1.0, remaining / total)
        for _, county, length in tied:
            allocation[county] += share * length
        remaining -= share * total
    return allocation


def _solve_julia(distributions, offsets, candidates, julia):
    """Send one expected-loss LP per candidate and storm to the batch JuMP solver."""
    plans = np.full((candidates, offsets[-1]), np.nan)
    storms = len(offsets) - 1
    with TemporaryDirectory(prefix="crew-allocation-") as temporary:
        input_file = Path(temporary) / "scenarios.csv"
        output_file = Path(temporary) / "dispatch.csv"
        with input_file.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("problem_id", "county_index", "demand_crews", "weight"))
            for candidate in range(candidates):
                for storm_index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
                    problem_id = 1 + candidate * storms + storm_index
                    for county_index, (demand, mass) in enumerate(distributions[candidate][start:stop], 1):
                        writer.writerows((problem_id, county_index, d, m) for d, m in zip(demand, mass))
        subprocess.run([
            julia, "--startup-file=no", "--compiled-modules=existing", str(SOLVER),
            str(input_file), str(output_file), str(FLEET_BUDGET), str(SHORTAGE_COST), str(IDLE_COST),
        ], check=True)
        with output_file.open(newline="") as stream:
            for row in csv.DictReader(stream):
                problem_id, county = int(row["problem_id"]), int(row["county_index"])
                candidate, storm_index = divmod(problem_id - 1, storms)
                if not (0 <= candidate < candidates and 1 <= county <= offsets[storm_index + 1] - offsets[storm_index]):
                    raise ValueError(f"Unexpected dispatch key {(problem_id, county)}")
                index = offsets[storm_index] + county - 1
                if not np.isnan(plans[candidate, index]):
                    raise ValueError(f"Duplicate dispatch key {(problem_id, county)}")
                plans[candidate, index] = float(row["crews"])
    return plans


def solve_allocations(fit_fraction, weights, rosters, query_customers, solver="python", julia="julia"):
    """Solve one expected-loss allocation per candidate weight matrix and storm."""
    offsets = np.r_[0, np.cumsum([len(counties) for counties in rosters.values()])]
    distributions = [list(scenario_distributions(fit_fraction, matrix, query_customers)) for matrix in weights]
    if solver == "python":
        plans = np.array([
            np.concatenate([expected_loss_dispatch(candidate[start:stop])
                            for start, stop in zip(offsets[:-1], offsets[1:])])
            for candidate in distributions
        ])
    elif solver == "julia":
        plans = _solve_julia(distributions, offsets, len(weights), julia)
    else:
        raise ValueError(f"Unknown solver {solver!r}")
    if not np.isfinite(plans).all() or np.any(plans < -TOLERANCE):
        raise ValueError("Invalid or incomplete dispatch returned by solver")
    if np.any(np.add.reduceat(plans, offsets[:-1], axis=1) > FLEET_BUDGET + TOLERANCE):
        raise ValueError("Dispatch exceeds the shared fleet")
    return np.maximum(plans, 0)


def unconditional_dispatch(fit_crews, prior, rosters):
    """Covariate-free benchmark: every county gets the pooled storm-balanced distribution of excess demand."""
    counties = sum(len(roster) for roster in rosters.values())
    return solve_allocations(fit_crews, [np.tile(prior, (counties, 1))], rosters,
                             np.full(counties, float(CUSTOMERS_PER_CREW)))[0]


def size_only_dispatch(fit_fraction, prior, rosters, query_customers):
    """Give every county the pooled storm-balanced fraction distribution, scaled by its customers."""
    weights = np.tile(prior, (len(query_customers), 1))
    return solve_allocations(fit_fraction, [weights], rosters, query_customers)[0]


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


def ridge_fraction_forecast(fit_x, fit_fraction, prior, eligible_validation, query_x, parameters=None, design=None):
    """Fit Ridge on fractions, choosing alpha by validation RMSE in customers out unless given.

    ``design`` is the fitted Design behind ``fit_x`` and ``query_x``; the validation rows use it too, with the
    fitting rows' fills. The default is the 11-column base design.
    """
    fit = prepare_fit(fit_x, fit_fraction, prior)
    if parameters is None:
        val_x, val_y, val_weights = modeling_arrays(eligible_validation, design)
        val_n = exposure_array(eligible_validation)
        parameters = min(
            ({"alpha": alpha} for alpha in ALPHAS),
            key=lambda p: errors(val_y, np.minimum(fit("ridge", p).predict(val_x), 1) * val_n, val_weights)["rmse"],
        )
    return np.minimum(fit("ridge", parameters).predict(query_x), 1), parameters


def score_allocations(rosters, eligible, plans):
    """Evaluate eligible outcomes and construct a perfect-foresight dispatch."""
    observed = {(row["storm_id"], row["fips_code"]): capped_excess(row) for row in eligible}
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
              "max_overlapping_forecast_wind_kt", "customers_served")
    for i, row in enumerate(row for counties in rosters.values() for row in counties):
        is_scored = (row["storm_id"], row["fips_code"]) in scored
        yield {
            **{field: row[field] for field in fields},
            "observed_excess_customers_out": capped_excess(row) if is_scored else "",
            "scored": is_scored,
            "fleet_budget": FLEET_BUDGET,
            **{f"{name}_forecast_customers_out": forecast[i] for name, forecast in forecasts.items()},
            **{f"{name}_crews": plan[i] for name, plan in dispatch.items()},
        }


def run(input_path, output_dir, solver="python", julia="julia", design=None, features_path=None):
    """Select on validation loss, then refit once and score the held-out storms.

    By default the kNN, CART and random-forest plans use the adopted design's neighbor design and the Ridge point
    forecast its linear design, each filled from its fitting rows, and the summary records the design and its
    provenance; ``design="original"`` uses the 11 base columns. The budget and the size_only, unconditional and
    oracle policies are the same in either design. An output folder inside results/candidates is refused.
    """
    guard_outside_candidates(output_dir, "allocation_backtest")
    guard_output_dir(output_dir, design=design)
    forecast = forecast_entry(None, design)
    read_path = candidate_features_path(forecast, features_path)
    eligible, audit, _ = load_splits(input_path, read_path)
    rows = read_table(input_path, read_path)
    rosters = {split: group_rosters(rows, SPLIT_YEARS[split]) for split in ("validation", "test")}
    linear, neighbor = ((), ()) if forecast is None else (forecast.linear, forecast.neighbor)
    settings = [(name, parameters) for name, grid in GRIDS.items() for parameters in grid]
    policy_names = [*GRIDS, "ridge", "size_only", "unconditional"]

    print(f"Fitting and solving {len(settings)} candidates on the validation rosters", flush=True)
    # The fractions, storm weights, crews and customers do not depend on the design; the features do.
    (_, fractions, prior, crews), (_, validation_customers) = forecast_design(eligible["train"], rosters["validation"])
    neighbor_design, train_x, validation_x = design_arrays(eligible["train"], rosters["validation"], neighbor)
    views = feature_views(train_x, validation_x)
    weights = [fit_weights(name, parameters, views, fractions) for name, parameters in settings]
    plans = solve_allocations(fractions, weights, rosters["validation"], validation_customers, solver, julia)
    size_only = size_only_dispatch(fractions, prior, rosters["validation"], validation_customers)
    baseline = unconditional_dispatch(crews, prior, rosters["validation"])
    # Reproduce the forecast notebook's Ridge tuning on eligible validation rows.
    linear_design, linear_train_x, linear_validation_x = design_arrays(eligible["train"], rosters["validation"],
                                                                       linear)
    ridge_fraction, ridge_parameters = ridge_fraction_forecast(
        linear_train_x, fractions, prior, eligible["validation"], linear_validation_x, design=linear_design)
    ridge_plan = point_forecast_dispatch(ridge_fraction * validation_customers, rosters["validation"])
    validation, _ = score_allocations(
        rosters["validation"], eligible["validation"], np.vstack([plans, ridge_plan, size_only, baseline]),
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
    (_, fractions, prior, crews), (_, test_customers) = forecast_design(fit_rows, rosters["test"])
    neighbor_refit, refit_x, test_x = design_arrays(fit_rows, rosters["test"], neighbor)
    views = feature_views(refit_x, test_x)
    weights = [fit_weights(name, parameters, views, fractions) for name, parameters in selected_settings]
    plans = solve_allocations(fractions, weights, rosters["test"], test_customers, solver, julia)
    size_only = size_only_dispatch(fractions, prior, rosters["test"], test_customers)
    baseline = unconditional_dispatch(crews, prior, rosters["test"])
    linear_refit, linear_refit_x, linear_test_x = design_arrays(fit_rows, rosters["test"], linear)
    ridge_fraction, _ = ridge_fraction_forecast(linear_refit_x, fractions, prior, None, linear_test_x,
                                                ridge_parameters)
    ridge_forecast = ridge_fraction * test_customers
    ridge_plan = point_forecast_dispatch(ridge_forecast, rosters["test"])
    test, oracle_plan = score_allocations(
        rosters["test"], eligible["test"], np.vstack([plans, ridge_plan, size_only, baseline]),
    )
    test_losses, test_oracle = mean_scores(test)
    test_baseline = float(test_losses[-1])
    benchmarks = {
        "validation": {"unconditional_loss": validation_baseline, "oracle_loss": validation_oracle},
        "test": {"unconditional_loss": test_baseline, "oracle_loss": test_oracle},
    }
    report = {
        "assumptions": {"customers_per_crew": CUSTOMERS_PER_CREW, "fleet_budget": FLEET_BUDGET,
                        "shortage_cost": SHORTAGE_COST, "idle_cost": IDLE_COST, "solver": solver,
                        "scenarios": "neighbor fractions of customers out times the query county's customers served",
                        "unconditional": "covariate-free: the pooled storm-balanced distribution of excess demand "
                                         "for every county; the P = 0 anchor",
                        "size_only": "pooled storm-balanced fractions times each county's customers served",
                        "ties": "equal expected-loss slopes share the remaining fleet in proportion to segment length"},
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
        "selection_criterion": "storm-balanced validation RMSE in customers out",
        "validation_candidates": len(ALPHAS),
        "validation_weight_points": None,
        "validation_mean_realized_storm_loss": float(validation_losses[-3]),
        "validation_prescriptiveness": prescriptiveness(validation_losses[-3], validation_baseline, validation_oracle),
        "test_mean_realized_storm_loss": float(test_losses[-3]),
        "test_prescriptiveness": prescriptiveness(test_losses[-3], test_baseline, test_oracle),
    }
    if forecast is not None:
        validation_rows = [row for counties in rosters["validation"].values() for row in counties]
        test_rows = [row for counties in rosters["test"].values() for row in counties]
        report["design"] = adopted_design_record(
            feature_names={"linear": list(linear_design.feature_names),
                           "neighbor": list(neighbor_design.feature_names)},
            forecast_policies={"knn": "neighbor", "tree": "neighbor", "rf": "neighbor", "ridge": "linear"},
            unchanged=f"the {FLEET_BUDGET}-crew budget and the size_only, unconditional and oracle policies",
            fills={"train": {"linear": fill_report(linear_design, eligible["train"],
                                                   {"validation_roster": validation_rows,
                                                    "validation_eligible": eligible["validation"]}),
                             "neighbor": fill_report(neighbor_design, eligible["train"],
                                                     {"validation_roster": validation_rows})},
                   "train_and_validation": {"linear": fill_report(linear_refit, fit_rows, {"test_roster": test_rows}),
                                            "neighbor": fill_report(neighbor_refit, fit_rows,
                                                                    {"test_roster": test_rows})}})
        report["provenance"] = run_provenance(input_path, forecast, features_path)
    report["models"]["size_only"] = {
        "parameters": None,
        "validation_candidates": 1,
        "validation_weight_points": None,
        "validation_mean_realized_storm_loss": float(validation_losses[-2]),
        "validation_prescriptiveness": prescriptiveness(validation_losses[-2], validation_baseline, validation_oracle),
        "test_mean_realized_storm_loss": float(test_losses[-2]),
        "test_prescriptiveness": prescriptiveness(test_losses[-2], test_baseline, test_oracle),
    }
    storm_results = []
    for split, scores, indices in [
        ("validation", validation, [*selected_indices.values(), *range(len(settings), len(settings) + 3)]),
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
    forecasts = {name: (matrix @ fractions) * test_customers for name, matrix in zip(GRIDS, weights, strict=True)}
    forecasts["ridge"] = ridge_forecast
    dispatch = dict(zip(policy_names, [*plans, ridge_plan, size_only, baseline], strict=True))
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
    parser.add_argument("--solver", choices=("python", "julia"), default="python")
    parser.add_argument("--julia", default="julia", help="Julia executable with JuMP and Gurobi installed")
    add_design_arguments(parser, candidates=False)
    args = parser.parse_args()
    guard_outside_candidates(args.output_dir, "allocation_backtest")
    guard_output_dir(args.output_dir, design=requested_design(args))
    run(args.input, args.output_dir, args.solver, args.julia, design=requested_design(args),
        features_path=args.features)


if __name__ == "__main__":
    main()
