"""Compare squared error and PyEPO SPO+ on the same continuous crew problem.

Run from the project root with `python -m storm_join.spo_continuous`. Each
fitting block sets the knots from its own observed demands. Both models share
features, targets, initialization, optimizer, tuning grid, and exact oracle.

By default both models use the adopted design's linear features
(regression.ADOPTED_CANDIDATE, C3), with any fills fixed on each fitting
block's rows, and the summary records the design and its provenance, taken
when the run starts. ``--original`` uses the pre-adoption 11 base features and
keeps that run's format; it needs an --output-dir outside storm_join/results.
Like the backtest, the experiment refuses any output folder inside
results/candidates.
"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .allocation_backtest import (
    CUSTOMERS_PER_CREW, FLEET_BUDGET, IDLE_COST, SHORTAGE_COST, forecast_design,
    group_rosters, mean_scores, prescriptiveness, score_allocations, unconditional_dispatch,
)
from .neighbor_prediction import write_csv
from .regression import (
    RESULTS, SPLIT_YEARS, Design, add_design_arguments, adopted_design_record, candidate_features_path,
    capped_excess, fill_report, forecast_entry, guard_output_dir, guard_outside_candidates, load_splits, read_table,
    requested_design, run_provenance, storm_weights,
)
from .spo_continuous_oracle import ContinuousCrewOracle
from .spo_plus import fit_scaler, fleet_regimes, loss_groups, recorded_environment


METHODS = ("mse", "spo_plus")
# Small steps relative to the 1/100 label scale: larger Adam steps sent the SPO+ surrogate far above its
# starting value, and the old selections fell inside that transient.
LEARNING_RATES = (1e-4, 3e-4)
L2_PENALTIES = (0.0,)
CHECKPOINTS = (64, 128, 256, 512)
COST_SCALE = SHORTAGE_COST * FLEET_BUDGET
SEED = 0


def fitting_knots(eligible):
    """Place a knot at each fitting demand within the feasible crew range."""
    demand = np.array([capped_excess(row) for row in eligible]) / CUSTOMERS_PER_CREW
    return np.unique(np.r_[0.0, np.minimum(demand, FLEET_BUDGET), FLEET_BUDGET])


def target_costs(rosters, eligible, knots):
    """Encode normalized loss changes, with zero score contributions for missing outcomes."""
    observed = {(row["storm_id"], row["fips_code"]): capped_excess(row) for row in eligible}
    targets = []
    for storm, rows in rosters.items():
        peak = np.array([observed.get((storm, row["fips_code"]), np.nan) for row in rows])
        demand = peak[:, None] / CUSTOMERS_PER_CREW
        shortage = SHORTAGE_COST * (np.maximum(demand - knots, 0) - demand)
        idle = IDLE_COST * np.maximum(knots - demand, 0)
        targets.append(np.where(np.isfinite(demand), (shortage + idle) / COST_SCALE, 0))
    return targets


@dataclass
class ForecastBlock:
    """A forecast-time county roster with an oracle keyed by storm roster size."""

    rosters: dict
    features: np.ndarray
    offsets: np.ndarray
    oracles: dict
    knots: np.ndarray

    @classmethod
    def build(cls, rosters, knots, oracles, stack, design=Design()):
        """Share each fixed feasible set between the two models and splits.

        ``design`` gives the features, with any fills fixed on its fitting rows; the default is the 11 base
        columns.
        """
        for rows in rosters.values():
            n = len(rows)
            if n not in oracles:
                oracle = ContinuousCrewOracle(n, knots)
                if hasattr(oracle, "close"):
                    stack.callback(oracle.close)
                oracles[n] = oracle
        return cls(
            rosters, np.vstack([design.matrix(rows) for rows in rosters.values()]),
            np.r_[0, np.cumsum([len(rows) for rows in rosters.values()])], oracles, knots,
        )

    def allocate(self, predicted_cost):
        """Decode continuous allocations from adjacent breakpoint weights."""
        allocation = np.empty(len(self.features))
        for start, stop in zip(self.offsets[:-1], self.offsets[1:]):
            oracle = self.oracles[stop - start]
            oracle.setObj(predicted_cost[start:stop].ravel())
            weights, _ = oracle.solve()
            allocation[start:stop] = np.asarray(weights).reshape(stop - start, -1) @ self.knots
        if np.any(allocation < -1e-7) or np.any(np.add.reduceat(allocation, self.offsets[:-1]) > FLEET_BUDGET + 1e-7):
            raise ValueError("Continuous oracle returned an infeasible crew plan")
        return allocation


@dataclass
class FittingBlock(ForecastBlock):
    """Store exact training costs and their optimizer solutions for PyEPO."""

    costs: list
    solutions: list
    objectives: list
    labeled: np.ndarray

    @classmethod
    def from_rosters(cls, rosters, eligible, knots, oracles, stack, design=Design()):
        """Label each full fitting roster, keeping unknown outcomes out of scored loss."""
        active_storms = {row["storm_id"] for row in eligible}
        fit_rosters = {storm: rows for storm, rows in rosters.items() if storm in active_storms}
        block = ForecastBlock.build(fit_rosters, knots, oracles, stack, design)
        keys = {(row["storm_id"], row["fips_code"]) for row in eligible}
        labeled = np.array([(storm, row["fips_code"]) in keys for storm, rows in fit_rosters.items() for row in rows])
        costs = target_costs(fit_rosters, eligible, knots)
        solutions, objectives = [], []
        for cost in costs:
            oracle = oracles[len(cost)]
            oracle.setObj(cost.ravel())
            solution, objective = oracle.solve()
            solutions.append(solution)
            objectives.append(objective)
        return cls(**vars(block), costs=costs, solutions=solutions, objectives=objectives, labeled=labeled)


def predict_cost(model, features):
    """Anchor zero allocation at zero incremental cost for both predictors."""
    return torch.nn.functional.pad(model(features), (1, 0))


def dispatch(model, scaler, query):
    """Predict and solve without passing the eligibility mask to the model."""
    with torch.no_grad():
        features = torch.as_tensor(scaler.transform(query.features), dtype=torch.float32)
        return query.allocate(predict_cost(model, features).numpy())


def train_model(method, fitting, scaler, parameters, checkpoints, validation=None):
    """Optimize one training objective and retain each scored checkpoint."""
    features = torch.as_tensor(scaler.transform(fitting.features), dtype=torch.float32)
    targets = torch.as_tensor(np.vstack(fitting.costs), dtype=torch.float32)
    storms = [storm for storm, rows in fitting.rosters.items() for _ in rows]
    weights = torch.as_tensor(storm_weights(storms), dtype=torch.float32)
    # Start from the covariate-free profile: the storm-balanced mean over labeled rows only.
    labeled_weights = torch.as_tensor(storm_weights(np.asarray(storms)[fitting.labeled].tolist()), dtype=torch.float32)
    model = torch.nn.Linear(features.shape[1], targets.shape[1] - 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(labeled_weights @ targets[torch.as_tensor(fitting.labeled), 1:])
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters["learning_rate"])

    if method == "mse":
        def loss_for(prediction):
            return weights @ (prediction[:, 1:] - targets[:, 1:]).square().mean(dim=1)
    elif method == "spo_plus":
        groups = loss_groups(fitting)

        def loss_for(prediction):
            return sum(
                loss(prediction[indices].reshape(len(indices), -1), cost, solution, objective)
                for indices, cost, solution, objective, loss in groups
            ) / len(fitting.rosters)
    else:
        raise ValueError(f"Unknown training loss {method}")

    def objective_terms():
        training_loss = loss_for(predict_cost(model, features))
        return training_loss, training_loss + parameters["l2"] * model.weight.square().mean() / 2

    def record(steps, training_loss, objective):
        history.append({"model": method, **parameters, "steps": steps,
                        "training_loss": float(training_loss.detach()),
                        "regularized_objective": float(objective.detach())})

    history, candidates = [], []
    for epoch in range(1, max(checkpoints) + 1):
        optimizer.zero_grad()
        training_loss, objective = objective_terms()
        if not torch.isfinite(objective):
            raise ValueError(f"Non-finite {method} training objective")
        record(epoch - 1, training_loss, objective)  # the model these losses describe has taken epoch - 1 steps
        objective.backward()
        optimizer.step()
        if epoch == max(checkpoints):
            with torch.no_grad():
                record(epoch, *objective_terms())
        if validation is not None and epoch in checkpoints:
            query, eligible = validation
            plan = dispatch(model, scaler, query)
            scores, _ = score_allocations(query.rosters, eligible, plan[None, :])
            loss, _ = mean_scores(scores)
            candidates.append((
                {"model": method, **parameters, "epochs": epoch, "mean_realized_storm_loss": float(loss[0])},
                plan,
            ))
    return model, history, candidates


def evaluate(query, eligible, plans, prior):
    """Score physical continuous dispatches with common unconditional and oracle losses."""
    scores, _ = score_allocations(query.rosters, eligible, np.array([*(plans[name] for name in METHODS), prior]))
    means, oracle = mean_scores(scores)
    return scores, means, oracle


def trained_checkpoints(method, runs):
    """Pool a method's checkpoints over its training runs, keeping only trained SPO+ checkpoints.

    ``runs`` holds one (training curve, scored checkpoints) pair per learning
    rate and penalty. An SPO+ checkpoint whose surrogate is not below its run's
    starting value is not a trained model, so it is dropped. Only if no run
    produced one is the last checkpoint of the run with the lowest final
    surrogate kept, marked, so the comparison still runs.
    """
    def marked(row, flag):
        return {**row, "surrogate_not_below_start": flag}

    if method != "spo_plus":
        return [(marked(row, False), plan) for _, scored in runs for row, plan in scored]
    kept = []
    for curve, scored in runs:
        loss_after = {row["steps"]: row["training_loss"] for row in curve}
        kept += [(marked(row, False), plan) for row, plan in scored if loss_after[row["epochs"]] < loss_after[0]]
    if kept:
        return kept
    _, scored = min(runs, key=lambda run: run[0][-1]["training_loss"])
    row, plan = scored[-1]
    return [(marked(row, True), plan)]


def compare(input_path, design=None, features_path=None):
    """Tune chronologically on validation and evaluate the frozen refits on test.

    By default both models use the adopted design's linear features, ``design="original"`` the 11 base columns.
    Returns the summary and the rows of the validation grid, the training history and the storm losses. The
    provenance of a run on the adopted design is taken before any work, so a commit or an edit during the run is
    not credited to it.
    """
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    forecast = forecast_entry(None, design)
    read_path = candidate_features_path(forecast, features_path)
    provenance = None if forecast is None else run_provenance(input_path, forecast, read_path)
    linear = () if forecast is None else forecast.linear
    eligible, audit, _ = load_splits(input_path, read_path)
    table = read_table(input_path, read_path)
    rosters = {split: group_rosters(table, years) for split, years in SPLIT_YEARS.items()}
    linear_train = Design.fit(eligible["train"], linear)
    (_, _, train_prior, train_crews), _ = forecast_design(eligible["train"], rosters["validation"])
    train_knots = fitting_knots(eligible["train"])
    grid_rows, history, selected, validation_plans = [], [], {}, {}
    with ExitStack() as stack:
        oracles = {}
        fitting = FittingBlock.from_rosters(rosters["train"], eligible["train"], train_knots, oracles, stack,
                                            linear_train)
        train_rows = [row for rows in fitting.rosters.values() for row in rows]
        scaler = fit_scaler(fitting)
        query = ForecastBlock.build(rosters["validation"], train_knots, oracles, stack, linear_train)
        for method in METHODS:
            runs = []
            for rate in LEARNING_RATES:
                for penalty in L2_PENALTIES:
                    parameters = {"learning_rate": rate, "l2": penalty}
                    _, curve, scored = train_model(method, fitting, scaler, parameters, CHECKPOINTS,
                                                   validation=(query, eligible["validation"]))
                    runs.append((curve, scored))
                    history.extend({"phase": "selection", **row} for row in curve)
                    print(f"{method} {parameters}: " + ", ".join(
                        f'{row["epochs"]} epochs = {row["mean_realized_storm_loss"]:.5f}' for row, _ in scored
                    ), flush=True)
            candidates = trained_checkpoints(method, runs)
            chosen, plan = min(candidates, key=lambda item: item[0]["mean_realized_storm_loss"])
            selected[method] = {key: chosen[key] for key in ("learning_rate", "l2", "epochs",
                                                              "surrogate_not_below_start")}
            validation_plans[method] = plan
            grid_rows.extend({**row, "selected": row is chosen} for row, _ in candidates)
        validation = evaluate(query, eligible["validation"], validation_plans,
                              unconditional_dispatch(train_crews, train_prior, query.rosters))

    refit_labels = eligible["train"] + eligible["validation"]
    linear_refit = Design.fit(refit_labels, linear)
    (_, _, refit_prior, refit_crews), _ = forecast_design(refit_labels, rosters["test"])
    refit_knots = fitting_knots(refit_labels)
    refit_rosters = {**rosters["train"], **rosters["validation"]}
    estimates, test_plans = {}, {}
    with ExitStack() as stack:
        oracles = {}
        fitting = FittingBlock.from_rosters(refit_rosters, refit_labels, refit_knots, oracles, stack, linear_refit)
        refit_rows = [row for rows in fitting.rosters.values() for row in rows]
        scaler = fit_scaler(fitting)
        query = ForecastBlock.build(rosters["test"], refit_knots, oracles, stack, linear_refit)
        for method in METHODS:
            parameters = selected[method]
            print(f"Refitting {method} with {parameters}", flush=True)
            fit_parameters = {key: parameters[key] for key in ("learning_rate", "l2")}
            model, curve, _ = train_model(method, fitting, scaler, fit_parameters, (parameters["epochs"],))
            history.extend({"phase": "refit", **row} for row in curve)
            test_plans[method] = dispatch(model, scaler, query)
            estimates[method] = {"coefficients": model.weight.detach().numpy().tolist(),
                                 "intercepts": model.bias.detach().numpy().tolist()}
        test = evaluate(query, eligible["test"], test_plans,
                        unconditional_dispatch(refit_crews, refit_prior, query.rosters))

    evaluations = {"validation": validation, "test": test}
    report = {
        "assumptions": {"fleet_budget": FLEET_BUDGET, "shortage_cost": SHORTAGE_COST,
                        "idle_cost": IDLE_COST, "customers_per_crew": CUSTOMERS_PER_CREW, "cost_scale": COST_SCALE},
        "splits": audit,
        "environment": recorded_environment(("torch", "pyepo", "numpy", "numba", "scipy", "gurobipy")),
        "seed": SEED,
        "fitting_knots": {"train": train_knots.tolist(), "refit": refit_knots.tolist()},
        "benchmarks": {split: {"unconditional_loss": float(means[-1]), "oracle_loss": oracle}
                       for split, (_, means, oracle) in evaluations.items()},
        "models": {},
        "linear_model": {"feature_names": list(linear_refit.feature_names), "feature_mean": scaler.mean_.tolist(),
                         "feature_scale": scaler.scale_.tolist(), "estimates": estimates},
    }
    for i, method in enumerate(METHODS):
        report["models"][method] = {"parameters": selected[method]}
        for split, (_, means, oracle) in evaluations.items():
            report["models"][method][f"{split}_mean_realized_storm_loss"] = float(means[i])
            report["models"][method][f"{split}_prescriptiveness"] = prescriptiveness(means[i], means[-1], oracle)
    # Its perfect-foresight loss is positive exactly when scored demand exceeds the fleet.
    report["by_fleet_regime"] = {split: fleet_regimes(scores, (*METHODS, "unconditional"), oracle_key="oracle_loss")
                                 for split, (scores, _, _) in evaluations.items()}
    if forecast is not None:
        validation_rows = [row for rows in rosters["validation"].values() for row in rows]
        test_rows = [row for rows in rosters["test"].values() for row in rows]
        report["design"] = adopted_design_record(
            feature_names={"linear": list(linear_train.feature_names)},
            forecast_policies={"mse": "linear", "spo_plus": "linear"},
            unchanged=f"the {FLEET_BUDGET}-crew budget, the continuous crew problem and the unconditional and "
                      "oracle policies",
            fills={"train": {"linear": fill_report(linear_train, eligible["train"],
                                                   {"train_roster": train_rows, "validation_roster": validation_rows})},
                   "train_and_validation": {"linear": fill_report(linear_refit, refit_labels,
                                                                  {"refit_roster": refit_rows,
                                                                   "test_roster": test_rows})}})
        report["provenance"] = provenance

    storm_rows = []
    for split, (scores, _, _) in evaluations.items():
        for score in scores:
            losses = score.pop("losses")
            storm_rows.append({
                "split": split, **score,
                **{f"{name}_loss": None if losses is None else float(losses[i])
                   for i, name in enumerate((*METHODS, "unconditional"))},
            })
    return report, grid_rows, history, storm_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    add_design_arguments(parser, candidates=False)
    args = parser.parse_args()
    guard_outside_candidates(args.output_dir, "spo_continuous")
    guard_output_dir(args.output_dir, design=requested_design(args))
    report, grid, history, storms = compare(args.input, design=requested_design(args), features_path=args.features)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "spo_continuous_validation.csv", grid)
    write_csv(args.output_dir / "spo_continuous_training.csv", history)
    write_csv(args.output_dir / "spo_continuous_storms.csv", storms)
    (args.output_dir / "spo_continuous_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
