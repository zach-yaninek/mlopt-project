"""Train a shared linear marginal-cost model with PyEPO's actual SPO+ loss.

Run `python -m storm_join.spo_plus` from the project root. All policies in
this comparison allocate on the same quarter-crew grid. Historical reporting
eligibility masks the scored loss, and is never a model input.

The experiment compares loss functions on one forecast design. By default
that is the adopted design (regression.ADOPTED_CANDIDATE, C3), as in the
fixed-split backtest: the kNN, CART and random-forest comparators use its
neighbor design, and Ridge, least squares and SPO+ its linear design, each
filled from its own fitting rows. The summary then records the design and its
provenance, taken when the run starts. ``--original`` runs the pre-adoption 11
base features for every model and keeps that run's format; it needs an
--output-dir outside storm_join/results. Like the backtest, the experiment
takes no part in the pre-registered evaluation and refuses any output folder
inside results/candidates.
"""

import argparse
import contextlib
import copy
import io
import json
import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from pyepo.func import SPOPlus
from sklearn.preprocessing import StandardScaler

from .allocation_backtest import (
    CUSTOMERS_PER_CREW, FLEET_BUDGET, IDLE_COST, SHORTAGE_COST, design_arrays, forecast_design, group_rosters,
    mean_scores, point_forecast_dispatch, prescriptiveness, ridge_fraction_forecast, score_allocations,
)
from .neighbor_prediction import GRIDS, feature_views, fit_weights, write_csv
from .regression import (
    RESULTS, SPLIT_YEARS, Design, add_design_arguments, adopted_design_record, candidate_features_path,
    capped_excess, fill_report, forecast_entry, guard_output_dir, guard_outside_candidates, load_splits,
    modeling_arrays, read_table, requested_design, run_provenance, storm_weights,
)
from .spo_oracle import CrewGridOracle, marginal_costs


STEP = 0.25
# SPO+ settings are fixed in advance rather than picked from many checkpoints on few validation storms:
# Adam at 0.003 without an L2 penalty, trained until the surrogate stops improving.
TRAINING = {"learning_rate": 0.003, "l2": 0.0}
MAX_EPOCHS = 600
PATIENCE = 30
MIN_IMPROVEMENT = 1e-3
REPORTED_CHECKPOINTS = (50, 100, 200, 400)
SEED = 0
POLICIES = ("knn", "tree", "rf", "ridge", "least_squares", "spo_plus", "size_only", "unconditional")
COSTS = {"budget": FLEET_BUDGET, "step": STEP, "shortage_cost": SHORTAGE_COST, "idle_cost": IDLE_COST}


def recorded_environment(packages):
    """Record the interpreter, platform, and package versions behind a run; missing packages are None."""
    versions = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), **versions}


@dataclass
class DecisionBlock:
    """A chronological block of full forecast rosters and partial score labels."""

    rosters: dict
    eligible: list
    features: np.ndarray
    offsets: np.ndarray
    costs: list
    solutions: list
    objectives: list
    base_losses: list
    oracles: dict
    labeled: np.ndarray

    @classmethod
    def build(cls, rosters, eligible, design=Design()):
        """Create fixed-grid cost labels without changing any forecast roster.

        ``design`` gives the linear models' features, with any fills fixed on the rows it was fitted on; the
        default is the 11 base columns.
        """
        observed = {(row["storm_id"], row["fips_code"]): float(capped_excess(row)) for row in eligible}
        features, costs, solutions, objectives, base_losses, sizes, labeled = [], [], [], [], [], [], []
        oracles = {}
        for storm, counties in rosters.items():
            n = len(counties)
            sizes.append(n)
            features.extend(design.matrix(counties))
            peak = np.array([observed.get((storm, row["fips_code"]), np.nan) for row in counties])
            labeled.extend(np.isfinite(peak))
            demand = peak / CUSTOMERS_PER_CREW
            cost = marginal_costs(demand, np.isfinite(peak), **COSTS)
            oracle = oracles.setdefault(n, CrewGridOracle(n, budget=FLEET_BUDGET, step=STEP))
            oracle.setObj(cost.ravel())
            solution, objective = oracle.solve()
            costs.append(cost)
            solutions.append(solution)
            objectives.append(objective)
            base_losses.append(float(SHORTAGE_COST * np.nansum(demand)))
        return cls(rosters, eligible, np.asarray(features), np.r_[0, np.cumsum(sizes)],
                   costs, solutions, objectives, base_losses, oracles, np.array(labeled, dtype=bool))

    def allocate(self, costs, reference=None):
        """Solve the deployment problem using predicted coefficients only."""
        allocation = np.zeros(len(self.features))
        for i, (start, stop) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            oracle = self.oracles[stop - start]
            oracle.setObj(costs[start:stop].ravel())
            solution, _ = oracle.solve(reference=None if reference is None else reference[start:stop])
            allocation[start:stop] = solution.reshape(stop - start, -1).sum(axis=1) * STEP
        return allocation

    def score(self, plans):
        """Report actual shortage/idle loss and the oracle on the common grid."""
        scores, _ = score_allocations(self.rosters, self.eligible, np.atleast_2d(plans))
        for i, score in enumerate(scores):
            score["continuous_oracle_loss"] = score["oracle_loss"]
            if score["scored_counties"]:
                score["oracle_loss"] = self.base_losses[i] + self.objectives[i]
                if score["oracle_loss"] < score["continuous_oracle_loss"] - 1e-7:
                    raise ValueError("The grid oracle cannot outperform the continuous oracle")
                if np.any(score["losses"] < score["oracle_loss"] - 1e-6):
                    raise ValueError("A grid policy cannot outperform the grid oracle")
        return scores


def fit_scaler(block):
    """Give every fitting storm equal total weight in feature scaling."""
    storms = [storm for storm, rows in block.rosters.items() for _ in rows]
    return StandardScaler().fit(block.features, sample_weight=storm_weights(storms))


def loss_groups(block):
    """Batch equal roster sizes through fixed-dimensional PyEPO loss modules."""
    groups = {}
    for i, (start, stop) in enumerate(zip(block.offsets[:-1], block.offsets[1:])):
        groups.setdefault(stop - start, []).append(i)
    result = []
    for n, indices in groups.items():
        row_indices = np.array([np.arange(block.offsets[i], block.offsets[i + 1]) for i in indices])
        with contextlib.redirect_stdout(io.StringIO()):
            loss = SPOPlus(block.oracles[n], processes=1, reduction="sum", solve_ratio=1)
        result.append((
            torch.as_tensor(row_indices),
            torch.as_tensor(np.array([block.costs[i].ravel() for i in indices]), dtype=torch.float32),
            torch.as_tensor(np.array([block.solutions[i] for i in indices]), dtype=torch.float32),
            torch.as_tensor(np.array([block.objectives[i] for i in indices])[:, None], dtype=torch.float32),
            loss,
        ))
    return result


def unconditional_profile(prior, crews):
    """The covariate-free policy's marginal costs, rounded as the float32 linear model stores them."""
    return (prior @ marginal_costs(crews, **COSTS)).astype(np.float32).astype(float)


def initialize_linear(eligible, features):
    """Start at the unconditional policy: zero weights on ``features`` inputs and the storm-balanced
    marginal-cost profile as intercepts."""
    torch.manual_seed(SEED)
    model = torch.nn.Linear(features, int(FLEET_BUDGET / STEP))
    _, target, weights = modeling_arrays(eligible)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.copy_(torch.as_tensor(unconditional_profile(weights, target / CUSTOMERS_PER_CREW),
                                         dtype=torch.float32))
    return model


def converged(history):
    """True once the surrogate has fallen below its start and the last PATIENCE steps improve it by under 0.1%.

    A surrogate still above its starting value is in Adam's early transient,
    not at convergence, so training continues to the cap.
    """
    losses = [row["spo_plus_loss"] for row in history]
    if len(losses) <= PATIENCE or min(losses) >= losses[0]:
        return False
    earlier, recent = min(losses[:-PATIENCE]), min(losses[-PATIENCE:])
    return recent >= earlier - MIN_IMPROVEMENT * max(abs(earlier), 1e-12)


def train_linear(block, eligible, parameters, max_epochs=None, query=None, checkpoints=()):
    """Full-batch SPO+ with Adam until the surrogate stops improving, scoring ``checkpoints`` on ``query``.

    Stops after ``max_epochs`` steps at most (MAX_EPOCHS by default) and
    returns the iterate with the lowest surrogate. Returns the model, its
    scaler, the surrogate after every step, a record of the steps taken, the
    best step and what stopped training, and checkpoint scores.
    """
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    scaler = fit_scaler(block)
    features = torch.as_tensor(scaler.transform(block.features), dtype=torch.float32)
    model = initialize_linear(eligible, block.features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters["learning_rate"])
    groups = loss_groups(block)

    def objective_terms():
        prediction = model(features)
        surrogate = sum(
            loss(prediction[indices].reshape(len(indices), -1), cost, solution, objective)
            for indices, cost, solution, objective, loss in groups
        ) / (len(block.rosters) * FLEET_BUDGET)
        return surrogate, surrogate + parameters["l2"] * model.weight.square().sum() / 2

    def record(steps, surrogate, objective):
        history.append({**parameters, "steps": steps, "spo_plus_loss": float(surrogate.detach()),
                        "regularized_objective": float(objective.detach())})
        if best["loss"] is None or history[-1]["spo_plus_loss"] < best["loss"]:
            best.update(loss=history[-1]["spo_plus_loss"], steps=steps, state=copy.deepcopy(model.state_dict()))

    history, checkpoint_results, steps = [], [], 0
    best = {"loss": None, "steps": 0, "state": None}
    while steps < max_epochs and not converged(history):
        optimizer.zero_grad()
        surrogate, objective = objective_terms()
        if not torch.isfinite(objective):
            raise ValueError("Non-finite SPO+ training objective")
        record(steps, surrogate, objective)  # the model these losses describe has taken `steps` steps
        objective.backward()
        optimizer.step()
        steps += 1
        if query is not None and steps in checkpoints:
            loss, _ = mean_scores(query.score(linear_dispatch(model, scaler, query)))
            checkpoint_results.append({**parameters, "epochs": steps, "mean_realized_storm_loss": float(loss[0])})
    stopped_by = "rule" if converged(history) else "cap"
    with torch.no_grad():
        record(steps, *objective_terms())
    model.load_state_dict(best["state"])
    training = {"steps_taken": steps, "best_steps": best["steps"], "stopped_by": stopped_by}
    return model, scaler, history, training, checkpoint_results


def least_squares_costs(block):
    """Storm-weighted least squares of every marginal crew cost on standardized features, labeled rows only.

    Squared error on the cost curve is minimized by E[c | x], which is all the linear decision needs, so this
    is the consistent estimate-then-optimize comparator for SPO+ with the same features and outputs.
    """
    scaler = fit_scaler(block)
    rows = block.labeled
    design = np.column_stack([np.ones(int(rows.sum())), scaler.transform(block.features[rows])])
    storms = np.array([storm for storm, counties in block.rosters.items() for _ in counties])[rows]
    root = np.sqrt(storm_weights(storms.tolist()))[:, None]
    coefficients, *_ = np.linalg.lstsq(root * design, root * np.vstack(block.costs)[rows], rcond=None)
    return scaler, coefficients


def least_squares_dispatch(scaler, coefficients, block):
    """Allocate with the least-squares cost predictions."""
    design = np.column_stack([np.ones(len(block.features)), scaler.transform(block.features)])
    return block.allocate(design @ coefficients)


def fleet_regimes(scores, names, oracle_key="continuous_oracle_loss"):
    """P by policy over storms where the fleet binds (scored demand above it) and where it is slack.

    The continuous perfect-foresight loss under ``oracle_key`` is positive exactly when scored demand exceeds
    the fleet. The last name is the covariate-free benchmark that P is measured against.
    """
    regimes = {}
    for regime, keep in (("binding", lambda score: score[oracle_key] > 0),
                         ("slack", lambda score: score[oracle_key] == 0)):
        chosen = [score for score in scores if score["scored_counties"] and keep(score)]
        if not chosen:
            regimes[regime] = {"storms": 0}
            continue
        losses = np.mean([score["losses"] for score in chosen], axis=0)
        oracle = float(np.mean([score["oracle_loss"] for score in chosen]))
        regimes[regime] = {"storms": len(chosen), **{
            name: prescriptiveness(losses[i], losses[-1], oracle) for i, name in enumerate(names)}}
    return regimes


def linear_dispatch(model, scaler, block):
    """Apply the fitted linear coefficients without consulting outcome masks."""
    with torch.no_grad():
        cost = model(torch.as_tensor(scaler.transform(block.features), dtype=torch.float32)).numpy()
    return block.allocate(cost)


def expected_marginal_costs(weights, fractions, customers):
    """Average marginal crew costs over each county's scenarios, scaled to its customers."""
    costs = np.empty((len(weights), int(round(FLEET_BUDGET / STEP))))
    for row, (county_weights, served) in enumerate(zip(weights, customers, strict=True)):
        support = np.flatnonzero(county_weights > 0)
        demand = fractions[support] * served / CUSTOMERS_PER_CREW
        costs[row] = county_weights[support] @ marginal_costs(demand, **COSTS)
    return costs


def weight_dispatch(weights, fractions, customers, block):
    """Optimize each conditional empirical distribution on the crew grid."""
    return block.allocate(expected_marginal_costs(weights, fractions, customers))


def size_only_grid_dispatch(prior, fractions, customers, block):
    """Apply the pooled storm-balanced fraction distribution, scaled by customers, to every county on the grid."""
    return weight_dispatch(np.tile(prior, (len(customers), 1)), fractions, customers, block)


def unconditional_grid_dispatch(prior, crews, block):
    """Covariate-free benchmark: every county gets the pooled storm-balanced distribution of excess demand.

    It uses exactly the costs an untrained SPO+ model predicts, so that model scores P = 0.
    """
    return block.allocate(np.tile(unconditional_profile(prior, crews), (len(block.features), 1)))


def ridge_dispatch(forecast, block):
    """Retain Ridge's proportional tie rule as closely as the grid permits."""
    profiles = marginal_costs(forecast / CUSTOMERS_PER_CREW, **COSTS)
    reference = point_forecast_dispatch(forecast, block.rosters)
    return block.allocate(profiles, reference=reference)


def run(input_path, output_dir, design=None, features_path=None):
    """Tune all policies on the common grid and refit before testing once.

    By default every forecast uses the adopted design: its neighbor design for kNN, CART and the random forest,
    its linear design for Ridge, least squares and SPO+, each filled from its own fitting rows.
    ``design="original"`` uses the 11 base columns throughout. The grid, the budget and the size_only,
    unconditional and oracle policies are the same in either design. The provenance of a run on the adopted design
    is taken before any work, so a commit or an edit during the run is not credited to it. An output folder inside
    results/candidates is refused.
    """
    guard_outside_candidates(output_dir, "spo_plus")
    guard_output_dir(output_dir, design=design)
    torch.set_num_threads(1)
    np.random.seed(SEED)
    forecast = forecast_entry(None, design)
    read_path = candidate_features_path(forecast, features_path)
    provenance = None if forecast is None else run_provenance(input_path, forecast, read_path)
    linear, neighbor = ((), ()) if forecast is None else (forecast.linear, forecast.neighbor)
    eligible, audit, _ = load_splits(input_path, read_path)
    table = read_table(input_path, read_path)
    rosters = {split: group_rosters(table, years) for split, years in SPLIT_YEARS.items()}
    # These guards cover all query counties, including those without usable labels.
    linear_train, linear_fit_x, linear_query_x = design_arrays(eligible["train"], rosters["validation"], linear)
    neighbor_train, fit_x, query_x = design_arrays(eligible["train"], rosters["validation"], neighbor)
    training_storms = {row["storm_id"] for row in eligible["train"]}
    train = DecisionBlock.build(
        {storm: rows for storm, rows in rosters["train"].items() if storm in training_storms}, eligible["train"],
        linear_train,
    )
    validation = DecisionBlock.build(rosters["validation"], eligible["validation"], linear_train)

    # The fractions, storm weights, crews and customers do not depend on the design; the features do.
    (_, fractions, prior, crews), (_, customers) = forecast_design(eligible["train"], validation.rosters)
    views = feature_views(fit_x, query_x)
    cohort_candidates, selected, validation_plans, support = [], {}, {}, {}
    print("Tuning the cohort on the common quarter-crew grid", flush=True)
    for name, grid in GRIDS.items():
        best = float("inf")
        for parameters in grid:
            weights = fit_weights(name, parameters, views, fractions)
            plan = weight_dispatch(weights, fractions, customers, validation)
            loss, _ = mean_scores(validation.score(plan))
            cohort_candidates.append({"model": name, "parameters": json.dumps(parameters, sort_keys=True),
                                      "mean_realized_storm_loss": float(loss[0])})
            if loss[0] < best - 1e-8:
                best = loss[0]
                selected[name] = parameters
                validation_plans[name] = plan
                count = np.count_nonzero(weights > 0, axis=1)
                support[name] = {"min": int(count.min()), "median": float(np.median(count)), "max": int(count.max())}
    ridge_fraction, selected["ridge"] = ridge_fraction_forecast(
        linear_fit_x, fractions, prior, eligible["validation"], linear_query_x, design=linear_train)
    validation_plans["ridge"] = ridge_dispatch(ridge_fraction * customers, validation)
    validation_plans["size_only"] = size_only_grid_dispatch(prior, fractions, customers, validation)
    validation_plans["unconditional"] = unconditional_grid_dispatch(prior, crews, validation)
    selected["size_only"] = None

    scaler_ls, coefficients = least_squares_costs(train)
    validation_plans["least_squares"] = least_squares_dispatch(scaler_ls, coefficients, validation)
    selected["least_squares"] = None
    print(f"Training SPO+ with {TRAINING} until the surrogate stops improving", flush=True)
    model, scaler, history, training, checkpoints = train_linear(
        train, eligible["train"], TRAINING, query=validation, checkpoints=REPORTED_CHECKPOINTS)
    selected["spo_plus"] = {**TRAINING, **training}
    validation_plans["spo_plus"] = linear_dispatch(model, scaler, validation)
    validation_scores = validation.score(np.array([validation_plans[name] for name in POLICIES]))
    validation_losses, validation_oracle = mean_scores(validation_scores)
    train_validation_rows = eligible["train"] + eligible["validation"]
    linear_refit = Design.fit(train_validation_rows, linear)
    refit_storms = {row["storm_id"] for row in train_validation_rows}
    refit = DecisionBlock.build(
        {storm: rows for split in ("train", "validation") for storm, rows in rosters[split].items()
         if storm in refit_storms}, train_validation_rows, linear_refit,
    )
    print(f"Refitting SPO+ on {len(refit.rosters)} storms until the surrogate stops improving", flush=True)
    model, scaler, final_history, refit_training, _ = train_linear(refit, train_validation_rows, TRAINING)
    scaler_ls, coefficients = least_squares_costs(refit)

    # Test outcomes are used only after all settings and refit epochs are fixed.
    (_, fractions, prior, crews), (_, customers) = forecast_design(train_validation_rows, rosters["test"])
    neighbor_refit, fit_x, query_x = design_arrays(train_validation_rows, rosters["test"], neighbor)
    _, linear_fit_x, linear_query_x = design_arrays(train_validation_rows, rosters["test"], linear)
    test = DecisionBlock.build(rosters["test"], eligible["test"], linear_refit)
    views = feature_views(fit_x, query_x)
    test_plans = {
        name: weight_dispatch(fit_weights(name, selected[name], views, fractions), fractions, customers, test)
        for name in GRIDS
    }
    ridge_fraction, _ = ridge_fraction_forecast(linear_fit_x, fractions, prior, None, linear_query_x,
                                                selected["ridge"])
    test_plans["ridge"] = ridge_dispatch(ridge_fraction * customers, test)
    test_plans["least_squares"] = least_squares_dispatch(scaler_ls, coefficients, test)
    test_plans["spo_plus"] = linear_dispatch(model, scaler, test)
    test_plans["size_only"] = size_only_grid_dispatch(prior, fractions, customers, test)
    test_plans["unconditional"] = unconditional_grid_dispatch(prior, crews, test)
    test_scores = test.score(np.array([test_plans[name] for name in POLICIES]))
    test_losses, test_oracle = mean_scores(test_scores)
    report = {
        "assumptions": {"customers_per_crew": CUSTOMERS_PER_CREW, "fleet_budget": FLEET_BUDGET,
                        "shortage_cost": SHORTAGE_COST, "idle_cost": IDLE_COST, "crew_step": STEP},
        "splits": audit,
        "environment": recorded_environment(("torch", "pyepo", "numpy", "scikit-learn", "scipy")),
        "seed": SEED,
        # The adopted design's test storms entered the rule that adopted it; only the original design's are held out.
        "plot_subtitle": "Common quarter-crew grid · settings fixed in advance"
                         + (" · held-out test" if forecast is None else ""),
        "plot_note": "P = 0 matches the covariate-free unconditional policy. "
                     "P = 1 reaches perfect foresight on scored counties.",
        "benchmarks": {
            "validation": {"unconditional_loss": float(validation_losses[-1]), "oracle_loss": validation_oracle},
            "test": {"unconditional_loss": float(test_losses[-1]), "oracle_loss": test_oracle},
        },
        "by_fleet_regime": {"validation": fleet_regimes(validation_scores, POLICIES),
                            "test": fleet_regimes(test_scores, POLICIES)},
        "models": {},
        "linear_model": {
            "feature_names": list(linear_refit.feature_names), "feature_mean": scaler.mean_.tolist(),
            "feature_scale": scaler.scale_.tolist(), "coefficients": model.weight.detach().numpy().tolist(),
            "intercepts": model.bias.detach().numpy().tolist(), "training_storms": len(refit.rosters),
            "training": TRAINING, "selection_training": training, "refit_training": refit_training,
            "stopping_rule": f"once the surrogate is below its start, stop when the best of the last {PATIENCE} "
                             f"steps improves by under {MIN_IMPROVEMENT:.1%}; at most {MAX_EPOCHS} steps; "
                             "the iterate with the lowest surrogate is kept",
            "validation_checkpoints": checkpoints,
        },
    }
    for i, name in enumerate(POLICIES[:-1]):
        report["models"][name] = {
            "parameters": selected[name],
            "selection_criterion": {"ridge": "storm-balanced validation RMSE in customers out", "size_only": None,
                                    "least_squares": None,
                                    "spo_plus": "fixed in advance; see linear_model.stopping_rule"
                                    }.get(name, "mean realized validation storm loss"),
            "validation_mean_realized_storm_loss": float(validation_losses[i]),
            "validation_prescriptiveness": prescriptiveness(validation_losses[i], validation_losses[-1], validation_oracle),
            "test_mean_realized_storm_loss": float(test_losses[i]),
            "test_prescriptiveness": prescriptiveness(test_losses[i], test_losses[-1], test_oracle),
            "validation_weight_points": support.get(name),
        }
    if forecast is not None:
        # The linear blocks also hold roster rows without usable labels, which take the fill too.
        train_rows = [row for counties in train.rosters.values() for row in counties]
        refit_rows = [row for counties in refit.rosters.values() for row in counties]
        validation_rows = [row for counties in rosters["validation"].values() for row in counties]
        test_rows = [row for counties in rosters["test"].values() for row in counties]
        report["design"] = adopted_design_record(
            feature_names={"linear": list(linear_train.feature_names),
                           "neighbor": list(neighbor_train.feature_names)},
            forecast_policies={"knn": "neighbor", "tree": "neighbor", "rf": "neighbor", "ridge": "linear",
                               "least_squares": "linear", "spo_plus": "linear"},
            unchanged=f"the {FLEET_BUDGET}-crew budget, the {STEP}-crew grid and the size_only, unconditional and "
                      "oracle policies",
            fills={"train": {"linear": fill_report(linear_train, eligible["train"],
                                                   {"train_roster": train_rows, "validation_roster": validation_rows,
                                                    "validation_eligible": eligible["validation"]}),
                             "neighbor": fill_report(neighbor_train, eligible["train"],
                                                     {"validation_roster": validation_rows})},
                   "train_and_validation": {"linear": fill_report(linear_refit, train_validation_rows,
                                                                  {"refit_roster": refit_rows, "test_roster": test_rows}),
                                            "neighbor": fill_report(neighbor_refit, train_validation_rows,
                                                                    {"test_roster": test_rows})}})
        report["provenance"] = provenance
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "spo_plus_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if checkpoints:
        write_csv(output_dir / "spo_plus_validation.csv", checkpoints)
    write_csv(output_dir / "spo_plus_cohort_validation.csv", cohort_candidates)
    write_csv(output_dir / "spo_plus_training.csv", [
        *({"phase": "selection", **row} for row in history),
        *({"phase": "refit", **row} for row in final_history),
    ])
    storm_rows = []
    for split, scores in (("validation", validation_scores), ("test", test_scores)):
        for score in scores:
            losses = score.pop("losses")
            storm_rows.append({
                "split": split, **score,
                **{f"{name}_loss": None if losses is None else float(losses[i]) for i, name in enumerate(POLICIES)},
            })
    write_csv(output_dir / "spo_plus_storms.csv", storm_rows)
    county_rows = []
    test_labels = {(row["storm_id"], row["fips_code"]): capped_excess(row) for row in eligible["test"]}
    for storm_index, (storm, counties) in enumerate(test.rosters.items()):
        start, stop = test.offsets[storm_index:storm_index + 2]
        oracle_plan = test.solutions[storm_index].reshape(len(counties), -1).sum(axis=1) * STEP
        for i, row in enumerate(counties):
            peak = test_labels.get((storm, row["fips_code"]))
            county_rows.append({
                "storm_id": storm, "storm_name": row["storm_name"], "fips_code": row["fips_code"], "county": row["county"],
                "scored": peak is not None, "observed_excess_customers_out": peak,
                **{f"{name}_crews": float(test_plans[name][start + i]) for name in POLICIES},
                "oracle_crews": float(oracle_plan[i]),
            })
    write_csv(output_dir / "spo_plus_counties.csv", county_rows)
    print(json.dumps(report["models"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    add_design_arguments(parser, candidates=False)
    args = parser.parse_args()
    guard_outside_candidates(args.output_dir, "spo_plus")
    guard_output_dir(args.output_dir, design=requested_design(args))
    run(args.input, args.output_dir, design=requested_design(args), features_path=args.features)


if __name__ == "__main__":
    main()
