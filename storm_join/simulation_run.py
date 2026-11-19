"""The simulation study's run harness (storm_join/simulation_plan.md, "Implementation plan", item 6).

This first part holds the runtime patches, applied inside each simulation worker and nowhere else: the vectorized
expected-loss dispatch, reduced neighbor, scenario and robust grids, 200 bootstrap draws, and the frontier and
whole-crew analyses stubbed out. None of them changes fleets, realized demand or the Ridge forecasts, and no existing
module changes behavior outside the context manager.
"""

import contextlib

from . import rolling_evaluation
from .simulation_dispatch import fast_expected_loss_dispatch

REDUCED_GRIDS = {
    "knn": [{"k": k} for k in (10, 25, 60)],
    "tree": [{"max_depth": depth, "min_samples_leaf": leaf} for depth, leaf in ((2, 5), (3, 10), (None, 10))],
    "rf": [{"max_depth": depth, "min_samples_leaf": 8, "max_features": 0.5, "n_estimators": 100}
           for depth in (3, None)],
}
REDUCED_BANDWIDTHS = (None, 1.0)
REDUCED_GAMMAS = (1, 4)
REDUCED_BOOTSTRAP = 200


@contextlib.contextmanager
def apply_patches():
    """Patch rolling_evaluation (and rolling_paired) for the simulation's runtime, restoring everything on exit."""
    from . import rolling_paired

    saved = {
        (rolling_evaluation, "expected_loss_dispatch"): rolling_evaluation.expected_loss_dispatch,
        (rolling_evaluation, "SCENARIO_BANDWIDTHS"): rolling_evaluation.SCENARIO_BANDWIDTHS,
        (rolling_evaluation, "ROBUST_GAMMAS"): rolling_evaluation.ROBUST_GAMMAS,
        (rolling_evaluation, "BOOTSTRAP_DRAWS"): rolling_evaluation.BOOTSTRAP_DRAWS,
        (rolling_evaluation, "frontier"): rolling_evaluation.frontier,
        (rolling_evaluation, "integer_versions"): rolling_evaluation.integer_versions,
        (rolling_paired, "BOOTSTRAP_DRAWS"): rolling_paired.BOOTSTRAP_DRAWS,
    }
    grids = {name: list(grid) for name, grid in rolling_evaluation.GRIDS.items()}
    try:
        rolling_evaluation.expected_loss_dispatch = fast_expected_loss_dispatch
        rolling_evaluation.SCENARIO_BANDWIDTHS = REDUCED_BANDWIDTHS
        rolling_evaluation.ROBUST_GAMMAS = REDUCED_GAMMAS
        rolling_evaluation.BOOTSTRAP_DRAWS = REDUCED_BOOTSTRAP
        rolling_paired.BOOTSTRAP_DRAWS = REDUCED_BOOTSTRAP
        rolling_evaluation.frontier = lambda season, budgets: []
        rolling_evaluation.integer_versions = lambda season, budgets, plans: []
        for name, grid in REDUCED_GRIDS.items():  # the shared dict keeps its keys, so POLICIES is unchanged
            rolling_evaluation.GRIDS[name] = grid
        yield
    finally:
        for (module, name), value in saved.items():
            setattr(module, name, value)
        for name, grid in grids.items():
            rolling_evaluation.GRIDS[name] = grid
