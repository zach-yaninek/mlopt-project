"""Fixed-grid crew allocation oracle and objective labels for PyEPO SPO+.

The original shortage/idle loss has uncertain demand in its constraints. On a
fixed crew grid it equals a demand-only constant plus linear marginal costs:

    L(k * step, demand) = shortage_cost * demand + sum(cost[:k]).

Each county selects a prefix of its marginal crew blocks. The shared budget
limits the total selected blocks. Arbitrary predicted or SPO+ perturbed costs
can be nonconvex in crew quantity, so the oracle solves the full discrete
allocation problem by dynamic programming.
"""

from numbers import Integral

import numpy as np
from pyepo.model.opt import optModel


COST_QUANTUM_INVERSE = 2.0**30


def _grid_units(budget, step):
    """Validate that the nonnegative fleet is an integer number of crew blocks."""
    if not np.isfinite(budget) or budget < 0 or not np.isfinite(step) or step <= 0:
        raise ValueError("Budget must be finite and nonnegative, and step finite and positive")
    units = round(budget / step)
    if not np.isclose(units * step, budget, rtol=0, atol=1e-10 * max(1, budget)):
        raise ValueError("Budget must be an integer multiple of the crew grid step")
    return units


def marginal_costs(demand, observed_mask=None, budget=25, step=0.25,
                   shortage_cost=4.0, idle_cost=1.0):
    """Return each county's true cost for successive crew blocks.

    Demand is measured in crew-equivalents and can be fractional. An unobserved
    county receives zero scoring costs, allowing the same roster feasibility
    set while keeping its unknown outcome out of the scored objective. The
    observation mask is an outcome-audit input to labels, not a predictor.
    """
    units = _grid_units(budget, step)
    values = np.asarray(demand, dtype=float)
    if values.ndim != 1 or not len(values):
        raise ValueError("Demand must be a nonempty one-dimensional array")
    observed = np.ones(len(values), dtype=bool) if observed_mask is None else np.asarray(observed_mask)
    if observed.shape != values.shape or observed.dtype != np.dtype(bool):
        raise ValueError("Observation mask must be a Boolean vector matching demand")
    if not np.all(np.isfinite(values[observed])) or np.any(values[observed] < 0):
        raise ValueError("Observed demands must be finite and nonnegative")
    if (not np.isfinite(shortage_cost) or shortage_cost < 0
            or not np.isfinite(idle_cost) or idle_cost < 0):
        raise ValueError("Shortage and idle costs must be finite and nonnegative")

    starts = np.arange(units) * step
    residual = np.where(observed, values, 0)[:, None] - starts
    costs = idle_cost * step - (shortage_cost + idle_cost) * np.clip(residual, 0, step)
    costs[~observed] = 0
    return costs


class CrewGridOracle(optModel):
    """Minimize arbitrary marginal costs over prefixes of crew blocks.

    Costs and solutions are flattened in county-major order, with K blocks per
    county. The solution's crew quantities are
    `step * solution.reshape(county_count, K).sum(axis=1)`.

    The dynamic program handles each possible total block count, minimizing
    over the current county's prefix length. It takes O(county_count * K**2)
    work. Costs are rounded to multiples of 2**-30 when set, which changes
    any objective by less than 1e-8 and makes every partial sum exact for
    realistic magnitudes, so mathematically tied plans tie exactly. Among tied
    plans it chooses the smallest total dispatch, then minimizes the sum of
    squared county block quantities (or the squared distance to a reference
    plan). Remaining ties go to the reverse-lexicographic minimum: later
    counties in roster order receive the fewest blocks first.
    """

    def __init__(self, county_count, budget=25, step=0.25):
        if not isinstance(county_count, Integral) or isinstance(county_count, bool) or county_count < 1:
            raise ValueError("County count must be a positive integer")
        self.county_count = int(county_count)
        self.budget = float(budget)
        self.step = float(step)
        self.K = _grid_units(self.budget, self.step)
        self._cost = np.zeros(self.county_count * self.K)
        totals = np.arange(self.K + 1)
        self._remaining = totals[:, None] - totals[None, :]
        self._remaining_index = np.maximum(self._remaining, 0)
        super().__init__()

    def _getModel(self):
        """Supply PyEPO's fixed-length decision vector without an external solver."""
        return None, np.zeros(self.county_count * self.K)

    def setObj(self, cost):
        """Replace the objective with one finite cost per county and crew block."""
        if hasattr(cost, "detach"):
            cost = cost.detach().cpu().numpy()
        values = np.asarray(cost, dtype=float)
        if values.shape != (self.num_cost,) or not np.all(np.isfinite(values)):
            raise ValueError(f"Expected a finite cost vector of shape ({self.num_cost},)")
        self._cost = np.round(values * COST_QUANTUM_INVERSE) / COST_QUANTUM_INVERSE

    def solve(self, reference=None):
        """Return the optimal prefix vector, optionally breaking ties toward a crew plan."""
        cumulative = np.column_stack([
            np.zeros(self.county_count),
            np.cumsum(self._cost.reshape(self.county_count, self.K), axis=1),
        ])
        if not np.all(np.isfinite(cumulative)):
            raise ValueError("Objective coefficients overflowed in cumulative crew costs")
        previous = np.full(self.K + 1, np.inf)
        previous[0] = 0
        previous_squares = np.full(self.K + 1, np.inf)
        previous_squares[0] = 0
        choices = np.empty((self.county_count, self.K + 1), dtype=int)
        totals = np.arange(self.K + 1)
        if reference is None:
            tie_cost = np.broadcast_to(totals**2, (self.county_count, self.K + 1))
        else:
            reference = np.asarray(reference, dtype=float)
            if reference.shape != (self.county_count,) or not np.all(np.isfinite(reference)) or np.any(reference < 0):
                raise ValueError("Reference must provide one finite nonnegative crew quantity per county")
            tie_cost = (totals[None, :] - reference[:, None] / self.step)**2
        for county in range(self.county_count):
            candidates = previous[self._remaining_index] + cumulative[county][None, :]
            candidates[self._remaining < 0] = np.inf
            minimum = candidates.min(axis=1)
            squares = previous_squares[self._remaining_index] + tie_cost[county][None, :]
            squares[candidates != minimum[:, None]] = np.inf
            choice = np.argmin(squares, axis=1)
            choices[county] = choice
            previous = candidates[totals, choice]
            previous_squares = squares[totals, choice]

        used = int(np.argmin(previous))
        optimum = previous[used]
        solution = np.zeros((self.county_count, self.K))
        for county in range(self.county_count - 1, -1, -1):
            county_units = choices[county, used]
            solution[county, :county_units] = 1
            used -= county_units
        if used != 0:
            raise RuntimeError("Crew dynamic program backtracking did not exhaust its allocation")
        solution = solution.ravel()
        objective = float(self._cost @ solution)
        if not np.isclose(objective, optimum, rtol=0, atol=1e-10 * (1 + np.abs(self._cost).sum())):
            raise RuntimeError("Crew dynamic program objective disagrees with the returned solution")
        return solution, objective

    def copy(self):
        """Recreate the model and its current costs for PyEPO's oracle lifecycle."""
        copied = CrewGridOracle(self.county_count, budget=self.budget, step=self.step)
        copied.setObj(self._cost)
        return copied
