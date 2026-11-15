"""Continuous crew allocation with adjacent breakpoint interpolation.

The PyEPO objective assigns a cost to each county and fixed crew breakpoint.
Two adjacent breakpoint weights represent an allocation between them. This
preserves continuous fleet decisions even when the SPO+ perturbed costs are
nonconvex. Convex-envelope bounds certify many solves directly or after
branching on a county's interval. Customer-lattice breakpoints admit an exact
dynamic program. Other unresolved cases use Gurobi's piecewise-linear
objective, which enforces adjacency for nonconvex curves.
"""

import heapq
from itertools import count
from numbers import Integral

import numpy as np
from pyepo.model.opt import optModel

try:
    from numba import njit
except ImportError:
    njit = None


BOUND_TOLERANCE = 1e-9
BRANCH_NODE_LIMIT = 64
CUSTOMER_GRID = 1_000
MAX_LATTICE_BUDGET = 25_000


def _lower_hull(knots, costs):
    """Return indices of the vertices of the lower convex envelope."""
    vertices = np.empty(len(knots), dtype=np.int64)
    size = 0
    for end in range(len(knots)):
        while size >= 2:
            start, middle = vertices[size - 2], vertices[size - 1]
            left = (costs[middle] - costs[start]) * (knots[end] - knots[middle])
            right = (costs[end] - costs[middle]) * (knots[middle] - knots[start])
            if left < right:
                break
            size -= 1
        vertices[size] = end
        size += 1
    return vertices[:size]


if njit is not None:
    _lower_hull = njit(_lower_hull)


def _lattice_dp(budget, low, high, slopes, intercepts, offsets, gap, price):
    """Optimize retained linear intervals by sliding minima over used capacity."""
    county_count = len(offsets) - 1
    previous = np.full(budget + 1, np.inf)
    current = np.full(budget + 1, np.inf)
    previous[0] = 0
    previous_min = previous_max = 0
    choices = np.full((county_count, budget + 1), -1, dtype=np.int32)
    queue = np.empty(budget + 1, dtype=np.int32)
    for county in range(county_count):
        current[:] = np.inf
        for interval in range(offsets[county], offsets[county + 1]):
            lower, upper = low[interval], high[interval]
            slope, intercept = slopes[interval], intercepts[interval]
            head = tail = 0
            added = previous_min - 1
            first = previous_min + lower
            last = min(budget, previous_max + upper)
            for total in range(first, last + 1):
                window_start = total - upper
                window_end = min(total - lower, previous_max)
                while head < tail and queue[head] < window_start:
                    head += 1
                while added < window_end:
                    added += 1
                    if added < window_start or not np.isfinite(previous[added]):
                        continue
                    score = previous[added] - slope * added
                    while head < tail and previous[queue[tail - 1]] - slope * queue[tail - 1] >= score:
                        tail -= 1
                    queue[tail] = added
                    tail += 1
                if head < tail:
                    prior_total = queue[head]
                    used = total - prior_total
                    candidate = previous[prior_total] + slope * used + intercept
                    if candidate < current[total] and candidate <= gap:
                        current[total] = candidate
                        choices[county, total] = used
        previous, current = current, previous
        previous_min = budget + 1
        previous_max = -1
        for total in range(budget + 1):
            if np.isfinite(previous[total]):
                previous_min = min(previous_min, total)
                previous_max = total
        if previous_max < 0:
            return np.inf, np.zeros(county_count, dtype=np.int32)

    best, used = np.inf, 0
    for total in range(previous_min, previous_max + 1):
        score = previous[total] + price * (budget - total)
        if score < best:
            best, used = score, total
    allocation = np.zeros(county_count, dtype=np.int32)
    for county in range(county_count - 1, -1, -1):
        allocation[county] = choices[county, used]
        used -= allocation[county]
    return best, allocation


if njit is not None:
    _lattice_dp = njit(_lattice_dp)


class ContinuousCrewOracle(optModel):
    """Minimize piecewise-linear costs under one shared continuous fleet cap.

    Knots are fixed, start at zero, and end at the fleet cap. Coefficients and
    solutions are flattened in county-major order. Multiply the returned
    weight matrix by the knot vector to recover the crew quantities.
    """

    def __init__(self, county_count, knots):
        if not isinstance(county_count, Integral) or isinstance(county_count, bool) or county_count < 1:
            raise ValueError("County count must be a positive integer")
        values = np.asarray(knots, dtype=float)
        if (values.ndim != 1 or len(values) < 2 or values[0] != 0
                or not np.isfinite(values).all() or not (np.diff(values) > 0).all()):
            raise ValueError("Knots must be a finite, strictly increasing vector starting at zero")
        self.county_count = int(county_count)
        self.knots = values.copy()
        self.K = len(values)
        self.budget = float(values[-1])
        self._cost = np.zeros(self.county_count * self.K)
        self._integer_knots = None
        if njit is not None and self.budget <= MAX_LATTICE_BUDGET / CUSTOMER_GRID:
            integer_knots = np.rint(values * CUSTOMER_GRID).astype(np.int32)
            if np.array_equal(integer_knots / CUSTOMER_GRID, values):
                self._integer_knots = integer_knots
        self._env = None
        self._solver = None
        self._crews = None
        self.relaxation_solves = 0
        self.branch_solves = 0
        self.lattice_solves = 0
        self.sos2_solves = 0
        super().__init__()

    def _getModel(self):
        """Provide PyEPO's fixed decision dimension before opening a solver."""
        return None, np.zeros(self.county_count * self.K)

    def setObj(self, cost):
        """Set one finite objective coefficient per county and breakpoint."""
        if hasattr(cost, "detach"):
            cost = cost.detach().cpu().numpy()
        values = np.asarray(cost, dtype=float)
        if values.shape != (self.num_cost,) or not np.isfinite(values).all():
            raise ValueError(f"Expected a finite objective vector of shape ({self.num_cost},)")
        self._cost = values.copy()

    def _relaxation(self, curves, hulls):
        """Fill the cheapest negative envelope slopes within a branch's intervals."""
        starts = np.array([hull[0] for hull in hulls])
        allocation = self.knots[starts].copy()
        slack = self.budget - allocation.sum()
        if slack < -BOUND_TOLERANCE:
            return None
        bound = float(curves[np.arange(self.county_count), starts].sum())
        county_ids = np.repeat(np.arange(self.county_count), [len(hull) - 1 for hull in hulls])
        left = np.concatenate([hull[:-1] for hull in hulls])
        right = np.concatenate([hull[1:] for hull in hulls])
        lengths = self.knots[right] - self.knots[left]
        slopes = (curves[county_ids, right] - curves[county_ids, left]) / lengths
        order = np.argsort(slopes, kind="stable")
        order = order[slopes[order] < 0]
        if not len(order):
            return allocation, bound, None, 0.0

        lengths = lengths[order]
        endings = np.cumsum(lengths)
        starting = np.r_[0, endings[:-1]]
        assigned = np.clip(slack - starting, 0, lengths)
        allocation += np.bincount(county_ids[order], weights=assigned, minlength=self.county_count)
        bound += float(slopes[order] @ assigned)
        price = -slopes[order[np.searchsorted(endings, slack)]] if slack < endings[-1] else 0.0
        partial = np.flatnonzero((assigned > BOUND_TOLERANCE) & (assigned < lengths - BOUND_TOLERANCE))
        branch = None
        if len(partial) == 1:
            segment = order[partial[0]]
            county = county_ids[segment]
            if right[segment] - left[segment] > 1:
                split = int(np.searchsorted(self.knots, allocation[county]))
                split = min(max(split, left[segment] + 1), right[segment] - 1)
                branch = (county, split)
        return allocation, bound, branch, price

    def _adjacent_weights(self, allocation):
        """Encode physical crew quantities as adjacent breakpoint weights."""
        right = np.searchsorted(self.knots, allocation, side="right").clip(1, self.K - 1)
        left = right - 1
        weight = (allocation - self.knots[left]) / (self.knots[right] - self.knots[left])
        weight = np.clip(weight, 0, 1)
        rows = np.arange(self.county_count)
        solution = np.zeros((self.county_count, self.K))
        solution[rows, left] = 1 - weight
        solution[rows, right] = weight
        return solution

    def _branch(self, curves, hulls, root, value):
        """Certify an incumbent with interval branching or pass it to Gurobi."""
        best_allocation, root_bound, root_branch, _ = root
        if root_branch is None:
            return best_allocation, False
        serial = count()
        pending = [(root_bound, next(serial), root_branch, hulls)]
        nodes = 1
        while pending and pending[0][0] < value - BOUND_TOLERANCE and nodes < BRANCH_NODE_LIMIT:
            _, _, (county, split), parent = heapq.heappop(pending)
            for low, high in ((parent[county][0], split), (split, parent[county][-1])):
                child = parent.copy()
                child[county] = low + _lower_hull(self.knots[low:high + 1], curves[county, low:high + 1])
                relaxed = self._relaxation(curves, child)
                nodes += 1
                if relaxed is None:
                    continue
                allocation, bound, branch, _ = relaxed
                if bound >= value - BOUND_TOLERANCE:
                    continue
                feasible = float(np.sum(self._adjacent_weights(allocation) * curves))
                if feasible < value:
                    best_allocation, value = allocation, feasible
                if bound < value - BOUND_TOLERANCE:
                    if branch is None:
                        return best_allocation, False
                    heapq.heappush(pending, (bound, next(serial), branch, child))
        certified = not pending or pending[0][0] >= value - BOUND_TOLERANCE
        return best_allocation, certified

    def _solve_lattice(self, curves, incumbent, price):
        """Find a continuous optimum on the exact customer lattice.

        Fixing each county's segment leaves box bounds and one fleet constraint,
        whose vertices are integral when measured in customer units. The
        Lagrangian price gives a lower bound and excludes any interval whose
        reduced cost already exceeds the incumbent gap.
        """
        if self._integer_knots is None:
            return None
        units = self._integer_knots
        budget = units[-1]
        price /= CUSTOMER_GRID
        reduced = curves + price * units
        minima = reduced.min(axis=1)
        lower_bound = float(minima.sum() - price * budget)
        upper_bound = float(np.sum(self._adjacent_weights(incumbent) * curves))
        gap = max(0.0, upper_bound - lower_bound) + 1e-8
        reduced -= minima[:, None]

        rows, intervals = np.nonzero((reduced[:, :-1] <= gap) | (reduced[:, 1:] <= gap))
        low = units[intervals].copy()
        high = units[intervals + 1].copy()
        first = reduced[rows, intervals]
        last = reduced[rows, intervals + 1]
        slopes = (last - first) / (high - low)
        intercepts = first - slopes * low
        above_start = first > gap
        above_end = last > gap
        low[above_start] += np.ceil((gap - first[above_start]) / slopes[above_start] - 1e-9).astype(np.int32)
        high[above_end] = units[intervals[above_end]] + np.floor(
            (gap - first[above_end]) / slopes[above_end] + 1e-9
        ).astype(np.int32)
        keep = low <= high
        offsets = np.r_[0, np.cumsum(np.bincount(rows[keep], minlength=self.county_count))]
        optimum, allocation = _lattice_dp(
            budget, low[keep], high[keep], slopes[keep], intercepts[keep], offsets, gap, price,
        )
        if not np.isfinite(optimum):
            return None
        return allocation / CUSTOMER_GRID, lower_bound + optimum

    def _solve_nonconvex(self, curves, start):
        """Solve the original piecewise-linear objective when a hull skips knots."""
        import gurobipy as gp

        if self._solver is None:
            self._env = gp.Env(empty=True)
            self._env.setParam("OutputFlag", 0)
            self._env.start()
            self._solver = gp.Model(env=self._env)
            self._solver.Params.Threads = 1
            self._solver.Params.MIPGap = 0
            self._solver.Params.MIPGapAbs = 1e-9
            self._solver.Params.FeasibilityTol = 1e-9
            self._solver.Params.OptimalityTol = 1e-9
            self._solver.Params.IntFeasTol = 1e-9
            self._crews = self._solver.addVars(self.county_count, lb=0, ub=self.budget)
            self._solver.addConstr(self._crews.sum() <= self.budget)
        knots = self.knots.tolist()
        for county, curve in enumerate(curves):
            variable = self._crews[county]
            variable.Start = float(start[county])
            self._solver.setPWLObj(variable, knots, curve.tolist())
        self._solver.optimize()
        if self._solver.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Continuous piecewise-linear solve returned status {self._solver.Status}")
        allocation = np.array([self._crews[i].X for i in range(self.county_count)])
        return allocation, self._solver.ObjVal

    def solve(self):
        """Return optimal adjacent weights and their linear objective value."""
        costs = self._cost.reshape(self.county_count, self.K)
        curves = costs - costs[:, :1]
        hulls = [_lower_hull(self.knots, curve) for curve in curves]
        root = self._relaxation(curves, hulls)
        allocation, bound, _, price = root
        solution = self._adjacent_weights(allocation)
        value = float(np.sum(solution * curves))
        if abs(value - bound) <= BOUND_TOLERANCE:
            self.relaxation_solves += 1
        else:
            allocation, certified = self._branch(curves, hulls, root, value)
            if certified:
                self.branch_solves += 1
            else:
                lattice = self._solve_lattice(curves, allocation, price)
                if lattice is None:
                    self.sos2_solves += 1
                    allocation, optimum = self._solve_nonconvex(curves, allocation)
                else:
                    self.lattice_solves += 1
                    allocation, optimum = lattice
            solution = self._adjacent_weights(allocation)
            if not certified:
                value = float(np.sum(solution * curves))
                if not np.isclose(value, optimum, rtol=1e-8, atol=1e-7):
                    raise RuntimeError("Adjacent weights disagree with the exact solver objective")
        if (solution @ self.knots).sum() > self.budget + 1e-7:
            raise RuntimeError("Continuous crew allocation exceeds its fleet cap")
        return solution.ravel(), float(self._cost @ solution.ravel())

    def copy(self):
        """Copy the objective without sharing mutable solver state."""
        copied = ContinuousCrewOracle(self.county_count, self.knots)
        copied.setObj(self._cost)
        return copied

    def close(self):
        """Release a solver environment opened for nonconvex costs."""
        if self._solver is not None:
            self._solver.dispose()
            self._solver = None
            self._crews = None
        if self._env is not None:
            self._env.dispose()
            self._env = None
