"""Risk-aware crew allocation on joint storm scenarios.

``allocation_backtest.expected_loss_dispatch`` exactly minimizes expected loss
from each county's own demand distribution, and expected loss depends on
nothing else. The tail of a storm's total loss also depends on how counties'
demands move together, so the risk-aware programs here take joint scenarios:
row j of an (S, n) demand matrix gives every roster county's demand in
crew-equivalents in scenario j, which has probability p_j.

``mean_cvar_allocation`` trades expected loss against the upper-tail CVaR of a
storm's total loss in one sparse linear program, or a mixed-integer program
for whole crews. ``budgeted_robust_allocation`` minimizes the worst-case loss
when demands rise above nominal by shares of their deviations that sum to at
most gamma. ``integer_expected_loss_allocation`` is the whole-crew counterpart
of ``expected_loss_dispatch``. HiGHS solves the programs through SciPy, except
that whole-crew robust plans come from an exact search, and each reported
objective is recomputed from the returned crews.
"""

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .allocation_backtest import IDLE_COST, SHORTAGE_COST


PROBABILITY_TOLERANCE = 1e-9
CVAR_TIE_WEIGHT = 1e-6
HIGHS_OPTIONS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
MIP_RELATIVE_GAP = 1e-4
MIP_TIME_LIMIT = 60.0
THRESHOLD_BLOCK = 2048


@dataclass(frozen=True)
class Allocation:
    """A crew plan, its objective value, the solver wall time in seconds, and the solver status message."""

    crews: np.ndarray
    objective: float
    seconds: float
    status: str


def _scenarios(demand):
    """Validate an (S, n) matrix of joint demand scenarios in crew-equivalents."""
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2 or 0 in demand.shape:
        raise ValueError(f"Demand must be a nonempty scenarios-by-counties matrix, got shape {demand.shape}")
    if not np.isfinite(demand).all() or np.any(demand < 0):
        raise ValueError("Demand must be finite and nonnegative")
    return demand


def _county_values(values, name):
    """Validate a nonempty vector of finite, nonnegative values."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty vector, got shape {values.shape}")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return values


def _probabilities(probabilities, count):
    """Validate the probabilities of ``count`` outcomes and normalize them."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (count,):
        raise ValueError(f"Expected {count} probabilities, got shape {probabilities.shape}")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Probabilities must be finite and nonnegative")
    total = probabilities.sum()
    if abs(total - 1) > PROBABILITY_TOLERANCE:
        raise ValueError(f"Probabilities must sum to 1, got {total}")
    return probabilities / total


def _alpha(alpha):
    """Validate a CVaR level in [0, 1)."""
    alpha = float(alpha)
    if not 0 <= alpha < 1:
        raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
    return alpha


def _costs(shortage, idle):
    """Validate the cost of each missing crew and of each idle crew."""
    shortage, idle = float(shortage), float(idle)
    if not (np.isfinite(shortage) and np.isfinite(idle) and shortage >= 0 and idle >= 0):
        raise ValueError(f"Shortage and idle costs must be finite and nonnegative, got {shortage} and {idle}")
    return shortage, idle


def _fleet(budget, integer):
    """Validate the fleet size and round it down to whole crews for integer plans."""
    budget = float(budget)
    if not (np.isfinite(budget) and budget >= 0):
        raise ValueError(f"Budget must be finite and nonnegative, got {budget}")
    return float(math.floor(budget)) if integer else budget


def _loss(crews, demand, shortage, idle):
    """Return each county's shortage cost for missing crews plus idle cost for spare crews."""
    gap = demand - crews
    return shortage * np.maximum(gap, 0) + idle * np.maximum(-gap, 0)


def _solve(cost, matrix, rhs, bounds, integrality, time_limit):
    """Minimize ``cost @ x`` subject to ``matrix @ x <= rhs`` and the (lower, upper) ``bounds`` with HiGHS.

    Returns the solution, the wall time, and HiGHS's message. A mixed-integer
    program stops once HiGHS proves its best solution within the relative gap
    ``MIP_RELATIVE_GAP``, or after ``time_limit`` seconds, and a solution found
    by then is returned with HiGHS's time-limit message. The solution is None
    when HiGHS has no usable one.
    """
    mixed = bool(integrality.any())
    options = {**HIGHS_OPTIONS, **({"mip_rel_gap": MIP_RELATIVE_GAP, "time_limit": time_limit} if mixed else {})}
    start = time.perf_counter()
    result = linprog(cost, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs", options=options,
                     integrality=integrality)
    seconds = time.perf_counter() - start
    usable = result.x is not None and (result.status == 0 or (mixed and result.status == 1))
    return (result.x if usable else None), seconds, result.message


def _plan(solution, message, counties, budget, integer):
    """Read the crews from a solution, clipped at zero, rounded if whole, and kept within the fleet.

    A continuous plan that solver tolerance leaves above the fleet is scaled
    down onto it. Without a solution, raise an error with HiGHS's message.
    """
    if solution is None:
        raise RuntimeError(f"HiGHS did not solve the allocation program: {message}")
    crews = np.maximum(solution[:counties], 0)
    if integer:
        return np.round(crews)
    total = crews.sum()
    return crews * (budget / total) if total > budget else crews


def _integrality(size, counties, integer):
    """Mark the leading crew variables as integer when whole crews are required."""
    integrality = np.zeros(size, dtype=int)
    integrality[:counties] = integer
    return integrality


def scenario_losses(allocation, demand, shortage=SHORTAGE_COST, idle=IDLE_COST):
    """Return a crew plan's total shortage and idle loss in each joint scenario.

    ``allocation`` is a vector of n crew counts or an ``Allocation``, and
    ``demand`` is an (S, n) matrix of joint scenarios in crew-equivalents.
    """
    if isinstance(allocation, Allocation):
        allocation = allocation.crews
    crews = np.asarray(allocation, dtype=float)
    demand = _scenarios(demand)
    if crews.shape != demand.shape[1:] or not np.isfinite(crews).all():
        raise ValueError(f"Expected {demand.shape[1]} finite crew counts, got shape {crews.shape}")
    return _loss(crews, demand, *_costs(shortage, idle)).sum(axis=1)


def cvar(losses, probabilities, alpha):
    """Return the exact upper-tail CVaR of a discrete loss distribution.

    CVaR_alpha(L) = min_t t + E[(L - t)^+] / (1 - alpha) (Rockafellar and
    Uryasev). The minimum is attained at any alpha-quantile of L (VaR_alpha),
    such as the loss at which the probability mass accumulated from the
    largest loss down first reaches 1 - alpha. Evaluating the objective there
    averages the worst 1 - alpha of the mass and counts an atom that straddles
    VaR only for the share of its mass inside that tail. Losses may be unsorted
    and repeated. alpha = 0 gives the mean. Probabilities must be nonnegative
    and sum to one within ``PROBABILITY_TOLERANCE``, and are normalized.
    """
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 1 or not np.isfinite(losses).all():
        raise ValueError(f"Losses must be a finite vector, got shape {losses.shape}")
    probabilities = _probabilities(probabilities, len(losses))
    alpha = _alpha(alpha)
    if alpha == 0:
        return float(probabilities @ losses)
    order = np.argsort(-losses, kind="stable")
    tail_mass = np.cumsum(probabilities[order])
    var = losses[order][min(np.searchsorted(tail_mass, 1 - alpha), len(losses) - 1)]
    return float(var + probabilities @ np.maximum(losses - var, 0) / (1 - alpha))


def _mean_cvar_program(demand, probabilities, budget, alpha, shortage, idle):
    """Return the constraints, variable bounds, and expected-loss and CVaR costs of the mean-CVaR program.

    The variables are crews z, shortages u, the threshold t, tail excesses s,
    and a last variable fixed at one. Its expected-loss cost is the constant
    ``-idle * E[sum_c d_c]`` of the substitution, so both costs give exact
    values and HiGHS measures its relative gap against the true objective.
    """
    scenarios, counties = demand.shape
    cells = scenarios * counties
    column = sparse.csr_array(np.ones((scenarios, 1)))
    row = sparse.csr_array(np.ones((1, counties)))
    matrix = sparse.block_array([
        [-sparse.kron(column, sparse.eye_array(counties)), -sparse.eye_array(cells), None, None,
         sparse.csr_array((cells, 1))],
        [sparse.csr_array(np.full((scenarios, counties), idle)),
         (shortage + idle) * sparse.kron(sparse.eye_array(scenarios), row), -column, -sparse.eye_array(scenarios),
         None],
        [row, None, None, None, None],
    ], format="csr")
    rhs = np.concatenate([-demand.ravel(), idle * demand.sum(axis=1), [budget]])
    bounds = np.column_stack([
        np.concatenate([np.zeros(counties + cells), [-np.inf], np.zeros(scenarios), [1.0]]),
        np.concatenate([np.full(counties + cells + 1 + scenarios, np.inf), [1.0]]),
    ])
    mean_cost = np.concatenate([np.full(counties, idle), (shortage + idle) * np.repeat(probabilities, counties),
                                np.zeros(1 + scenarios), [-idle * probabilities @ demand.sum(axis=1)]])
    tail_cost = np.concatenate([np.zeros(counties + cells), [1.0], probabilities / (1 - alpha), [0.0]])
    return matrix, rhs, bounds, mean_cost, tail_cost


def mean_cvar_allocation(demand, probabilities, budget, alpha, risk_weight=1.0, shortage=SHORTAGE_COST,
                         idle=IDLE_COST, integer=False):
    """Minimize ``(1 - w) E[L] + w CVaR_alpha[L]`` for a storm's total loss L over joint scenarios.

    Row j of the (S, n) ``demand`` matrix gives each county's demand d_jc in
    scenario j, which has probability p_j, and w is ``risk_weight``. With CVaR
    in its Rockafellar-Uryasev form, the plan solves one sparse linear program
    in crews z, shortages u, idle crews v, a threshold t, and tail excesses s:

        minimize    (1 - w) sum_j p_j L_j + w (t + sum_j p_j s_j / (1 - alpha))
        subject to  L_j = sum_c (shortage u_jc + idle v_jc),
                    u_jc >= d_jc - z_c,  v_jc >= z_c - d_jc,  u, v >= 0,
                    s_j >= L_j - t,  s_j >= 0,  t free,
                    sum_c z_c <= budget,  z >= 0.

    Some optimal solution has u_jc - v_jc = d_jc - z_c, because lowering u and
    v to the positive parts of d - z and z - d lowers every L_j. Substituting
    v_jc = u_jc - d_jc + z_c turns v's two constraints into u_jc >= 0 and
    u_jc >= d_jc - z_c and gives L_j = sum_c ((shortage + idle) u_jc + idle
    (z_c - d_jc)). The program then has half the variables and half the
    constraints, the same optimal value, and the same optimal plans.

    With w = 1 the expected loss keeps the weight ``CVAR_TIE_WEIGHT`` so that,
    among plans with the least CVaR, the program prefers the lowest expected
    loss. The plan's CVaR then exceeds the minimum by at most
    ``CVAR_TIE_WEIGHT`` times the expected loss it saves, and the reported
    objective is the CVaR alone.

    ``integer=True`` makes the crews whole, at most ``floor(budget)`` of them,
    and leaves the other variables continuous. HiGHS then stops once it proves
    a plan within the relative gap ``MIP_RELATIVE_GAP`` of the optimum, so a
    plan that close but not optimal can come back, or once the call has spent
    ``MIP_TIME_LIMIT`` seconds in HiGHS, when the best plan found so far comes
    back and the status says the time limit was reached. An error is raised
    only if HiGHS has no plan. A gap that size cannot resolve the weight
    ``CVAR_TIE_WEIGHT``, and HiGHS also discards branches that improve on its
    best plan by less than 1e-6, so with w = 1 a second program, given the
    rest of the time, minimizes expected loss over whole-crew plans whose CVaR
    is at most the first plan's (plus a 1e-9 relative slack). Whichever of the
    two plans has the smaller CVaR + ``CVAR_TIE_WEIGHT`` E[L] is returned, and
    the status is that of the last program that found a plan. Crews are
    clipped at zero and kept within the fleet, and the objective is recomputed
    from them.
    """
    demand = _scenarios(demand)
    scenarios, counties = demand.shape
    probabilities = _probabilities(probabilities, scenarios)
    budget, alpha = _fleet(budget, integer), _alpha(alpha)
    risk_weight = float(risk_weight)
    if not 0 <= risk_weight <= 1:
        raise ValueError(f"risk_weight must lie in [0, 1], got {risk_weight}")
    shortage, idle = _costs(shortage, idle)

    matrix, rhs, bounds, mean_cost, tail_cost = _mean_cvar_program(demand, probabilities, budget, alpha,
                                                                   shortage, idle)
    integrality = _integrality(len(bounds), counties, integer)
    mean_weight = 1 - risk_weight if risk_weight < 1 else CVAR_TIE_WEIGHT
    solution, seconds, status = _solve(mean_weight * mean_cost + risk_weight * tail_cost, matrix, rhs, bounds,
                                       integrality, MIP_TIME_LIMIT)
    crews = _plan(solution, status, counties, budget, integer)

    def tied(plan):
        losses = scenario_losses(plan, demand, shortage, idle)
        return cvar(losses, probabilities, alpha) + CVAR_TIE_WEIGHT * (probabilities @ losses)

    if integer and risk_weight == 1 and seconds < MIP_TIME_LIMIT:
        least = cvar(scenario_losses(crews, demand, shortage, idle), probabilities, alpha)
        capped = sparse.vstack([matrix, sparse.csr_array(tail_cost[None, :])], format="csr")
        ceiling = np.append(rhs, least + 1e-9 * max(1.0, abs(least)))
        solution, extra, message = _solve(mean_cost, capped, ceiling, bounds, integrality, MIP_TIME_LIMIT - seconds)
        seconds += extra
        if solution is not None:
            rival, status = _plan(solution, message, counties, budget, integer), message
            crews = rival if tied(rival) < tied(crews) else crews

    losses = scenario_losses(crews, demand, shortage, idle)
    objective = (1 - risk_weight) * (probabilities @ losses) + risk_weight * cvar(losses, probabilities, alpha)
    return Allocation(crews, float(objective), seconds, status)


def _robust_value(crews, nominal, peak, gamma, shortage, idle):
    """Return the robust program's value at a plan: nominal loss plus the gamma largest deviation gains.

    The fractional part of gamma takes that share of the next largest gain.
    """
    base = _loss(crews, nominal, shortage, idle)
    gains = np.sort(np.maximum(_loss(crews, peak, shortage, idle) - base, 0))[::-1]
    whole = min(math.floor(gamma), len(gains))
    partial = (gamma - whole) * gains[whole] if whole < len(gains) else 0.0
    return float(base.sum() + gains[:whole].sum() + partial)


def _robust_thresholds(nominal, deviation, shortage, idle):
    """Return, in increasing order, every value the optimal theta can take with whole crews.

    These are zero and each county's positive deviation gains at whole crew
    counts: shortage * deviation_c with at most nominal_c crews, and
    shortage * peak_c + idle * nominal_c - (shortage + idle) k with k crews
    between nominal_c and the peak.
    """
    rate = shortage + idle
    top = shortage * (nominal + deviation) + idle * nominal
    first = np.floor(nominal) + 1
    counts = np.maximum(np.ceil(top / rate) - first, 0).astype(int)
    county = np.repeat(np.arange(len(nominal)), counts)
    step = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    thresholds = np.concatenate([[0.0], shortage * deviation, top[county] - rate * (first[county] + step)])
    return np.unique(thresholds[thresholds >= 0])


def _robust_values(thresholds, nominal, deviation, fleet, gamma, shortage, idle):
    """Return the least robust bound over whole-crew plans with theta fixed at each threshold.

    With theta fixed, county c's term is idle e_c / (shortage + idle) plus the
    loss of meeting the target m_c = nominal_c + e_c / (shortage + idle), where
    e_c = max(shortage deviation_c - theta, 0). Each whole crew below a target
    saves shortage, and the crew that covers a target's fractional part f saves
    shortage f - idle (1 - f) if that is positive. The fleet takes the larger
    savings first.
    """
    rate = shortage + idle
    values = np.empty(len(thresholds))
    for start in range(0, len(thresholds), THRESHOLD_BLOCK):
        theta = thresholds[start:start + THRESHOLD_BLOCK, None]
        excess = np.maximum(shortage * deviation - theta, 0)
        target = nominal + excess / rate
        whole = np.floor(target)
        part = target - whole
        spare = fleet - whole.sum(axis=1)
        savings = np.sort(np.minimum(idle - rate * part, 0), axis=1)
        taken = np.concatenate([np.zeros((len(theta), 1)), np.cumsum(savings, axis=1)], axis=1)
        partial = taken[np.arange(len(theta)), np.clip(spare, 0, len(nominal)).astype(int)]
        short = np.where(spare < 0, shortage * (target.sum(axis=1) - fleet), shortage * part.sum(axis=1) + partial)
        values[start:start + THRESHOLD_BLOCK] = gamma * theta[:, 0] + idle * excess.sum(axis=1) / rate + short
    return values


def _robust_greedy(theta, nominal, peak, fleet, shortage, idle):
    """Return whole crews minimizing sum_c max(l(z_c, nominal_c), l(z_c, peak_c) - theta) within the fleet.

    Each county's term is convex in its crews, so taking the most negative
    unit increments is exact. Increments are rounded to 12 decimals, and a tie
    goes to the county with fewer crews so far, then to the earlier county on
    the roster. Crews past a county's peak only add idle cost.
    """
    limits = np.minimum(np.ceil(peak), fleet).astype(int)
    county = np.repeat(np.arange(len(peak)), limits)
    rank = 1 + np.arange(limits.sum()) - np.repeat(np.cumsum(limits) - limits, limits)

    def term(crews):
        return np.maximum(_loss(crews, nominal[county], shortage, idle), _loss(crews, peak[county], shortage, idle)
                          - theta)

    change = np.round(term(rank) - term(rank - 1), 12)
    order = np.lexsort((county, rank, change))
    chosen = order[change[order] < 0][:int(fleet)]
    return np.bincount(county[chosen], minlength=len(peak)).astype(float)


def _robust_search(nominal, deviation, fleet, gamma, shortage, idle):
    """Return the whole-crew plan that minimizes the robust program, found by searching over theta."""
    if shortage + idle == 0:
        return np.zeros(len(nominal))
    thresholds = _robust_thresholds(nominal, deviation, shortage, idle)
    values = _robust_values(thresholds, nominal, deviation, fleet, gamma, shortage, idle)
    least = values.min()
    theta = thresholds[np.argmax(values <= least + 1e-9 * max(1.0, abs(least)))]
    return _robust_greedy(theta, nominal, nominal + deviation, fleet, shortage, idle)


def budgeted_robust_allocation(nominal, deviation, budget, gamma, shortage=SHORTAGE_COST, idle=IDLE_COST,
                               integer=False):
    """Minimize the worst-case total loss over a Bertsimas-Sim budget of upward deviations.

    County c's demand is ``nominal_c + deviation_c * xi_c`` with xi in [0, 1]^n
    and sum(xi) <= gamma. Write g_c(x) = l(z_c, nominal_c + deviation_c x) for
    the county loss l(z, d) = max(shortage (d - z), idle (z - d)). It is convex
    in x, so on [0, 1] it lies below its chord g_c(0) + x (g_c(1) - g_c(0)).
    Replacing the loss by the chord leaves an inner linear program,
    max sum_c xi_c (g_c(1) - g_c(0)) over 0 <= xi <= 1 and sum(xi) <= gamma,
    whose dual is min gamma theta + sum_c pi_c over theta, pi >= 0 with
    pi_c >= g_c(1) - g_c(0) - theta. Substituting y_c = g_c(0) + pi_c gives

        minimize    sum_c y_c + gamma theta
        subject to  y_c >= shortage (nominal_c - z_c),  y_c >= idle (z_c - nominal_c),  y_c >= 0,
                    y_c >= shortage (nominal_c + deviation_c - z_c) - theta,
                    y_c >= idle (z_c - nominal_c - deviation_c) - theta,
                    theta >= 0,  sum_c z_c <= budget,  z >= 0.

    For integer gamma the deviation polytope has integral vertices, where the
    chord equals the loss, and a convex function of xi attains its maximum at a
    vertex, so the program minimizes the exact worst-case loss. For fractional
    gamma one vertex coordinate is fractional, the chord overstates the loss
    there, and the program minimizes a conservative upper bound. gamma = 0 is
    the nominal problem, and gamma >= n lets every county deviate.

    ``integer=True`` makes the crews whole, at most ``floor(budget)`` of them,
    and minimizes the same program exactly with a search in place of branch
    and bound. At the optimum y_c = max(l(z_c, nominal_c), l(z_c, peak_c) -
    theta), so for fixed theta the crews solve a separable convex problem,
    which a unit-increment greedy solves exactly. For a fixed plan the best
    theta is zero or one of its deviation gains l(z_c, peak_c) - l(z_c,
    nominal_c), and with whole crews these take fewer than 1 + 2 n + shortage
    / (shortage + idle) * sum(deviation) values. The search evaluates the
    program at every such theta in closed form and runs the greedy at the
    smallest theta that attains the least value.

    Crews are clipped at zero and kept within the fleet, and the objective is
    the program's value recomputed at them: the plan's worst-case loss for
    integer gamma and an upper bound on it otherwise.
    """
    nominal, deviation = _county_values(nominal, "nominal"), _county_values(deviation, "deviation")
    if nominal.shape != deviation.shape:
        raise ValueError(f"nominal and deviation shapes differ: {nominal.shape} and {deviation.shape}")
    counties = len(nominal)
    budget = _fleet(budget, integer)
    gamma = float(gamma)
    if not (np.isfinite(gamma) and gamma >= 0):
        raise ValueError(f"gamma must be finite and nonnegative, got {gamma}")
    shortage, idle = _costs(shortage, idle)
    peak = nominal + deviation

    if integer:
        start = time.perf_counter()
        crews = _robust_search(nominal, deviation, budget, gamma, shortage, idle)
        seconds, status = time.perf_counter() - start, "Optimal (exact search over theta)"
    else:
        eye = sparse.eye_array(counties)
        theta = sparse.csr_array(-np.ones((counties, 1)))
        matrix = sparse.block_array([
            [-shortage * eye, -eye, None],
            [idle * eye, -eye, None],
            [-shortage * eye, -eye, theta],
            [idle * eye, -eye, theta],
            [sparse.csr_array(np.ones((1, counties))), None, None],
        ], format="csr")
        rhs = np.concatenate([-shortage * nominal, idle * nominal, -shortage * peak, idle * peak, [budget]])
        cost = np.concatenate([np.zeros(counties), np.ones(counties), [gamma]])
        bounds = np.column_stack([np.zeros(len(cost)), np.full(len(cost), np.inf)])
        solution, seconds, status = _solve(cost, matrix, rhs, bounds, _integrality(len(cost), counties, False),
                                           MIP_TIME_LIMIT)
        crews = _plan(solution, status, counties, budget, False)
    return Allocation(crews, _robust_value(crews, nominal, peak, gamma, shortage, idle), seconds, status)


def integer_expected_loss_allocation(distributions, budget, shortage=SHORTAGE_COST, idle=IDLE_COST):
    """Exactly minimize summed expected loss with whole crews, at most ``floor(budget)`` of them.

    ``distributions`` holds each county's demand support and probabilities, as
    for ``expected_loss_dispatch``, and counties are independent. The k-th crew
    sent to a county with demand D changes its expected loss by
    ``-shortage + (shortage + idle) E[min(max(k - D, 0), 1)]``. Expected loss
    is convex in crews, so these increments never decrease in k, and taking
    the most negative increments across counties until they stop being
    negative or the fleet runs out is exact for this separable problem.
    Increments are rounded to 12 decimals, as in ``expected_loss_dispatch``,
    so that ties survive floating-point noise. A tie goes to the county with
    the larger expected demand, then to the earlier county on the roster.
    Returns integer crew counts.
    """
    distributions = list(distributions)
    units = int(_fleet(budget, True))
    shortage, idle = _costs(shortage, idle)
    increments = []
    for county, (demand, probability) in enumerate(distributions):
        demand = _county_values(demand, "Demand support")
        probability = _probabilities(probability, len(demand))
        crews = np.arange(1, min(units, math.ceil(demand.max())) + 1)
        covered = np.clip(crews[:, None] - demand, 0, 1) @ probability
        change = np.round(-shortage + (shortage + idle) * covered, 12)
        mean = round(float(probability @ demand), 12)
        increments.extend((delta, -mean, county) for delta in change[change < 0])
    increments.sort()
    allocation = np.zeros(len(distributions), dtype=int)
    for _, _, county in increments[:units]:
        allocation[county] += 1
    return allocation
