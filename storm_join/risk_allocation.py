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
of ``expected_loss_dispatch``. HiGHS solves the programs through SciPy, and
each reported objective is recomputed from the returned crews.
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


@dataclass(frozen=True)
class Allocation:
    """A crew plan, its objective value, the HiGHS wall time in seconds, and the HiGHS status message."""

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


def _solve(cost, matrix, upper, lower, integrality):
    """Minimize ``cost @ x`` subject to ``matrix @ x <= upper`` and ``x >= lower`` with HiGHS.

    Mixed-integer programs run to zero relative gap, which leaves HiGHS's
    default absolute gap of 1e-6 as the stopping rule.
    """
    options = {**HIGHS_OPTIONS, "mip_rel_gap": 0.0} if integrality.any() else {**HIGHS_OPTIONS}
    bounds = np.column_stack([lower, np.full(len(lower), np.inf)])
    start = time.perf_counter()
    result = linprog(cost, A_ub=matrix, b_ub=upper, bounds=bounds, method="highs", options=options,
                     integrality=integrality)
    seconds = time.perf_counter() - start
    if result.status != 0:
        raise RuntimeError(f"HiGHS did not solve the allocation program: {result.message}")
    return result.x, seconds, result.message


def _plan(solution, counties, budget, integer):
    """Read the crews from a solution, clipped at zero, rounded if whole, and kept within the fleet.

    A continuous plan that solver tolerance leaves above the fleet is scaled
    down onto it.
    """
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
    objective is the CVaR alone. ``integer=True`` makes the crews whole, at
    most ``floor(budget)`` of them, and leaves the other variables continuous.
    HiGHS proves whole-crew plans optimal only to an absolute gap of 1e-6, so
    there the tie weight separates only plans whose expected losses differ by
    more than about 1. Crews are clipped at zero and kept within the fleet,
    and the objective is recomputed from them.
    """
    demand = _scenarios(demand)
    scenarios, counties = demand.shape
    probabilities = _probabilities(probabilities, scenarios)
    budget, alpha = _fleet(budget, integer), _alpha(alpha)
    risk_weight = float(risk_weight)
    if not 0 <= risk_weight <= 1:
        raise ValueError(f"risk_weight must lie in [0, 1], got {risk_weight}")
    shortage, idle = _costs(shortage, idle)

    cells = scenarios * counties
    column = sparse.csr_array(np.ones((scenarios, 1)))
    row = sparse.csr_array(np.ones((1, counties)))
    matrix = sparse.block_array([
        [-sparse.kron(column, sparse.eye_array(counties)), -sparse.eye_array(cells), None, None],
        [sparse.csr_array(np.full((scenarios, counties), idle)),
         (shortage + idle) * sparse.kron(sparse.eye_array(scenarios), row), -column, -sparse.eye_array(scenarios)],
        [row, None, None, None],
    ], format="csr")
    upper = np.concatenate([-demand.ravel(), idle * demand.sum(axis=1), [budget]])
    mean_weight = 1 - risk_weight if risk_weight < 1 else CVAR_TIE_WEIGHT
    cost = np.concatenate([
        np.full(counties, mean_weight * idle), mean_weight * (shortage + idle) * np.repeat(probabilities, counties),
        [risk_weight], risk_weight * probabilities / (1 - alpha),
    ])
    lower = np.concatenate([np.zeros(counties + cells), [-np.inf], np.zeros(scenarios)])
    solution, seconds, status = _solve(cost, matrix, upper, lower, _integrality(len(cost), counties, integer))

    crews = _plan(solution, counties, budget, integer)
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
    ``integer=True`` makes the crews whole, at most ``floor(budget)`` of them.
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
    eye = sparse.eye_array(counties)
    theta = sparse.csr_array(-np.ones((counties, 1)))
    matrix = sparse.block_array([
        [-shortage * eye, -eye, None],
        [idle * eye, -eye, None],
        [-shortage * eye, -eye, theta],
        [idle * eye, -eye, theta],
        [sparse.csr_array(np.ones((1, counties))), None, None],
    ], format="csr")
    upper = np.concatenate([-shortage * nominal, idle * nominal, -shortage * peak, idle * peak, [budget]])
    cost = np.concatenate([np.zeros(counties), np.ones(counties), [gamma]])
    solution, seconds, status = _solve(cost, matrix, upper, np.zeros(len(cost)),
                                       _integrality(len(cost), counties, integer))

    crews = _plan(solution, counties, budget, integer)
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
