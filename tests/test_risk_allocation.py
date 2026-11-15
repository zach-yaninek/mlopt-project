"""Risk-aware allocation programs against brute force on small synthetic storms."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from storm_join import risk_allocation
from storm_join.allocation_backtest import expected_loss_dispatch
from storm_join.risk_allocation import (
    CVAR_TIE_WEIGHT, budgeted_robust_allocation, cvar, integer_expected_loss_allocation, mean_cvar_allocation,
    scenario_losses,
)


SHORTAGE, IDLE = 4.0, 1.0


def joint_demand(rng, scenarios, counties):
    """Draw correlated storm scenarios: a shared severity times county exposure, with some counties spared."""
    severity = rng.gamma(1.0, 1.0, (scenarios, 1))
    demand = severity * rng.uniform(0, 8, counties) * rng.uniform(0.5, 1.5, (scenarios, counties))
    demand[rng.random((scenarios, counties)) < 0.2] = 0
    return np.round(demand, 2)


def plan_losses(plans, demand):
    """Total loss of every plan (rows of ``plans``) in every scenario (rows of ``demand``)."""
    gap = demand[None, :, :] - np.atleast_2d(plans)[:, None, :]
    return (SHORTAGE * np.maximum(gap, 0) + IDLE * np.maximum(-gap, 0)).sum(axis=2)


def tail_mean(losses, probabilities, alpha):
    """Average the worst 1 - alpha of the mass in each row, taking only part of the atom that straddles VaR."""
    losses = np.atleast_2d(losses)
    order = np.argsort(-losses, axis=1, kind="stable")
    mass = probabilities[order]
    taken = np.clip(1 - alpha - (np.cumsum(mass, axis=1) - mass), 0, mass)
    return (taken * np.take_along_axis(losses, order, axis=1)).sum(axis=1) / (1 - alpha)


def scalarized(mean, tail, weight):
    """The objective mean_cvar_allocation minimizes, with the expected-loss tie weight at full risk weight."""
    return tail + CVAR_TIE_WEIGHT * mean if weight == 1 else (1 - weight) * mean + weight * tail


def lattice(counties, budget, per_crew):
    """Every plan with crews in multiples of 1 / per_crew that fits within an integer budget."""
    ticks = np.arange(round(budget * per_crew) + 1) / per_crew
    plans = np.array(list(product(ticks, repeat=counties)))
    return plans[plans.sum(axis=1) <= budget + 1e-9]


def assert_grid_optimal(allocation, plans, demand, probabilities, alpha, weight, tolerance=1e-7, exact_ties=True):
    """Check the plan attains the grid minimum and that its reported objective is exact and near the minimum.

    With ``exact_ties`` a plan for full risk weight must also have the least
    expected loss among the grid plans with the least CVaR.
    """
    losses = plan_losses(plans, demand)
    mean, tail = losses @ probabilities, tail_mean(losses, probabilities, alpha)
    chosen = scenario_losses(allocation, demand)
    chosen_mean, chosen_tail = probabilities @ chosen, tail_mean(chosen, probabilities, alpha)[0]
    assert scalarized(chosen_mean, chosen_tail, weight) == pytest.approx(
        scalarized(mean, tail, weight).min(), abs=tolerance)
    assert allocation.objective == pytest.approx((1 - weight) * chosen_mean + weight * chosen_tail, abs=1e-9)
    best = ((1 - weight) * mean + weight * tail).min()
    slack = CVAR_TIE_WEIGHT * mean.max() if weight == 1 else 0.0  # the tie weight may trade a little CVaR
    assert best - tolerance <= allocation.objective <= best + slack + tolerance
    if weight == 1 and exact_ties:
        least_cvar = tail <= tail.min() + 1e-9
        assert chosen_mean <= mean[least_cvar].min() + 1e-2  # 1e-9 of CVaR is worth 1e-3 at weight 1e-6


def worst_case(plans, nominal, deviation, gamma):
    """Enumerate the integral vertices of the deviation set and return each plan's largest total loss."""
    vertices = np.array([xi for xi in product((0, 1), repeat=len(nominal)) if sum(xi) <= gamma], dtype=float)
    return plan_losses(plans, nominal + deviation * vertices).max(axis=1)


def marginals(demand, probabilities):
    """Collapse joint scenarios to each county's own demand distribution."""
    for column in demand.T:
        support, index = np.unique(column, return_inverse=True)
        yield support, np.bincount(index, weights=probabilities, minlength=len(support))


def expected_loss(plan, distributions):
    return sum(
        probability @ (SHORTAGE * np.maximum(demand - z, 0) + IDLE * np.maximum(z - demand, 0))
        for z, (demand, probability) in zip(plan, distributions, strict=True)
    )


def assert_whole_and_feasible(crews, budget):
    assert np.array_equal(crews, np.round(crews)) and crews.min() >= 0 and crews.sum() <= np.floor(budget)


def test_cvar_splits_the_atom_that_straddles_var():
    losses = np.array([20.0, 0.0, 10.0, 10.0, 100.0])  # unsorted, repeated, and an impossible extreme
    probabilities = np.array([0.2, 0.5, 0.15, 0.15, 0.0])
    assert cvar(losses, probabilities, 0.0) == pytest.approx(7.0)
    assert cvar(losses, probabilities, 0.5) == pytest.approx((0.2 * 20 + 0.3 * 10) / 0.5)
    assert cvar(losses, probabilities, 0.7) == pytest.approx((0.2 * 20 + 0.1 * 10) / 0.3)  # 0.1 of the 0.3 at 10
    assert cvar(losses, probabilities, 0.8) == pytest.approx(20.0)
    assert cvar(losses, probabilities, 0.95) == pytest.approx(20.0)


@pytest.mark.parametrize("seed", range(40))
def test_cvar_matches_the_sorted_tail_and_rockafellar_uryasev(seed):
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 12))
    losses = rng.uniform(0, 50, size) if seed % 2 else rng.integers(0, 4, size).astype(float)
    if seed % 3:
        probabilities = rng.dirichlet(np.ones(size))
    else:
        probabilities = rng.multinomial(20, np.ones(size) / size) / 20  # zero atoms and exact tail boundaries
    for alpha in (0.0, 0.05 * rng.integers(1, 20), rng.uniform(0, 1), 0.9, 0.99):
        value = cvar(losses, probabilities, alpha)
        assert value == pytest.approx(tail_mean(losses, probabilities, alpha)[0], abs=1e-9)
        objective = losses + np.maximum(losses - losses[:, None], 0) @ probabilities / (1 - alpha)
        assert value == pytest.approx(objective.min(), abs=1e-9)  # Rockafellar-Uryasev at every t on the support
    assert cvar(losses, probabilities, 0.0) == pytest.approx(probabilities @ losses, abs=1e-12)


def test_probabilities_need_only_sum_to_one_within_tolerance():
    nearly = [0.5, 0.5 + 5e-10]
    assert cvar([1.0, 3.0], nearly, 0.0) == pytest.approx(1 + 2 * nearly[1] / sum(nearly), abs=1e-12)  # normalized
    with pytest.raises(ValueError):
        cvar([1.0, 3.0], [0.5, 0.5 + 2e-9], 0.0)


def test_scenario_losses_add_county_shortage_and_idle_costs():
    demand = np.array([[3.0, 0.0, 2.5], [1.0, 4.0, 2.5]])
    expected = [SHORTAGE * 1 + IDLE * 1, IDLE * 1 + SHORTAGE * 3]
    assert scenario_losses([2.0, 1.0, 2.5], demand).tolist() == pytest.approx(expected)
    allocation = mean_cvar_allocation(demand, [0.5, 0.5], 0.0, 0.5)
    assert scenario_losses(allocation, demand).tolist() == pytest.approx([SHORTAGE * 5.5, SHORTAGE * 7.5])


@pytest.mark.parametrize("seed", range(15))
def test_risk_neutral_plan_attains_the_marginal_expected_loss_optimum(seed):
    rng = np.random.default_rng(100 + seed)
    demand = joint_demand(rng, int(rng.integers(1, 15)), int(rng.integers(1, 6)))
    probabilities = rng.dirichlet(np.ones(len(demand)))
    budget = float(rng.choice([0.0, 3.5, 10.0, 25.0, 500.0]))
    allocation = mean_cvar_allocation(demand, probabilities, budget, rng.uniform(0, 0.99), risk_weight=0)
    dispatch = expected_loss_dispatch(list(marginals(demand, probabilities)), budget=budget)
    assert allocation.crews.min() >= 0 and allocation.crews.sum() <= budget + 1e-9
    assert allocation.objective == pytest.approx(probabilities @ scenario_losses(dispatch, demand), abs=1e-7)
    assert "Optimal" in allocation.status and allocation.seconds >= 0


@pytest.mark.parametrize("seed", range(6))
def test_one_county_plan_is_optimal_over_every_kink(seed):
    rng = np.random.default_rng(200 + seed)
    demand = joint_demand(rng, int(rng.integers(2, 9)), 1)
    demand[0] = rng.uniform(1, 10)  # some scenario needs crews, so the budget is positive
    probabilities = rng.dirichlet(np.ones(len(demand)))
    budget = float(rng.uniform(0.5, 1.2) * demand.max())
    point = demand[:, 0]
    crossings = (SHORTAGE * point[:, None] + IDLE * point[None, :]) / (SHORTAGE + IDLE)  # two scenario losses meet
    plans = np.concatenate([np.linspace(0, budget, 501), point, crossings.ravel()])
    plans = plans[plans <= budget][:, None]
    for alpha, weight in product((0.0, 0.5, 0.8, 0.95), (0.0, 0.3, 0.7, 1.0)):
        allocation = mean_cvar_allocation(demand, probabilities, budget, alpha, weight)
        assert_grid_optimal(allocation, plans, demand, probabilities, alpha, weight)


@pytest.mark.parametrize("seed", range(6))
def test_two_county_plan_is_optimal_on_a_lattice_holding_every_vertex(seed):
    """With integer demand and budget and shortage + idle = 5, the objective is linear between the lines
    z_c = k / 5 and z_1 +- z_2 = k / 5, so all vertices of its pieces lie on the 0.1 lattice."""
    rng = np.random.default_rng(300 + seed)
    scenarios = int(rng.integers(2, 8))
    demand = rng.integers(0, 7, (scenarios, 2)).astype(float)
    probabilities = rng.dirichlet(np.ones(scenarios))
    budget = float(rng.integers(1, 10))
    plans = lattice(2, budget, 10)
    for alpha, weight in product((0.0, 0.6, 0.9), (0.0, 0.5, 1.0)):
        allocation = mean_cvar_allocation(demand, probabilities, budget, alpha, weight)
        assert_grid_optimal(allocation, plans, demand, probabilities, alpha, weight)


def test_full_risk_weight_breaks_cvar_ties_by_expected_loss():
    demand = np.array([[20.0, 2.0], [0.0, 2.0]])  # the worst decile is the first scenario alone
    for order in ([0, 1], [1, 0]):
        allocation = mean_cvar_allocation(demand[:, order], [0.1, 0.9], 10, 0.9, risk_weight=1)
        assert allocation.crews.tolist() == pytest.approx(np.array([8.0, 2.0])[order])  # (10 - y, y), y <= 2, lose 48
        assert allocation.objective == pytest.approx(48.0)


@pytest.mark.parametrize("seed", range(4))
def test_risk_weight_trades_expected_loss_for_cvar(seed):
    rng = np.random.default_rng(400 + seed)
    demand = joint_demand(rng, 30, 5)
    probabilities = rng.dirichlet(np.ones(30))
    budget = 0.5 * float(probabilities @ demand.sum(axis=1))
    means, tails = [], []
    for weight in np.linspace(0, 1, 11):
        losses = scenario_losses(mean_cvar_allocation(demand, probabilities, budget, 0.9, weight), demand)
        means.append(probabilities @ losses)
        tails.append(cvar(losses, probabilities, 0.9))
    assert np.all(np.diff(tails) <= 1e-7) and np.all(np.diff(means) >= -1e-7)
    assert tails[0] - tails[-1] > 1 and means[-1] - means[0] > 1  # the frontier is not a single plan


def test_robust_plan_balances_nominal_idle_against_peak_shortage():
    allocation = budgeted_robust_allocation([10.0], [5.0], 20, 1)
    assert allocation.crews.tolist() == pytest.approx([14.0])  # 4 idle at 10 equals 1 short at 15
    assert allocation.objective == pytest.approx(4.0)
    assert budgeted_robust_allocation([10.0], [5.0], 12, 1).objective == pytest.approx(12.0)


@pytest.mark.parametrize("seed", range(10))
def test_robust_objective_is_the_enumerated_worst_case(seed):
    rng = np.random.default_rng(500 + seed)
    counties = int(rng.integers(1, 6))
    nominal, deviation = rng.uniform(0, 10, counties), rng.uniform(0, 8, counties)
    budget = float(rng.uniform(0, 1.2) * (nominal + deviation).sum())
    for gamma in range(counties + 2):
        allocation = budgeted_robust_allocation(nominal, deviation, budget, gamma)
        assert allocation.crews.min() >= 0 and allocation.crews.sum() <= budget + 1e-9
        assert allocation.objective == pytest.approx(
            worst_case(allocation.crews, nominal, deviation, gamma)[0], abs=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_robust_plan_is_optimal_on_a_lattice_holding_every_vertex(seed):
    """Each integral vertex's loss has the kinks of the two-county lattice test, and a fractional gamma's
    bound mixes the worst cases at floor(gamma) and the next integer, so all minima lie on the 0.1 lattice."""
    rng = np.random.default_rng(600 + seed)
    counties = 1 + seed % 2
    nominal = rng.integers(0, 7, counties).astype(float)
    deviation = rng.integers(0, 6, counties).astype(float)
    budget = float(rng.integers(0, 12))
    plans = lattice(counties, budget, 10)
    for gamma in (0, 0.3, 0.5, 1, 1.5, 2):
        allocation = budgeted_robust_allocation(nominal, deviation, budget, gamma)
        whole, part = int(gamma), gamma - int(gamma)
        bound = ((1 - part) * worst_case(plans, nominal, deviation, whole)
                 + part * worst_case(plans, nominal, deviation, whole + 1))
        assert allocation.objective == pytest.approx(bound.min(), abs=1e-7)


def test_robust_without_deviations_is_the_nominal_problem():
    nominal, deviation = np.array([3.0, 0.0, 7.5, 2.0]), np.array([4.0, 9.0, 1.0, 0.0])
    for budget in (0.0, 5.0, 12.5, 30.0):
        allocation = budgeted_robust_allocation(nominal, deviation, budget, 0)
        point_masses = [(np.array([d]), np.array([1.0])) for d in nominal]
        dispatch = expected_loss_dispatch(point_masses, budget=budget)
        assert allocation.objective == pytest.approx(SHORTAGE * max(nominal.sum() - budget, 0), abs=1e-9)
        assert allocation.objective == pytest.approx(plan_losses(dispatch, nominal[None]).item(), abs=1e-9)


def test_fractional_gamma_bounds_the_worst_case_from_above():
    rng = np.random.default_rng(7)
    nominal, deviation = rng.uniform(0, 10, 4), rng.uniform(0, 8, 4)
    for gamma in (0.5, 1.3, 2.7):
        allocation = budgeted_robust_allocation(nominal, deviation, 12.0, gamma)
        whole, part = int(gamma), gamma - int(gamma)
        lower, upper = (worst_case(allocation.crews, nominal, deviation, g)[0] for g in (whole, whole + 1))
        fractional = np.array([
            np.array(xi, dtype=float) + part * np.eye(4)[c]
            for xi in product((0, 1), repeat=4) if sum(xi) == whole for c in range(4) if xi[c] == 0
        ])
        exact = max(lower, plan_losses(allocation.crews, nominal + deviation * fractional).max())
        assert allocation.objective == pytest.approx(lower + part * (upper - lower), abs=1e-9)
        assert lower <= exact <= allocation.objective + 1e-9 <= upper + 2e-9


@pytest.mark.parametrize("seed", range(8))
def test_integer_mean_cvar_matches_enumeration(seed):
    rng = np.random.default_rng(700 + seed)
    counties, scenarios = int(rng.integers(1, 4)), int(rng.integers(2, 8))
    demand = joint_demand(rng, scenarios, counties)
    probabilities = rng.dirichlet(np.ones(scenarios))
    budget = float(rng.uniform(0, 7))
    plans = lattice(counties, np.floor(budget), 1)
    for alpha, weight in ((0.0, 0.0), (0.8, 0.5), (0.9, 1.0)):
        whole = mean_cvar_allocation(demand, probabilities, budget, alpha, weight, integer=True)
        relaxed = mean_cvar_allocation(demand, probabilities, budget, alpha, weight)
        assert_whole_and_feasible(whole.crews, budget)
        assert_grid_optimal(whole, plans, demand, probabilities, alpha, weight, tolerance=1e-6, exact_ties=False)
        slack = CVAR_TIE_WEIGHT * probabilities @ scenario_losses(whole, demand) if weight == 1 else 0.0
        assert whole.objective >= relaxed.objective - slack - 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_integer_robust_matches_enumeration(seed):
    rng = np.random.default_rng(800 + seed)
    counties = int(rng.integers(1, 4))
    nominal, deviation = rng.uniform(0, 5, counties), rng.uniform(0, 4, counties)
    budget = float(rng.uniform(0, 8))
    plans = lattice(counties, np.floor(budget), 1)
    for gamma in range(counties + 1):
        whole = budgeted_robust_allocation(nominal, deviation, budget, gamma, integer=True)
        relaxed = budgeted_robust_allocation(nominal, deviation, budget, gamma)
        assert_whole_and_feasible(whole.crews, budget)
        assert whole.objective == pytest.approx(worst_case(plans, nominal, deviation, gamma).min(), abs=1e-6)
        assert whole.objective >= relaxed.objective - 1e-9


@pytest.mark.parametrize("seed", range(20))
def test_integer_expected_loss_matches_enumeration(seed):
    rng = np.random.default_rng(900 + seed)
    distributions = []
    for _ in range(rng.integers(1, 5)):
        support = int(rng.integers(1, 6))
        demand = rng.uniform(0, 6, support) if seed % 2 else rng.integers(0, 5, support).astype(float)
        distributions.append((demand, rng.dirichlet(np.ones(support))))
    budget = float(rng.uniform(0, 9))
    crews = integer_expected_loss_allocation(distributions, budget)
    assert crews.dtype.kind == "i"
    assert_whole_and_feasible(crews, budget)
    plans = lattice(len(distributions), np.floor(budget), 1)
    best = min(expected_loss(plan, distributions) for plan in plans)
    assert expected_loss(crews, distributions) == pytest.approx(best, abs=1e-9)
    relaxed = expected_loss_dispatch(distributions, budget=budget)
    assert expected_loss(crews, distributions) >= expected_loss(relaxed, distributions) - 1e-9


def test_integer_expected_loss_ties_favor_larger_expected_demand_then_roster_order():
    small, large = (np.array([3.0]), np.array([1.0])), (np.array([5.0]), np.array([1.0]))
    assert integer_expected_loss_allocation([small, large], 2).tolist() == [0, 2]
    assert integer_expected_loss_allocation([small, large], 6.9).tolist() == [1, 5]
    assert integer_expected_loss_allocation([small, large], 20).tolist() == [3, 5]  # no crew past certain demand
    same = (np.array([0.0, 10.0]), np.array([0.1, 0.9]))
    assert integer_expected_loss_allocation([same, same, same], 4).tolist() == [4, 0, 0]
    support, mass = np.array([5.0, 3.0, 7.0, 1.0, 4.0]), np.array([0.26, 0.3, 0.19, 0.15, 0.1])
    order = [3, 4, 2, 1, 0]  # the same distribution, whose fifth increment sums 4e-16 differently
    assert integer_expected_loss_allocation([(support[order], mass[order]), (support, mass)], 9).tolist() == [5, 4]


def test_plans_are_repaired_and_scored_from_the_crews_alone(monkeypatch):
    def sloppy(cost, **_):
        solution = np.full(len(cost), 7.0)  # nonsense for every variable but the crews
        solution[:2] = [-1e-10, 5.0 + 1e-7]
        return OptimizeResult(x=solution, status=0, message="sloppy")

    monkeypatch.setattr(risk_allocation, "linprog", sloppy)
    demand, probabilities = np.array([[3.0, 4.0], [0.0, 6.0]]), np.array([0.5, 0.5])
    allocation = mean_cvar_allocation(demand, probabilities, 5.0, 0.5, risk_weight=0.5)
    assert allocation.crews[0] == 0 and allocation.crews.sum() <= 5.0 and allocation.status == "sloppy"
    losses = scenario_losses(allocation, demand)
    assert allocation.objective == pytest.approx(0.5 * probabilities @ losses + 0.5 * cvar(losses, probabilities, 0.5))
    assert budgeted_robust_allocation([3.0, 4.0], [1.0, 2.0], 5.4, 1, integer=True).crews.tolist() == [0, 5]

    monkeypatch.setattr(risk_allocation, "linprog", lambda cost, **_: OptimizeResult(x=None, status=4, message="stuck"))
    with pytest.raises(RuntimeError, match="stuck"):
        mean_cvar_allocation(demand, probabilities, 5.0, 0.5)


DEMAND = np.array([[1.0, 2.0], [3.0, 0.0]])
HALVES = np.array([0.5, 0.5])


@pytest.mark.parametrize("call", [
    pytest.param(lambda: mean_cvar_allocation(DEMAND[0], HALVES, 5, 0.9), id="demand-vector"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES[:1], 5, 0.9), id="probability-count"),
    pytest.param(lambda: mean_cvar_allocation(-DEMAND, HALVES, 5, 0.9), id="negative-demand"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND * np.nan, HALVES, 5, 0.9), id="missing-demand"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, [0.5, 0.6], 5, 0.9), id="probability-sum"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, [1.5, -0.5], 5, 0.9), id="negative-probability"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, -1, 0.9), id="negative-budget"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, np.inf, 0.9), id="infinite-budget"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, 5, 1.0), id="alpha-one"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, 5, -0.1), id="alpha-negative"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, 5, np.nan), id="alpha-missing"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, 5, 0.9, risk_weight=1.5), id="risk-weight"),
    pytest.param(lambda: mean_cvar_allocation(DEMAND, HALVES, 5, 0.9, shortage=-4), id="negative-cost"),
    pytest.param(lambda: cvar([1.0, 2.0], [0.5, 0.4], 0.5), id="cvar-probability-sum"),
    pytest.param(lambda: cvar([1.0, 2.0], [0.5, 0.5, 0.0], 0.5), id="cvar-probability-count"),
    pytest.param(lambda: cvar([[1.0, 2.0]], HALVES, 0.5), id="cvar-loss-matrix"),
    pytest.param(lambda: cvar([1.0, 2.0], HALVES, 1.0), id="cvar-alpha-one"),
    pytest.param(lambda: cvar([1.0, 2.0], HALVES, -0.5), id="cvar-alpha-negative"),
    pytest.param(lambda: scenario_losses([1.0, 2.0, 3.0], DEMAND), id="losses-crew-count"),
    pytest.param(lambda: scenario_losses([1.0, 2.0], DEMAND[0]), id="losses-demand-vector"),
    pytest.param(lambda: budgeted_robust_allocation([1.0, 2.0], [1.0], 5, 1), id="robust-shapes"),
    pytest.param(lambda: budgeted_robust_allocation([1.0, -2.0], [1.0, 1.0], 5, 1), id="robust-negative-nominal"),
    pytest.param(lambda: budgeted_robust_allocation([1.0, 2.0], [1.0, -1.0], 5, 1), id="robust-negative-deviation"),
    pytest.param(lambda: budgeted_robust_allocation([1.0, 2.0], [1.0, 1.0], 5, -1), id="robust-negative-gamma"),
    pytest.param(lambda: integer_expected_loss_allocation([([-1.0], [1.0])], 3), id="greedy-negative-demand"),
    pytest.param(lambda: integer_expected_loss_allocation([([1.0, 2.0], [0.5, 0.4])], 3), id="greedy-probability-sum"),
    pytest.param(lambda: integer_expected_loss_allocation([([1.0, 2.0], [1.0])], 3), id="greedy-probability-count"),
    pytest.param(lambda: integer_expected_loss_allocation([([1.0], [1.0])], -1), id="greedy-negative-budget"),
])
def test_invalid_inputs_raise_value_error(call):
    with pytest.raises(ValueError):
        call()
