"""Joint storm scenarios, storm-scaled fleets, and the practitioner and quantile baselines."""

import numpy as np
import pytest

from storm_join import baselines
from storm_join.joint_scenarios import storm_scenarios


def fitting_history():
    """Three historical storms with two counties each; features are (wind, distance)."""
    storms = np.array(["AL01", "AL01", "AL02", "AL02", "AL03", "AL03"])
    x = np.array([[100.0, 10.0], [60.0, 200.0], [40.0, 20.0], [35.0, 150.0], [120.0, 5.0], [80.0, 90.0]])
    fraction = np.array([0.30, 0.02, 0.05, 0.00, 0.60, 0.10])
    return storms, x, fraction


def test_each_scenario_is_one_whole_storm_rescaled_to_query_customers():
    storms, x, fraction = fitting_history()
    query_x = np.array([[100.0, 10.0], [60.0, 200.0]])  # identical to AL01's two counties
    customers = np.array([200_000.0, 10_000.0])
    scenarios = storm_scenarios(storms, x, fraction, query_x, customers)
    assert scenarios.storm_ids[0] == "AL01" and scenarios.distance[0] == pytest.approx(0)
    np.testing.assert_allclose(scenarios.demand[0], [0.30 * 200, 0.02 * 10])
    np.testing.assert_allclose(scenarios.probabilities, np.full(3, 1 / 3))
    for scenario, storm in zip(scenarios.matched, scenarios.storm_ids):
        assert set(storms[scenario]) == {storm}  # every county in a scenario comes from the same storm
    assert np.all(np.diff(scenarios.distance) >= 0)


def test_nearest_storms_are_kept_and_quantities_follow_the_probabilities():
    storms, x, fraction = fitting_history()
    query_x = np.array([[110.0, 8.0], [70.0, 120.0]])
    scenarios = storm_scenarios(storms, x, fraction, query_x, np.array([100_000.0, 50_000.0]), storms=2)
    assert len(scenarios.storm_ids) == 2 and set(scenarios.storm_ids) == {"AL01", "AL03"}
    np.testing.assert_allclose(scenarios.mean(), scenarios.demand.mean(axis=0))
    marginals = list(scenarios.marginals())
    assert all(np.isclose(probability.sum(), 1) for _, probability in marginals)
    np.testing.assert_allclose(scenarios.quantile(0.9), scenarios.demand.max(axis=0))
    np.testing.assert_allclose(scenarios.quantile(0.5), scenarios.demand.min(axis=0))
    half = storm_scenarios(storms, x, fraction, query_x, np.array([100_000.0, 50_000.0]), storms=2,
                           customers_per_crew=500)
    np.testing.assert_allclose(half.demand, 2 * scenarios.demand)


def test_kernel_weights_favor_nearer_storms_and_flatten_with_bandwidth():
    storms, x, fraction = fitting_history()
    query_x = np.array([[110.0, 8.0], [70.0, 120.0]])
    customers = np.array([100_000.0, 50_000.0])
    sharp = storm_scenarios(storms, x, fraction, query_x, customers, bandwidth=0.5)
    smooth = storm_scenarios(storms, x, fraction, query_x, customers, bandwidth=4.0)
    uniform = storm_scenarios(storms, x, fraction, query_x, customers)
    assert np.isclose(sharp.probabilities.sum(), 1) and np.all(np.diff(sharp.probabilities) <= 1e-12)
    assert sharp.probabilities[0] > smooth.probabilities[0] > uniform.probabilities[0]
    assert uniform.effective_scenarios() == pytest.approx(3)
    assert sharp.effective_scenarios() < smooth.effective_scenarios() < 3
    np.testing.assert_allclose(sharp.demand, uniform.demand)  # weights change, scenarios do not
    with pytest.raises(ValueError):
        storm_scenarios(storms, x, fraction, query_x, customers, bandwidth=0.0)


def test_scenario_inputs_are_validated():
    storms, x, fraction = fitting_history()
    with pytest.raises(ValueError):
        storm_scenarios(storms[:-1], x, fraction, x[:1], np.ones(1))
    with pytest.raises(ValueError):
        storm_scenarios(storms, x, fraction, x[:1], np.ones(1), storms=0)


def test_fleets_and_proportional_rules():
    sizes = [2, 3]
    forecast = np.array([4.0, 6.0, 1.0, 1.0, 2.0])
    budgets = baselines.fleet_budgets(forecast, sizes, 0.25)
    np.testing.assert_allclose(budgets, [2.5, 1.0])
    plan = baselines.practitioner_dispatch(np.array([100.0, 300.0, 1.0, 1.0, 1.0]),
                                           np.array([1.0, 1.0, 0.0, 0.0, 0.0]), sizes, budgets)
    np.testing.assert_allclose(plan, [0.625, 1.875, 1 / 3, 1 / 3, 1 / 3])  # equal split when no county overlaps
    capped = baselines.capped_dispatch(np.array([1.0, 0.5, 3.0, 1.0, 0.0]), sizes, np.array([2.0, 2.0]))
    np.testing.assert_allclose(capped, [1.0, 0.5, 1.5, 0.5, 0.0])  # the second storm is scaled to its fleet
    with pytest.raises(ValueError):
        baselines.fleet_budgets(forecast, sizes, -0.1)


def test_quantile_forecast_tracks_the_requested_fractile():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (400, 2))
    fraction = np.clip(0.2 * x[:, 0] + rng.exponential(0.05, 400), 0, 1)
    weights = np.full(400, 1 / 400)
    low = baselines.quantile_fraction_forecast(x, fraction, weights, x, 0.5, 0.0)
    high = baselines.quantile_fraction_forecast(x, fraction, weights, x, 0.8, 0.0)
    assert np.mean(fraction <= high) == pytest.approx(0.8, abs=0.05)
    assert np.all(high >= low - 1e-9)
    customers = np.full(400, 10_000.0)
    alpha = baselines.select_quantile_alpha(x, fraction, weights, (x, fraction * customers, customers, weights), 0.8)
    assert alpha in baselines.QUANTILE_ALPHAS
    assert baselines.pinball_loss([1.0, 0.0], [0.0, 1.0], 0.8, [0.5, 0.5]) == pytest.approx(0.5 * 0.8 + 0.5 * 0.2)
