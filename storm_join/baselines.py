"""Storm-scaled fleets and simple allocation baselines.

Each storm's fleet can be a fraction of its decision-time demand forecast. The
practitioner rule splits a fleet in proportion to customers served times the
forecast 34-knot overlap. The quantile baseline forecasts each county's
critical-fractile demand, shortage / (shortage + idle), which is the optimal
stock of an unconstrained newsvendor (Ban and Rudin), and scales those stocks
down in proportion when they exceed the fleet.
"""

import numpy as np
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler


QUANTILE_ALPHAS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)


def storm_slices(sizes):
    """Return one slice per storm for rows ordered storm by storm."""
    offsets = np.r_[0, np.cumsum(sizes)]
    return [slice(int(start), int(stop)) for start, stop in zip(offsets[:-1], offsets[1:])]


def fleet_budgets(forecast_crews, sizes, fraction):
    """Each storm's fleet: a fraction of its summed decision-time demand forecast."""
    if fraction < 0:
        raise ValueError("The fleet fraction must be nonnegative")
    return np.array([fraction * float(np.sum(forecast_crews[rows])) for rows in storm_slices(sizes)])


def proportional_dispatch(weights, sizes, budgets):
    """Split each storm's whole fleet in proportion to nonnegative weights, equally when all are zero."""
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite and nonnegative")
    allocation = np.zeros(len(weights))
    for rows, budget in zip(storm_slices(sizes), budgets, strict=True):
        share = weights[rows]
        total = share.sum()
        allocation[rows] = budget * (share / total if total > 0 else np.full(len(share), 1 / len(share)))
    return allocation


def capped_dispatch(demand, sizes, budgets):
    """Stock each county's point demand, scaling a storm's stocks down in proportion to fit its fleet."""
    demand = np.maximum(np.asarray(demand, dtype=float), 0)
    allocation = demand.copy()
    for rows, budget in zip(storm_slices(sizes), budgets, strict=True):
        total = demand[rows].sum()
        if total > budget:
            allocation[rows] = demand[rows] * (budget / total)
    return allocation


def practitioner_dispatch(customers, overlap_34kt, sizes, budgets):
    """Split each fleet in proportion to customers served times the forecast 34-knot overlap share."""
    return proportional_dispatch(np.asarray(customers, dtype=float) * np.asarray(overlap_34kt, dtype=float),
                                 sizes, budgets)


def pinball_loss(actual, predicted, quantile, weights):
    """Weighted pinball loss at ``quantile``."""
    residual = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return float(np.asarray(weights) @ np.maximum(quantile * residual, (quantile - 1) * residual))


def quantile_fraction_forecast(fit_x, fit_fraction, fit_weights, query_x, quantile, alpha):
    """Linear quantile regression of the fraction out on standardized features, clipped to [0, 1]."""
    scaler = StandardScaler().fit(fit_x)
    model = QuantileRegressor(quantile=quantile, alpha=alpha, solver="highs")
    model.fit(scaler.transform(fit_x), fit_fraction, sample_weight=fit_weights)
    return np.clip(model.predict(scaler.transform(query_x)), 0, 1)


def select_quantile_alpha(fit_x, fit_fraction, fit_weights, validation, quantile, alphas=QUANTILE_ALPHAS):
    """Choose the L1 penalty by storm-balanced validation pinball loss in customers out.

    ``validation`` is (features, excess customers out, customers served, storm weights).
    Ties go to the larger penalty.
    """
    val_x, val_out, val_customers, val_weights = validation
    scores = [
        (pinball_loss(val_out, quantile_fraction_forecast(fit_x, fit_fraction, fit_weights, val_x, quantile, alpha)
                      * val_customers, quantile, val_weights), -alpha, alpha)
        for alpha in alphas
    ]
    return min(scores)[2]
