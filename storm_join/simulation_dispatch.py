"""A vectorized drop-in for allocation_backtest.expected_loss_dispatch, used only inside simulation workers.

It builds the same segments as the original: for each county, sorted support points d_j with the cumulative mass
before them; a segment of length d_j - max(0, d_{j-1}) and slope round(-shortage + (shortage + idle) * mass_before_j,
12) wherever the point rises above the last one and the slope is negative. Equal slopes share the remaining fleet in
proportion to their lengths. The simulation's runtime patches substitute it for the original inside each worker
(storm_join/simulation_plan.md, "Policies that run unchanged"); no existing module changes behavior.
"""

import numpy as np


def fast_expected_loss_dispatch(distributions, budget=25, shortage=4, idle=1):
    """The exact separable expected-loss plan for ``distributions`` (pairs of support points and masses)."""
    slopes, counties, lengths = [], [], []
    distributions = list(distributions)
    for county, (demand, probability) in enumerate(distributions):
        demand = np.asarray(demand, dtype=float)
        probability = np.asarray(probability, dtype=float)
        order = np.argsort(demand, kind="stable")
        demand, probability = demand[order], probability[order]
        probability = probability / probability.sum()
        before = np.concatenate([[0.0], np.cumsum(probability)[:-1]])
        start = np.maximum(np.concatenate([[0.0], np.maximum.accumulate(demand)[:-1]]), 0.0)
        rises = demand > start
        slope = np.round(-shortage + (shortage + idle) * before[rises], 12)
        keep = slope < 0
        slopes.append(slope[keep])
        lengths.append((demand - start)[rises][keep])
        counties.append(np.full(int(keep.sum()), county))
    allocation = np.zeros(len(distributions))
    if not slopes:
        return allocation
    slope, county, length = np.concatenate(slopes), np.concatenate(counties), np.concatenate(lengths)
    if not len(slope):
        return allocation
    order = np.argsort(slope, kind="stable")
    slope, county, length = slope[order], county[order], length[order]
    boundaries = np.flatnonzero(np.diff(slope) != 0) + 1
    starts, stops = np.concatenate([[0], boundaries]), np.concatenate([boundaries, [len(slope)]])
    remaining = float(budget)
    for first, last in zip(starts, stops):
        if remaining <= 0:
            break
        total = float(length[first:last].sum())
        share = min(1.0, remaining / total)
        np.add.at(allocation, county[first:last], share * length[first:last])
        remaining -= share * total
    return allocation
