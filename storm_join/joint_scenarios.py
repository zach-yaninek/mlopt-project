"""Storm-wide joint demand scenarios from whole historical storms.

Each fitting storm supplies one scenario for the query roster. A query county
takes the fraction out of its nearest county in that storm, measured in the
neighbor models' features standardized on the fitting rows, times its own
customers served. Every county in a scenario therefore comes from the same
historical storm, so the dependence between counties is the dependence history
produced rather than an assumption. Storms whose matched counties are nearer on
average get more probability: a Gaussian kernel in the mean matched distance,
with a bandwidth that is a multiple of the median distance. Without a bandwidth
every kept storm gets equal probability. Keeping many storms with graded
weights gives tail measures such as CVaR enough resolution to tell levels
apart.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from .allocation_backtest import CUSTOMERS_PER_CREW


@dataclass(frozen=True)
class JointScenarios:
    """Joint demand scenarios in crews for one query roster."""

    demand: np.ndarray
    probabilities: np.ndarray
    storm_ids: tuple
    matched: np.ndarray
    distance: np.ndarray

    def marginals(self):
        """Yield each county's demand support and probabilities for the expected-loss solver."""
        for column in self.demand.T:
            support, inverse = np.unique(column, return_inverse=True)
            yield support, np.bincount(inverse, weights=self.probabilities, minlength=len(support))

    def quantile(self, level):
        """Each county's lower ``level`` quantile of demand under the scenario probabilities."""
        order = np.argsort(self.demand, axis=0, kind="stable")
        cumulative = np.cumsum(self.probabilities[order], axis=0)
        position = np.argmax(cumulative >= level - 1e-12, axis=0)
        return np.take_along_axis(self.demand, order, axis=0)[position, np.arange(self.demand.shape[1])]

    def mean(self):
        """Each county's expected demand."""
        return self.probabilities @ self.demand

    def effective_scenarios(self):
        """The reciprocal of the summed squared probabilities."""
        return float(1 / np.sum(self.probabilities ** 2))


def storm_scenarios(fit_storms, fit_x, fit_fraction, query_x, query_customers, storms=None,
                    customers_per_crew=CUSTOMERS_PER_CREW, bandwidth=None):
    """Return joint scenarios for one query roster from whole fitting storms.

    ``fit_storms`` names each fitting row's storm, ``fit_x`` and ``query_x``
    hold the neighbor models' features (in the rolling evaluation, the forecast
    design's neighbor columns), and ``fit_fraction`` holds fractions of customers
    out. ``storms`` keeps the storms with the smallest mean matched distance;
    None keeps every storm. ``bandwidth`` weights the kept storms by
    exp(-(d / (bandwidth * median d))**2 / 2) for mean matched distance d;
    None weights them equally. Ties in distance go to the earlier storm ID,
    and ties in a county's nearest neighbor go to the earlier fitting row.
    """
    fit_storms = np.asarray(fit_storms)
    fit_x, query_x = np.asarray(fit_x, dtype=float), np.asarray(query_x, dtype=float)
    fit_fraction = np.asarray(fit_fraction, dtype=float)
    query_customers = np.asarray(query_customers, dtype=float)
    if len(fit_storms) != len(fit_x) or len(fit_fraction) != len(fit_x) or len(query_customers) != len(query_x):
        raise ValueError("Fitting and query arrays must align")
    if not len(fit_x) or not len(query_x):
        raise ValueError("Joint scenarios need fitting rows and a query roster")
    if storms is not None and storms < 1:
        raise ValueError("Keep at least one storm")
    if bandwidth is not None and not bandwidth > 0:
        raise ValueError("The bandwidth must be positive")
    scaler = StandardScaler().fit(fit_x)
    fit_z, query_z = scaler.transform(fit_x), scaler.transform(query_x)
    candidates = []
    for storm in sorted(set(fit_storms.tolist())):
        rows = np.flatnonzero(fit_storms == storm)
        distance = np.linalg.norm(query_z[:, None, :] - fit_z[rows][None, :, :], axis=2)
        nearest = np.argmin(distance, axis=1)
        mean_distance = float(distance[np.arange(len(query_z)), nearest].mean())
        candidates.append((mean_distance, storm, rows[nearest]))
    candidates.sort(key=lambda candidate: (candidate[0], candidate[1]))
    kept = candidates if storms is None else candidates[:storms]
    matched = np.array([rows for _, _, rows in kept])
    distance = np.array([distance for distance, _, _ in kept])
    if bandwidth is None:
        weights = np.ones(len(kept))
    else:
        scale = bandwidth * max(float(np.median(distance)), 1e-12)
        weights = np.exp(-0.5 * ((distance - distance.min()) / scale) ** 2)
    return JointScenarios(
        demand=fit_fraction[matched] * query_customers[None, :] / customers_per_crew,
        probabilities=weights / weights.sum(),
        storm_ids=tuple(storm for _, storm, _ in kept),
        matched=matched,
        distance=distance,
    )
