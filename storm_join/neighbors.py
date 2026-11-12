"""Lecture 10 empirical weights from k-nearest neighbors and regression trees."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


@dataclass(frozen=True)
class KNearestWeights:
    """Equal weights on the k nearest training rows in Euclidean distance."""

    train_x: np.ndarray
    k: int

    def weights(self, query_x):
        """Return a query-by-training matrix with ties broken by row order."""
        distances = cdist(query_x, self.train_x, metric="sqeuclidean")
        neighbors = np.argsort(distances, axis=1, kind="stable")[:, : self.k]
        result = np.zeros_like(distances)
        np.put_along_axis(result, neighbors, 1.0 / self.k, axis=1)
        return result


@dataclass(frozen=True)
class LeafWeights:
    """Average of empirical distributions within the query's terminal leaves."""

    estimator: DecisionTreeRegressor | RandomForestRegressor
    train_leaves: np.ndarray

    def weights(self, query_x):
        """Assign each matching original training row equal weight within a tree."""
        query_leaves = self.estimator.apply(query_x).reshape(len(query_x), -1)
        result = np.zeros((len(query_x), len(self.train_leaves)))
        for query_leaf, train_leaf in zip(query_leaves.T, self.train_leaves.T, strict=True):
            same_leaf = query_leaf[:, None] == train_leaf
            result += same_leaf / same_leaf.sum(axis=1, keepdims=True)
        return result / self.train_leaves.shape[1]


NeighborModel = KNearestWeights | LeafWeights


def fit_neighbors(
    model,
    train_x,
    train_y,
    *,
    k=5,
    min_samples_leaf=1,
    max_depth=None,
    max_features=1.0,
    n_estimators=300,
    random_state=0,
) -> NeighborModel:
    """Fit the requested neighbor rule on already-transformed training features.

    Forest trees are fit on bootstrap samples. Every tree's leaf weights are
    then computed using the original training rows once each. In particular,
    the weighted mean from this rule can differ from the estimator's native
    bootstrap-weighted prediction.
    """
    train_x = np.asarray(train_x, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    if train_x.ndim != 2 or not all(train_x.shape) or train_y.shape != (len(train_x),):
        raise ValueError("Expected nonempty training features (n, p) and outcomes (n,)")
    if not np.isfinite(train_x).all() or not np.isfinite(train_y).all():
        raise ValueError("Training features and outcomes must be finite")

    if model == "knn":
        if not isinstance(k, Integral) or not 1 <= k <= len(train_x):
            raise ValueError("k must be an integer from one to the number of training rows")
        return KNearestWeights(train_x.copy(), k)

    options = {
        "min_samples_leaf": min_samples_leaf,
        "max_depth": max_depth,
        "random_state": random_state,
    }
    if model == "tree":
        estimator = DecisionTreeRegressor(**options)
    elif model == "rf":
        estimator = RandomForestRegressor(
            **options,
            bootstrap=True,
            max_features=max_features,
            n_estimators=n_estimators,
        )
    else:
        raise ValueError(f"Unknown neighbor model {model!r}")
    estimator.fit(train_x, train_y)
    return LeafWeights(estimator, estimator.apply(train_x).reshape(len(train_x), -1))
