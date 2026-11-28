"""Surprise search and novelty-surprise search (T10).

Surprise search (Gravina, Liapis & Yannakakis, 2016): reward deviation from the
behavior the search EXPECTS. Each generation the population's behaviors are
clustered (k-means, seeded with the previous centroids so clusters keep their
identity); the next centroids are predicted by linear extrapolation from the last
two generations, c_pred = c[t-1] + (c[t-1] - c[t-2]). The surprise of a
candidate is its mean distance to the ``n_nearest`` predicted centroids.

Novelty-surprise search (Gravina et al., 2018): score = lam * novelty +
(1 - lam) * surprise, both min-max normalized within the generation.
lam = 0 is pure surprise; lam = 0.5 is the usual novelty-surprise setting.
Until two generations of history exist, the score falls back to novelty.
"""
from __future__ import annotations

import numpy as np

from ._qd import PopulationQD, Pool, _pairwise, kmeans


def predict_centroids(prev1: np.ndarray | None, prev2: np.ndarray | None) -> np.ndarray | None:
    """Linear extrapolation of the centroids of the last two generations."""
    if prev1 is None or prev2 is None or prev1.shape != prev2.shape:
        return None
    return prev1 + (prev1 - prev2)


def _minmax(v: np.ndarray) -> np.ndarray:
    span = v.max() - v.min() if len(v) else 0.0
    return (v - v.min()) / span if span > 0 else np.zeros_like(v)


class SurpriseSearch(PopulationQD):
    name = "surprise"

    def __init__(self, lam: float = 0.0, n_clusters: int = 10, n_nearest: int = 1, **kw):
        super().__init__(**kw)
        self.lam = lam
        self.n_clusters = n_clusters
        self.n_nearest = n_nearest

    def _reset_history(self) -> None:
        self._c1 = self._c2 = None   # centroids at t-1 and t-2

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        pred = predict_centroids(self._c1, self._c2)
        if pred is None:
            score = nov
        else:
            D = np.sort(_pairwise(Q.B, pred), axis=1)[:, : self.n_nearest]
            sur = D.mean(axis=1)
            score = self.lam * _minmax(nov) + (1 - self.lam) * _minmax(sur)
        sel = np.argsort(-score, kind="stable")[: self.mu]
        c = kmeans(Q.B[sel], self.n_clusters, rng, init=self._c1)
        self._c2, self._c1 = self._c1, c
        return sel
