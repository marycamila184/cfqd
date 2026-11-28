"""The fitness every method shares (the controlled comparison changes only selection).

  proximity  1 / (1 + d(x, c))                 the original; d = Guidotti distance
  plausible  1 / (1 + d(x, c) + d_nn(c))       d_nn = Guidotti distance from c to the
                                               closest training point of the desired class

Why "plausible": the effort axis of the grid IS d(x, c), so with proximity alone the
fitness only says "a bit closer" inside a cell. Adding d_nn makes quality measure
something the descriptor does not: whether the counterfactual looks like real data
(MOC's plausibility objective, Dandl et al. 2020, folded into one score).
"""
from __future__ import annotations

import numpy as np

from .schema import DatasetSpec


def guidotti_space(X: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """Embedding where L1 distance equals metrics.guidotti_distance: numeric and ordinal
    features divided by MAD * d; nominal ones one-hot divided by 2d (a mismatch costs 1/d)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    d = spec.d
    parts = []
    for j, f in enumerate(spec.features):
        if f.is_nominal:
            k = int(f.n_categories)
            parts.append(np.eye(k)[np.clip(np.rint(X[:, j]).astype(int), 0, k - 1)] / (2 * d))
        else:
            parts.append((X[:, j] / ((f.mad or 1.0) * d))[:, None])
    return np.hstack(parts)


class Fitness:
    KINDS = ("proximity", "plausible")

    def __init__(self, spec: DatasetSpec, kind: str = "proximity", X_ref: np.ndarray | None = None,
                 max_ref: int = 5000):
        if kind not in self.KINDS:
            raise ValueError(f"fitness must be one of {self.KINDS}, not {kind!r}")
        self.spec, self.kind = spec, kind
        self._nn = None
        if kind == "plausible":
            if X_ref is None or len(X_ref) == 0:
                raise ValueError("the plausible fitness needs reference data (X_ref)")
            from sklearn.neighbors import NearestNeighbors
            X_ref = np.asarray(X_ref, dtype=float)
            if len(X_ref) > max_ref:   # fixed subsample: must not depend on the search seed
                X_ref = X_ref[np.sort(np.random.default_rng(0).choice(len(X_ref), max_ref, replace=False))]
            self._nn = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(guidotti_space(X_ref, spec))

    def __call__(self, x: np.ndarray, C: np.ndarray) -> np.ndarray:
        C = np.atleast_2d(np.asarray(C, dtype=float))
        if len(C) == 0:
            return np.zeros(0)
        Zc = guidotti_space(C, self.spec)
        d = np.abs(Zc - guidotti_space(x, self.spec)).sum(axis=1)
        if self._nn is not None:
            d = d + self._nn.kneighbors(Zc, return_distance=True)[0][:, 0]
        return 1.0 / (1.0 + d)
