"""Helpers shared outside the search (plausibility uses the scaled space)."""
from __future__ import annotations

import numpy as np

from ..schema import DatasetSpec, FeatureType


def minmax(spec: DatasetSpec):
    low = np.array([f.low for f in spec.features], dtype=float)
    span = np.array([(f.high - f.low) or 1.0 for f in spec.features], dtype=float)
    return low, span


def nominal_mask(spec: DatasetSpec) -> np.ndarray:
    return np.array([f.ftype == FeatureType.NOMINAL for f in spec.features])


def scaled_onehot(X: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """CARLA-style space for neighbour searches: min-max numeric/ordinal, one-hot nominal."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    low, span = minmax(spec)
    nom = nominal_mask(spec)
    parts = [(X[:, ~nom] - low[~nom]) / span[~nom]]
    for j in np.flatnonzero(nom):
        k = int(spec.features[j].n_categories)
        parts.append(np.eye(k)[np.clip(np.rint(X[:, j]).astype(int), 0, k - 1)])
    return np.hstack(parts)
