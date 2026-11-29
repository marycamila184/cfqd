"""Constraint-aware candidates for random search (DiCE has its own operators).

random_neighbor perturbs a few mutable features of x; repair projects any candidate back onto
the constraints (immutable, increase-only, ranges, sentinels, integer-valued features).
"""
from __future__ import annotations

import numpy as np

from .schema import Constraint, DatasetSpec


def repair(x_new: np.ndarray, x_orig: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """Project x_new onto the feasible set relative to the original instance."""
    x = spec.clip(x_new.copy())  # clip() also pulls a sentinel back into the valid range
    for j, f in enumerate(spec.features):
        if f.constraint.frozen or (f.sentinel is not None and x_orig[j] == f.sentinel):
            x[j] = x_orig[j]
        elif f.constraint == Constraint.INCREASE_ONLY and x[j] < x_orig[j]:
            x[j] = x_orig[j]
    return x


def random_neighbor(x_orig, spec, rng, n_changes: int = 2, sigma: float = 0.3):
    """Perturb n_changes mutable features of x (Gaussian with sigma x range for numeric and
    ordinal, uniform category for nominal), then repair."""
    y = x_orig.copy()
    mutable = np.flatnonzero(spec.mutable_mask)
    for j in rng.choice(mutable, size=min(n_changes, len(mutable)), replace=False):
        f = spec.features[j]
        if f.ftype.value == "nominal":
            y[j] = rng.integers(f.n_categories)
        else:
            y[j] = y[j] + rng.normal(0.0, sigma * (f.high - f.low or 1.0))
    return repair(y, x_orig, spec)
