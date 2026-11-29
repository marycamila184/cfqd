"""Metrics (plan 5.5), computed in a single place for every method.

Starting point for T12. Formulas follow Guidotti (2024) and CARLA.
To do: plausibility (nearest neighbor, LOF) and yNN; add a test for each metric.
"""
from __future__ import annotations

import numpy as np

from .schema import Constraint, DatasetSpec


def guidotti_distance(x: np.ndarray, x_cf: np.ndarray, spec: DatasetSpec) -> float:
    """Guidotti (2024) distance: (1/d) * [sum of |change| / MAD over numeric AND ordinal
    features + number of differing nominal features]. Ordinals count levels (moving 3
    levels costs 3 times moving 1), assuming equally spaced levels; before 2026-11-28
    they counted as a 0/1 mismatch, like nominals."""
    nom = np.array([f.is_nominal for f in spec.features])
    mads = np.array([f.mad or 1.0 for f in spec.features])
    d_num = float(np.sum(np.abs(x[~nom] - x_cf[~nom]) / mads[~nom]))
    d_nom = float(np.sum(x[nom] != x_cf[nom]))
    return (d_num + d_nom) / spec.d


def l0(x: np.ndarray, x_cf: np.ndarray) -> int:
    return int(np.sum(np.abs(x - x_cf) > 1e-9))


def validity(model, cfs: np.ndarray, desired: int) -> float:
    if len(cfs) == 0:
        return 0.0
    return float(np.mean(model.predict_uncounted(cfs) == desired))


def redundancy(model, x: np.ndarray, x_cf: np.ndarray, desired: int) -> int:
    """CARLA: how many changed features can be reverted without losing the desired class."""
    count = 0
    for j in np.flatnonzero(np.abs(x - x_cf) > 1e-9):
        y = x_cf.copy()
        y[j] = x[j]
        if model.predict_uncounted(y)[0] == desired:
            count += 1
    return count


def constraint_violations(x: np.ndarray, x_cf: np.ndarray, spec: DatasetSpec) -> int:
    v = 0
    for j, f in enumerate(spec.features):
        if f.sentinel is not None and (x[j] == f.sentinel) != (x_cf[j] == f.sentinel):
            v += 1  # left "does not apply", or moved into it
        elif f.constraint.frozen and abs(x_cf[j] - x[j]) > 1e-9:
            v += 1
        elif f.constraint == Constraint.INCREASE_ONLY and x_cf[j] < x[j] - 1e-9:
            v += 1
    return v


def mean_pairwise_distance(cfs: np.ndarray, spec: DatasetSpec) -> float:
    """Mean Guidotti distance over all pairs; one vectorized row at a time (O(k) memory),
    since a returned set can hold thousands of counterfactuals."""
    C = np.asarray(cfs, dtype=float)
    k = len(C)
    if k < 2:
        return 0.0
    nom = np.array([f.is_nominal for f in spec.features])
    w = 1.0 / np.array([f.mad or 1.0 for f in spec.features])[~nom]
    num, cat = C[:, ~nom] * w, C[:, nom]
    total = 0.0
    for i in range(k - 1):
        total += np.abs(num[i + 1:] - num[i]).sum() + (cat[i + 1:] != cat[i]).sum()
    return float(total / spec.d / (k * (k - 1) / 2))


def fitness(x: np.ndarray, x_cf: np.ndarray, spec: DatasetSpec) -> float:
    """Elite quality: validity is a constraint (only valid CFs enter the archive);
    among valid ones, closer is better. Bounded in (0, 1].
    OPEN DECISION (plan 5.3): include plausibility?"""
    return 1.0 / (1.0 + guidotti_distance(x, x_cf, spec))
