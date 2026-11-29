"""Selection building blocks reused by the QD replacements of DiCE's and MOC's GA.

  novelty_scores   novelty of each behavior w.r.t. the others and an archive (Lehman & Stanley 2011)
  k_nearest        indices of the k nearest behaviors
  pareto_select    NSGA-II survivor selection: whole fronts, the last one by crowding (Deb et al. 2002)
"""
from __future__ import annotations

import numpy as np


def _pairwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0.0))


def novelty_scores(B: np.ndarray, B_arch: np.ndarray, k: int) -> np.ndarray:
    """Mean distance of each row of B to its k nearest neighbours among B and the
    archive, excluding the row itself (Lehman & Stanley, 2011)."""
    R = np.vstack([B, B_arch]) if len(B_arch) else B
    kk = min(k, len(R) - 1)
    if kk <= 0:
        return np.zeros(len(B))
    D = _pairwise(B, R)
    D[np.arange(len(B)), np.arange(len(B))] = np.inf
    return np.sort(D, axis=1)[:, :kk].mean(axis=1)


def k_nearest(B: np.ndarray, R: np.ndarray, k: int, exclude_self: bool = True) -> np.ndarray:
    """Indices into R of the k nearest neighbours of each row of B (rows of B are
    the first len(B) rows of R when exclude_self)."""
    D = _pairwise(B, R)
    if exclude_self:
        D[np.arange(len(B)), np.arange(len(B))] = np.inf
    kk = min(k, len(R) - (1 if exclude_self else 0))
    return np.argsort(D, axis=1, kind="stable")[:, :max(kk, 0)]


def _non_dominated_fronts(F: np.ndarray) -> list[np.ndarray]:
    """Fronts of a maximization problem (Deb et al., 2002), O(n^2 m)."""
    n = len(F)
    ge = (F[:, None, :] >= F[None, :, :]).all(-1)
    gt = (F[:, None, :] > F[None, :, :]).any(-1)
    dom = ge & gt                                   # dom[i, j]: i dominates j
    n_dom = dom.sum(axis=0)                         # how many dominate j
    fronts, current = [], np.flatnonzero(n_dom == 0)
    while len(current):
        fronts.append(current)
        n_dom = n_dom - dom[current].sum(axis=0)
        n_dom[current] = -1
        current = np.flatnonzero(n_dom == 0)
    return fronts


def _crowding(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    cd = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        order = np.argsort(F[:, j], kind="stable")
        span = F[order[-1], j] - F[order[0], j]
        cd[order[0]] = cd[order[-1]] = np.inf
        if span > 0:
            cd[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return cd


def pareto_select(F: np.ndarray, n: int) -> np.ndarray:
    """NSGA-II survivor selection: whole fronts first, the last one by crowding distance."""
    chosen: list[int] = []
    for front in _non_dominated_fronts(F):
        if len(chosen) + len(front) <= n:
            chosen.extend(front.tolist())
        else:
            cd = _crowding(F[front])
            order = np.argsort(-cd, kind="stable")
            chosen.extend(front[order[: n - len(chosen)]].tolist())
        if len(chosen) >= n:
            break
    return np.array(chosen, dtype=int)
