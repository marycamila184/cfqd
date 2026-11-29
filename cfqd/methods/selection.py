"""Selection building blocks reused by the QD replacements of DiCE's and MOC's GA.

  novelty_scores   novelty of each behavior w.r.t. the others and an archive (Lehman & Stanley 2011)
  k_nearest        indices of the k nearest behaviors
  pareto_select    NSGA-II survivor selection: whole fronts, the last one by crowding (Deb et al. 2002)
  local_competition  NSLC's second objective (Lehman & Stanley 2011b)
  kmeans, predict_centroids  surprise search's expected behavior (Gravina et al. 2016)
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


def local_competition(B: np.ndarray, fit: np.ndarray, B_arch: np.ndarray, fit_arch: np.ndarray,
                      k: int) -> np.ndarray:
    """For each row of B: how many of its k nearest neighbours (in B and the archive,
    excluding itself) have lower fitness."""
    R = np.vstack([B, B_arch]) if len(B_arch) else B
    fR = np.concatenate([fit, fit_arch]) if len(B_arch) else fit
    nn = k_nearest(B, R, k)
    if nn.shape[1] == 0:
        return np.zeros(len(B))
    return (fR[nn] < fit[:, None]).sum(axis=1).astype(float)


def kmeans(B: np.ndarray, k: int, rng, init: np.ndarray | None = None, n_iter: int = 20) -> np.ndarray:
    """Small deterministic Lloyd's k-means (k-means++ seeding from rng, or from ``init``)."""
    k = min(k, len(B))
    if init is not None and len(init) == k:
        C = init.astype(float).copy()
    else:
        C = [B[rng.integers(len(B))]]
        for _ in range(1, k):
            d2 = (_pairwise(B, np.array(C)) ** 2).min(axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(B), 1 / len(B))
            C.append(B[rng.choice(len(B), p=p)])
        C = np.array(C, dtype=float)
    for _ in range(n_iter):
        lab = _pairwise(B, C).argmin(axis=1)
        newC = np.array([B[lab == c].mean(axis=0) if (lab == c).any() else C[c] for c in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C


def predict_centroids(prev1: np.ndarray | None, prev2: np.ndarray | None) -> np.ndarray | None:
    """Linear extrapolation of the centroids of the last two generations."""
    if prev1 is None or prev2 is None or prev1.shape != prev2.shape:
        return None
    return prev1 + (prev1 - prev2)


def minmax_scale(v: np.ndarray) -> np.ndarray:
    span = v.max() - v.min() if len(v) else 0.0
    return (v - v.min()) / span if span > 0 else np.zeros_like(v)
