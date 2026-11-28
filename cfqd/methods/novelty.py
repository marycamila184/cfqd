"""Novelty Search and NSLC (T10).

NS (Lehman & Stanley, 2011): the population is selected only by novelty, the
mean distance to the k nearest neighbours in behavior space (population +
archive). Quality is ignored, except that validity is a constraint.

NSLC, novelty search with local competition (Lehman & Stanley, 2011b): two
objectives, novelty and the local competition score (how many of the k nearest
neighbours in behavior space have LOWER fitness), combined by NSGA-II
non-dominated sorting.

Neither method sees the strategy x effort grid: they work on the continuous
behavior of Descriptor.vector. The grid is used only to evaluate them.
"""
from __future__ import annotations

import numpy as np

from ._qd import PopulationQD, Pool, k_nearest, pareto_select


class NoveltySearch(PopulationQD):
    name = "ns"

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        return np.argsort(-nov, kind="stable")[: self.mu]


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


class NSLC(PopulationQD):
    name = "nslc"

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        lc = local_competition(Q.B, Q.fit, self._arch.B, self._arch.fit, self.k)
        return pareto_select(np.column_stack([nov, lc]), self.mu)
