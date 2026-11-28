"""Genetic algorithm: the controlled baseline for "swap the GA for QD".

Elitist (mu + lambda) GA built on the SAME pipeline as the QD methods
(methods/_qd.py): same initial population, operators, fitness 1 / (1 + Guidotti
distance), validity-as-constraint and budget accounting. The only difference is
selection: the mu fittest survive. No archive: like a classical GA it returns
its final population.

So ``ga`` vs ``map_elites`` / ``ns`` / ``nslc`` / ``surprise`` isolates the effect
of replacing GA selection by QD selection, which the comparison with DiCE (a GA
with a different objective, operators and initialization) cannot do.
"""
from __future__ import annotations

import numpy as np

from ._qd import Pool, PopulationQD


class GeneticSearch(PopulationQD):
    name = "ga"

    def __init__(self, **kw):
        kw.setdefault("n_add", 0)          # a GA keeps no archive
        super().__init__(**kw)

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        return np.argsort(-Q.fit, kind="stable")[: self.mu]


def shared_fitness(B: np.ndarray, fit: np.ndarray, sigma: float, alpha: float = 1.0) -> np.ndarray:
    """Fitness sharing (Goldberg & Richardson, 1987): f_i / sum_j sh(d_ij), with
    sh(d) = 1 - (d / sigma)^alpha for d < sigma, else 0 (sh(0) = 1, so the niche
    count is at least 1 and an isolated individual keeps its fitness)."""
    D = np.sqrt(((B[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    sh = np.where(D < sigma, 1.0 - (D / sigma) ** alpha, 0.0)
    return fit / sh.sum(axis=1)


class GeneticSharing(PopulationQD):
    """GA with niching: the plain GA, but selection ranks by SHARED fitness, so a
    crowded region of the behavior space (Descriptor.vector, the space NS uses)
    is penalized. The diversity-aware GA that a QD method must beat; ``sigma`` is
    the niche radius in that space."""
    name = "ga_sharing"

    def __init__(self, sigma: float = 0.2, **kw):
        kw.setdefault("n_add", 0)
        super().__init__(**kw)
        self.sigma = sigma

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        return np.argsort(-shared_fitness(Q.B, Q.fit, self.sigma), kind="stable")[: self.mu]
