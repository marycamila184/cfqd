"""Machinery shared by the QD methods (MAP-Elites, NS, NSLC, surprise).

Every QD method draws its candidates with the SAME operators, the same initial
population and the same budget accounting, so that the only difference between
them is the selection mechanism (plan, section 5.4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..descriptor import Descriptor
from ..metrics import fitness
from ..model import BudgetExceeded
from ..operators import crossover, mutate, random_neighbor
from .base import CFResult, CounterfactualMethod

MAX_EMPTY_BATCHES = 100  # skip_duplicates: stop once this many batches in a row bring nothing new


class QDSearch(CounterfactualMethod):
    """Variation and evaluation shared by every QD method.

    Variation parameters (the defaults reproduce the versioned full run):
      p_cross        probability of uniform crossover between two parents
      p_mut, sigma   per-feature mutation probability and Gaussian step (x range)
      discrete_step  ordinal +-1 steps and nominal resampling among OTHER categories
      p_revert       probability of reverting one changed feature instead of mutating
      skip_duplicates  never query a row twice (nor x itself): saves budget
    fitness: the shared cfqd.fitness.Fitness (None = the original proximity fitness).
    The last batch is truncated to the remaining budget, so the whole budget is used.
    """

    def __init__(self, batch_size: int = 50, n_init: int = 200, p_cross: float = 0.3,
                 p_mut: float = 0.2, sigma: float = 0.1, discrete_step: bool = False,
                 p_revert: float = 0.0, skip_duplicates: bool = False, fitness=None):
        self.batch_size = batch_size
        self.n_init = n_init
        self.p_cross = p_cross
        self.p_mut = p_mut
        self.sigma = sigma
        self.discrete_step = discrete_step
        self.p_revert = p_revert
        self.skip_duplicates = skip_duplicates
        self.fitness = fitness

    # ------------------------------------------------------------ lifecycle
    def _start(self, x, model, spec, desired):
        self._x, self._model, self._spec, self._desired = x, model, spec, desired
        self._seen = {bytes(np.asarray(x, dtype=float))} if self.skip_duplicates else None
        self._empty_batches = 0

    # ------------------------------------------------------------ candidates
    def _initial_batch(self, rng) -> np.ndarray:
        """Neighbors of the instance with 1 to 3 changes."""
        x, spec = self._x, self._spec
        return np.array([random_neighbor(x, spec, rng, n_changes=rng.integers(1, 4))
                         for _ in range(self.n_init)])

    def _random_batch(self, rng) -> np.ndarray:
        """Nothing valid yet: explore around x with up to d - 1 changes."""
        x, spec = self._x, self._spec
        return np.array([random_neighbor(x, spec, rng, n_changes=rng.integers(1, spec.d))
                         for _ in range(self.batch_size)])

    def _offspring(self, parents: np.ndarray, rng) -> np.ndarray:
        """Uniform parent choice, crossover with probability p_cross, then mutation."""
        x, spec = self._x, self._spec
        batch = []
        for _ in range(self.batch_size):
            a = parents[rng.integers(len(parents))]
            if rng.random() < self.p_cross and len(parents) > 1:
                b = parents[rng.integers(len(parents))]
                a = crossover(a, b, x, spec, rng)
            batch.append(mutate(a, x, spec, rng, p_mut=self.p_mut, sigma=self.sigma,
                                discrete_step=self.discrete_step, p_revert=self.p_revert))
        return np.array(batch)

    def _fitness(self, C: np.ndarray) -> np.ndarray:
        if self.fitness is not None:
            return self.fitness(self._x, C)
        return np.array([fitness(self._x, c, self._spec) for c in C])

    # ------------------------------------------------------------ evaluation
    def _evaluate(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Query the model (counted). Return (evaluated rows, valid mask).
        Raises BudgetExceeded once the budget is spent."""
        batch = np.asarray(batch, dtype=float).reshape(-1, self._spec.d)
        if self._seen is not None:
            keep = []
            for i, c in enumerate(batch):
                key = bytes(c)
                if key not in self._seen:
                    self._seen.add(key)
                    keep.append(i)
            batch = batch[keep]
        rem = self._model.remaining
        if rem is not None and len(batch) > rem:
            batch = batch[:rem]
        if len(batch) == 0:
            if rem == 0:
                raise BudgetExceeded(f"query budget of {self._model.budget} exhausted")
            self._empty_batches += 1
            if self._empty_batches >= MAX_EMPTY_BATCHES:
                raise BudgetExceeded("search stalled: no new candidates")
            return batch, np.zeros(0, dtype=bool)
        self._empty_batches = 0
        pred = self._model.predict(batch)
        return batch, pred == self._desired


# ======================================================== population methods
@dataclass
class Pool:
    """Solutions with their behavior, fitness and the query count at which they were found."""
    X: np.ndarray
    B: np.ndarray
    fit: np.ndarray
    found: np.ndarray

    @classmethod
    def empty(cls, d: int, bd: int) -> "Pool":
        return cls(np.empty((0, d)), np.empty((0, bd)), np.empty(0), np.empty(0, dtype=int))

    def __len__(self) -> int:
        return len(self.X)

    def __add__(self, other: "Pool") -> "Pool":
        return Pool(np.vstack([self.X, other.X]), np.vstack([self.B, other.B]),
                    np.concatenate([self.fit, other.fit]), np.concatenate([self.found, other.found]))

    def take(self, idx) -> "Pool":
        idx = np.asarray(idx, dtype=int)
        return Pool(self.X[idx], self.B[idx], self.fit[idx], self.found[idx])


class PopulationQD(QDSearch):
    """(mu + lambda) search in the continuous behavior space (Descriptor.vector).

    Shared by NS, NSLC and surprise; subclasses only define ``_select``.
    Validity is a constraint, as in MAP-Elites: only valid candidates enter the
    population and the archive. Each generation the ``n_add`` most novel valid
    offspring (novelty against population + archive) join the archive. The same
    archive rule is used by every subclass, so they differ only in selection.
    Returned counterfactuals: archive + final population, without duplicates.
    """

    def __init__(self, mu: int = 50, k: int = 15, n_add: int = 1, **variation):
        super().__init__(**variation)
        self.mu = mu
        self.k = k
        self.n_add = n_add

    def _search(self, x, model, spec, desired, rng) -> CFResult:
        self._start(x, model, spec, desired)
        self._desc = Descriptor(spec)
        bd = 2 * self._desc.g + 1
        self._pop = Pool.empty(spec.d, bd)
        self._arch = Pool.empty(spec.d, bd)
        self._reset_history()
        self._step(*self._evaluate(self._initial_batch(rng)), rng)
        while True:
            batch = (self._random_batch(rng) if len(self._pop) == 0
                     else self._offspring(self._pop.X, rng))
            self._step(*self._evaluate(batch), rng)

    def _reset_history(self) -> None:
        """Per-run state of a subclass (surprise keeps centroid history)."""

    def _pool(self, X: np.ndarray) -> Pool:
        x, spec = self._x, self._spec
        B = np.array([self._desc.vector(x, c) for c in X]).reshape(len(X), 2 * self._desc.g + 1)
        fit = self._fitness(X)
        return Pool(X.copy(), B, fit, np.full(len(X), self._model.n_queries, dtype=int))

    def _step(self, C: np.ndarray, valid: np.ndarray, rng) -> None:
        new = self._pool(C[valid])
        Q = self._pop + new
        if len(Q) == 0:
            return
        nov = novelty_scores(Q.B, self._arch.B, self.k)
        if len(new) and self.n_add > 0:
            nov_new = nov[len(self._pop):]
            top = np.argsort(-nov_new, kind="stable")[: self.n_add]
            self._arch = self._arch + new.take(top)
        self._pop = Q.take(self._select(Q, nov, rng))

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        """Indices of the next population (at most mu)."""
        raise NotImplementedError

    def _on_budget_exceeded(self) -> CFResult:
        both = self._arch + self._pop
        _, first = np.unique(both.X, axis=0, return_index=True)
        keep = np.sort(first)
        out = both.take(keep)
        return CFResult(method=self.name, cfs=out.X, n_queries=0, seconds=0.0,
                        found_at=[int(v) for v in out.found],
                        extra={"novelty_archive": self._arch.X, "population": self._pop.X})


# ============================================================ shared helpers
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
