"""Evaluation of the controlled GA-vs-QD comparison: plausibility, yNN, k-matched
selection, and coverage on grids that NO method searched with. Kept apart from
metrics.py so the original metrics stay untouched.

Plausibility (plan 5.5), measured on the VALID counterfactuals only:
  implausibility  Guidotti distance to the closest training point of the desired
                  class (Guidotti, 2024), the same unit as proximity
  lof             LocalOutlierFactor score (~1 inlier, > 1 outlier) w.r.t. the
                  training points of the desired class; lof_outlier_frac = share
                  flagged as outliers
  ynn             CARLA's yNN: share of the k nearest training points (all classes)
                  that the MODEL predicts as the desired class
The reference set is the TRUE favorable class of the training split, subsampled
to ``max_ref`` rows with a fixed seed. Nothing here spends the query budget.
"""
from __future__ import annotations

import numpy as np

from .metrics import guidotti_distance
from .schema import DatasetSpec


def guidotti_to_set(x_cf: np.ndarray, R: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    """Vectorized guidotti_distance(x_cf, r) for every row r of R."""
    nom = np.array([f.is_nominal for f in spec.features])
    mads = np.array([f.mad or 1.0 for f in spec.features])
    out = np.sum(np.abs(R[:, ~nom] - x_cf[~nom]) / mads[~nom], axis=1)
    out += np.sum(R[:, nom] != x_cf[nom], axis=1)
    return out / spec.d


class Plausibility:
    def __init__(self, X_train, y_train, model, spec: DatasetSpec, desired: int, k_ynn: int = 5,
                 lof_neighbors: int = 20, max_ref: int = 5000, seed: int = 0):
        from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

        from .methods._utils import scaled_onehot
        self.spec, self.desired = spec, int(desired)
        self._space = lambda A: scaled_onehot(A, spec)
        X_train = np.asarray(X_train, dtype=float)
        ref = X_train[np.asarray(y_train) == desired]
        if len(ref) > max_ref:
            rng = np.random.default_rng(seed)
            ref = ref[np.sort(rng.choice(len(ref), max_ref, replace=False))]
        self.ref = ref
        self.lof = LocalOutlierFactor(n_neighbors=min(lof_neighbors, len(ref) - 1),
                                      novelty=True).fit(self._space(ref))
        self.nn = NearestNeighbors(n_neighbors=min(k_ynn, len(X_train))).fit(self._space(X_train))
        self.pred_train = model.predict_uncounted(X_train)

    def per_cf(self, V: np.ndarray) -> dict:
        V = np.atleast_2d(np.asarray(V, dtype=float))
        Z = self._space(V)
        imp = np.array([guidotti_to_set(c, self.ref, self.spec).min() for c in V])
        lof = -self.lof.score_samples(Z)
        outlier = self.lof.predict(Z) == -1
        idx = self.nn.kneighbors(Z, return_distance=False)
        ynn = (self.pred_train[idx] == self.desired).mean(axis=1)
        return dict(implausibility=imp, lof=lof, lof_outlier=outlier, ynn=ynn)

    def summary(self, V: np.ndarray) -> dict:
        if len(V) == 0:
            return dict(implausibility_mean=np.nan, lof_mean=np.nan, lof_outlier_frac=np.nan,
                        ynn_mean=np.nan)
        p = self.per_cf(V)
        return dict(implausibility_mean=float(p["implausibility"].mean()), lof_mean=float(p["lof"].mean()),
                    lof_outlier_frac=float(p["lof_outlier"].mean()), ynn_mean=float(p["ynn"].mean()))


def select_k(V: np.ndarray, x: np.ndarray, spec: DatasetSpec, k: int) -> np.ndarray:
    """The same k-subset rule for every method (RQ1 fairness): start from the
    counterfactual closest to x, then repeatedly add the one farthest (Guidotti
    distance) from those already chosen. Uses no descriptor and no grid."""
    n = len(V)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n <= k:
        return np.arange(n)
    to_x = guidotti_to_set(x, V, spec)
    chosen = [int(np.argmin(to_x))]
    gap = guidotti_to_set(V[chosen[0]], V, spec)
    while len(chosen) < k:
        gap[chosen] = -np.inf
        nxt = int(np.argmax(gap))
        chosen.append(nxt)
        gap = np.minimum(gap, guidotti_to_set(V[nxt], V, spec))
    return np.array(chosen, dtype=int)


def count_diversity(V: np.ndarray, tol: float = 1e-9) -> float:
    """DiCE's count diversity (Mothilal et al., 2020): mean over all pairs of the
    fraction of features whose values differ. Complements the distance-based
    diversity (mean pairwise Guidotti distance), which a few far points can inflate."""
    V = np.atleast_2d(np.asarray(V, dtype=float))
    n = len(V)
    if n < 2:
        return np.nan
    diff = (np.abs(V[:, None, :] - V[None, :, :]) > tol).mean(axis=-1)
    return float(diff[np.triu_indices(n, k=1)].mean())


class AltGrid:
    """A second yardstick that no method searches with (MAP-Elites searches the
    strategy x effort grid of descriptor.py). Cell = (which actionable groups changed,
    direction ignored; number of changed features binned 1, 2, 3, 4+). If a method's
    advantage holds here too, it is not an artifact of sharing the search grid."""

    L0_BINS = 4

    def __init__(self, spec: DatasetSpec):
        self.spec = spec
        self.groups = [g for g in spec.groups
                       if any(spec.features[j].mutable for j in spec.group_indices(g))]

    def cell(self, x: np.ndarray, x_cf: np.ndarray) -> tuple:
        changed = np.abs(x_cf - x) > 1e-9
        groups = tuple(int(changed[self.spec.group_indices(g)].any()) for g in self.groups)
        return groups, int(min(changed.sum(), self.L0_BINS) - 1)

    @property
    def n_cells(self) -> int:
        return (2 ** len(self.groups) - 1) * self.L0_BINS

    def coverage(self, x: np.ndarray, V: np.ndarray) -> float:
        cells = {self.cell(x, c) for c in V}
        cells = {c for c in cells if any(c[0])}       # a change outside every group is not a strategy
        return len(cells) / self.n_cells if self.n_cells else np.nan


def shuffled_descriptors(spec: DatasetSpec, n: int = 5, seed: int = 0, effort_edges=None) -> list:
    """Descriptors whose groups are reassigned at random among the grouped features,
    keeping every group's size. The YAML groups are a subjective choice; coverage
    averaged over these tells whether a result depends on that choice."""
    import copy

    from .descriptor import Descriptor
    grouped = [j for j, f in enumerate(spec.features) if f.group]
    labels = [spec.features[j].group for j in grouped]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = copy.deepcopy(spec)
        for j, g in zip(grouped, rng.permutation(labels)):
            s.features[j].group = str(g)
        out.append(Descriptor(s, effort_edges))
    return out
