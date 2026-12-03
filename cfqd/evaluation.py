"""Evaluation shared by every method: plausibility, yNN, the three rules that pick the same
k counterfactuals from every method (select_k, select_nearest, select_lowest by DiceLoss),
DiCE's count diversity and reshuffled descriptors.

Plausibility, measured on the VALID counterfactuals only:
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


def select_nearest(V: np.ndarray, x: np.ndarray, spec: DatasetSpec, k: int) -> np.ndarray:
    """Rule B: the k counterfactuals closest to x (Guidotti distance)."""
    if len(V) == 0:
        return np.zeros(0, dtype=int)
    return np.argsort(guidotti_to_set(x, V, spec), kind="stable")[:k]


def select_lowest(loss: np.ndarray, k: int) -> np.ndarray:
    """Rule C: the k counterfactuals of lowest DiCE loss (DiCE's own criterion)."""
    return np.argsort(np.asarray(loss), kind="stable")[:k]


class DiceLoss:
    """DiCE's loss (dice-ml 0.12, genetic, defaults) for VALID counterfactuals, computed without
    dice-ml so that rule C applies to every method: 0.2 proximity + 0.2 sparsity (the hinge
    y-loss is 0 for a valid counterfactual).

      proximity  sum_j w_j |c_j - x_j| / sum_j w_j over numeric features, values min-max scaled
                 on the training data, w_j = round(1 / MAD_j, 2) (MAD <= 0 -> 1), as dice-ml's
                 "inverse_mad" weights
      sparsity   share of all features that changed
    tests/test_dice.py checks both parts against dice-ml's own functions.
    """

    def __init__(self, X_train: np.ndarray, spec: DatasetSpec, proximity_weight: float = 0.2,
                 sparsity_weight: float = 0.2):
        X = np.asarray(X_train, dtype=float)
        self.spec = spec
        self.num = np.array([not f.is_categorical for f in spec.features])
        Xn = X[:, self.num]
        self.lo, hi = Xn.min(axis=0), Xn.max(axis=0)
        self.span = np.where(hi > self.lo, hi - self.lo, np.inf)      # constant feature -> 0
        mad = np.median(np.abs(Xn - np.median(Xn, axis=0)), axis=0)
        mad = np.where(mad <= 0, 1.0, mad)
        self.w = np.round(1.0 / mad, 2)
        self.pw, self.sw = proximity_weight, sparsity_weight

    def proximity(self, x: np.ndarray, C: np.ndarray) -> np.ndarray:
        C = np.atleast_2d(np.asarray(C, dtype=float))
        diff = np.abs(C[:, self.num] - x[self.num]) / self.span
        tot = self.w.sum()
        return (diff * self.w).sum(axis=1) / tot if tot > 0 else np.zeros(len(C))

    def sparsity(self, x: np.ndarray, C: np.ndarray) -> np.ndarray:
        C = np.atleast_2d(np.asarray(C, dtype=float))
        return np.count_nonzero(C - x, axis=1) / self.spec.d

    def __call__(self, x: np.ndarray, C: np.ndarray) -> np.ndarray:
        if len(np.atleast_2d(C)) == 0 or np.size(C) == 0:
            return np.zeros(0)
        return self.pw * self.proximity(x, C) + self.sw * self.sparsity(x, C)


def revert_unneeded(model, x: np.ndarray, C: np.ndarray, desired: int, spec: DatasetSpec,
                    tol: float = 1e-9) -> np.ndarray:
    """Post-hoc cleanup of valid counterfactuals: undo every change that is not needed.

    For each counterfactual, the changed features are tried in decreasing order of their cost
    (|change| / MAD; 1 for a nominal feature) and set back to x whenever the model still gives
    the desired class; passes repeat until none can go back, so the result has CARLA redundancy 0
    and keeps only changes it needs, each at its value. Reverting moves toward x, so no
    actionability constraint can break. Broader than dice-ml's post-hoc sparsity, which moves only
    small changes of continuous features. Uses uncounted predictions: it runs after the search.

    ``x`` is one instance (d,) or one per counterfactual (n, d). All counterfactuals advance in
    lockstep, one model call per step for all of them (a single-row call of a random forest costs
    as much as thousands of rows); each still follows its own sequence, as if cleaned alone."""
    out = np.array(C, dtype=float, copy=True)
    n = len(out)
    if n == 0:
        return out
    X0 = np.broadcast_to(np.asarray(x, dtype=float), out.shape)
    nom = np.array([f.is_nominal for f in spec.features])
    mads = np.array([f.mad or 1.0 for f in spec.features])
    todo = np.ones(n, bool)                       # rows that start another pass
    while todo.any():
        rows = np.flatnonzero(todo)
        orders = []
        for i in rows:                            # each pass: changed features, costliest first
            changed = np.flatnonzero(np.abs(out[i] - X0[i]) > tol)
            cost = np.where(nom[changed], 1.0, np.abs(out[i, changed] - X0[i, changed]) / mads[changed])
            orders.append(changed[np.argsort(-cost, kind="stable")])
        step, reverted = 0, np.zeros(n, bool)
        while True:
            live = [(i, o[step]) for i, o in zip(rows, orders) if step < len(o)]
            if not live:
                break
            idx = np.array([i for i, _ in live])
            feat = np.array([j for _, j in live])
            Y = out[idx].copy()
            Y[np.arange(len(idx)), feat] = X0[idx, feat]
            ok = model.predict_uncounted(Y) == desired
            out[idx[ok]] = Y[ok]
            reverted[idx[ok]] = True
            step += 1
        todo = reverted
    return out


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
