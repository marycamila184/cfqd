"""MOC on the shared pipeline (``moc_shared``): the multi-objective GA for counterfactuals.

MOC (Dandl et al., 2020) runs NSGA-II on four objectives: prediction distance,
distance to x (Gower), number of changed features and distance to the nearest
observed data point. ``moc_shared`` keeps MOC's SELECTION (NSGA-II ranking and
crowding) and its objectives, and takes everything else from the shared pipeline
(methods/_qd.py) like every other method here: initial population, operators,
budget, and validity as a CONSTRAINT. With validity as a constraint the prediction
objective is 0 for every member, so three objectives remain, all minimized:

  o_dist   Guidotti distance to x (the distance used everywhere in this benchmark)
  o_l0     number of changed features
  o_plaus  Guidotti distance to the nearest training point (MOC's o4 with k = 1)

Deviations from the original, on purpose: shared operators and initialization (not
MOC's ICE-based initialization and mixed-integer operators), Guidotti instead of
Gower distance, crowding in objective space only. The answer is MOC's: the first
Pareto front of the final population.
"""
from __future__ import annotations

import numpy as np

from ..evaluation import guidotti_to_set
from ._qd import Pool, PopulationQD, _non_dominated_fronts, pareto_select
from .base import CFResult


class MocShared(PopulationQD):
    name = "moc_shared"

    def __init__(self, X_train: np.ndarray, max_ref: int = 5000, **kw):
        kw.setdefault("n_add", 0)
        super().__init__(**kw)
        X_train = np.asarray(X_train, dtype=float)
        if len(X_train) > max_ref:   # fixed subsample: the reference set must not depend on the search seed
            idx = np.random.default_rng(0).choice(len(X_train), max_ref, replace=False)
            X_train = X_train[np.sort(idx)]
        self.ref = X_train

    def objectives(self, X: np.ndarray) -> np.ndarray:
        """(n, 3) objectives to MINIMIZE: distance to x, changed features, distance to data."""
        x, spec = self._x, self._spec
        X = np.atleast_2d(X)
        dist = guidotti_to_set(x, X, spec) if len(X) else np.zeros(0)
        l0 = (np.abs(X - x) > 1e-9).sum(axis=1).astype(float)
        plaus = np.array([guidotti_to_set(c, self.ref, spec).min() for c in X])
        return np.column_stack([dist, l0, plaus]).reshape(len(X), 3)

    def _select(self, Q: Pool, nov: np.ndarray, rng) -> np.ndarray:
        return pareto_select(-self.objectives(Q.X), self.mu)

    def _on_budget_exceeded(self) -> CFResult:
        pop = self._pop
        if len(pop) == 0:
            return CFResult(self.name, np.empty((0, self._spec.d)), 0, 0.0)
        front = _non_dominated_fronts(-self.objectives(pop.X))[0]
        out = pop.take(np.sort(front))
        _, first = np.unique(out.X, axis=0, return_index=True)
        out = out.take(np.sort(first))
        return CFResult(self.name, out.X, 0, 0.0, found_at=[int(v) for v in out.found],
                        extra={"population": pop.X})
