"""Random search: the sanity baseline with no selection at all.

For the whole budget it draws neighbors of x with 1 to 3 changes (operators.random_neighbor,
which respects the constraints) and returns every valid one; evaluation then takes the same
k-subset as for every other method. If it matched the QD variants on diversity, their
selection would be adding nothing.
"""
from __future__ import annotations

import numpy as np

from ..model import BudgetExceeded
from ..operators import random_neighbor
from .base import CFResult, CounterfactualMethod

MAX_EMPTY_BATCHES = 100  # stop once this many batches in a row bring nothing new


class RandomSearch(CounterfactualMethod):
    name = "random"

    def __init__(self, batch_size: int = 50, max_changes: int = 3):
        self.batch_size = batch_size
        self.max_changes = max_changes

    def _search(self, x, model, spec, desired, rng) -> CFResult:
        self._model, self._d = model, spec.d
        self._found: dict[bytes, tuple[np.ndarray, int]] = {}
        seen, empty = {bytes(np.asarray(x, dtype=float))}, 0
        while True:  # stops when the budget runs out (BudgetExceeded)
            batch = []
            for _ in range(self.batch_size):
                c = random_neighbor(x, spec, rng, n_changes=rng.integers(1, self.max_changes + 1))
                key = bytes(np.asarray(c, dtype=float))
                if key not in seen:                       # never query a row twice
                    seen.add(key)
                    batch.append(c)
            rem = model.remaining
            batch = np.asarray(batch, dtype=float).reshape(-1, spec.d)[: rem if rem is not None else None]
            if len(batch) == 0:
                empty += 1
                if rem == 0 or empty >= MAX_EMPTY_BATCHES:
                    raise BudgetExceeded("budget exhausted or no new candidates")
                continue
            empty = 0
            valid = model.predict(batch) == desired
            for c in batch[valid]:
                self._found[bytes(c)] = (c, model.n_queries)

    def _on_budget_exceeded(self) -> CFResult:
        rows = list(self._found.values())               # insertion order = discovery order
        return CFResult(method=self.name, cfs=np.array([c for c, _ in rows]).reshape(-1, self._d),
                        n_queries=0, seconds=0.0, found_at=[q for _, q in rows])
