"""Minimal MAP-Elites (T8), built on the shared archive and operators.

Our own implementation, with the same variation and evaluation as NS, NSLC and
surprise (methods/_qd.py). Switching the loop to pyribs later is optional:
pyribs would need a custom emitter for mixed-type data with constraints.

With the default parameters the search is identical, draw for draw, to the one
of the versioned full run (tests/test_qd.py checks it against a frozen copy).
"""
from __future__ import annotations

from ..archive import GridArchive
from ..descriptor import Descriptor
from ._qd import QDSearch
from .base import CFResult


class MapElites(QDSearch):
    name = "map_elites"

    def __init__(self, batch_size: int = 50, n_init: int = 200, p_cross: float = 0.3,
                 effort_edges: list[float] | None = None, **variation):
        super().__init__(batch_size=batch_size, n_init=n_init, p_cross=p_cross, **variation)
        self.effort_edges = effort_edges

    def _search(self, x, model, spec, desired, rng) -> CFResult:
        self._start(x, model, spec, desired)
        self._archive = GridArchive(Descriptor(spec, self.effort_edges), x, fitness=self.fitness)
        self._insert(self._initial_batch(rng))
        while True:  # stops when the budget runs out (BudgetExceeded)
            elites = self._archive.elites()
            self._insert(self._random_batch(rng) if len(elites) == 0
                         else self._offspring(elites, rng))

    def _insert(self, batch):
        C, valid = self._evaluate(batch)  # counts queries; may raise BudgetExceeded
        for c in C[valid]:
            self._archive.add(c, found_at=self._model.n_queries)

    def _on_budget_exceeded(self) -> CFResult:
        cells = self._archive.cells.values()
        return CFResult(
            method=self.name,
            cfs=self._archive.elites().reshape(-1, self._spec.d),
            n_queries=0,
            seconds=0.0,
            found_at=[e.found_at for e in cells],
            extra={"archive": self._archive},
        )
