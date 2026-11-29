import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import BudgetExceeded, Constraint, CountingModel, DatasetSpec, Descriptor, Feature, FeatureType
from cfqd.metrics import constraint_violations, guidotti_distance
from cfqd.operators import random_neighbor


@pytest.fixture
def spec():
    X = np.array([[0, 0, 0, 20], [10, 4, 3, 60]], dtype=float)
    return DatasetSpec(
        name="t", target="y", groups=["a", "b"],
        features=[
            Feature("num", FeatureType.NUMERIC, Constraint.FREE, "a"),
            Feature("ord", FeatureType.ORDINAL, Constraint.INCREASE_ONLY, "b"),
            Feature("nom", FeatureType.NOMINAL, Constraint.FREE, "a"),
            Feature("age", FeatureType.NUMERIC, Constraint.IMMUTABLE),
        ],
    ).fit_ranges(X)


def test_random_neighbors_respect_constraints(spec):
    rng = np.random.default_rng(0)
    x = np.array([5.0, 2.0, 1.0, 30.0])
    for _ in range(500):
        y = random_neighbor(x, spec, rng, n_changes=3, sigma=1.0)
        assert y[3] == x[3]                      # immutable
        assert y[1] >= x[1]                      # increase only
        assert constraint_violations(x, y, spec) == 0
        assert 0 <= y[0] <= 10 and y[2] in (0, 1, 2, 3)


def test_feasible_cells(spec):
    d = Descriptor(spec, effort_edges=[0.5])
    # group a: no change/up/down (3); group b: increase only (2) -> 3*2 - 1 = 5
    assert len(d.feasible_strategies()) == 5
    assert d.n_feasible_cells == 5 * 2
    assert d.n_total_cells == 8 * 2


def test_distance_to_itself_is_zero(spec):
    x = np.array([5.0, 2.0, 1.0, 30.0])
    assert guidotti_distance(x, x, spec) == 0.0


def test_budget():
    class Dummy:
        def predict_proba(self, X):
            return np.tile([0.5, 0.5], (len(X), 1))
    m = CountingModel(Dummy(), budget=10)
    m.predict(np.zeros((8, 2)))
    with pytest.raises(BudgetExceeded):
        m.predict(np.zeros((3, 2)))
    assert m.n_queries == 8


def test_ordinal_distance_counts_levels_like_a_numeric(spec):
    """Ordinals cost |levels changed| / MAD (as numerics), not a 0/1 mismatch:
    moving 3 levels costs 3 times moving 1. Nominals stay 0/1."""
    x = np.array([5.0, 0.0, 1.0, 30.0])
    one, three = x.copy(), x.copy()
    one[1], three[1] = 1.0, 3.0
    mad = spec.features[1].mad
    assert guidotti_distance(x, one, spec) == pytest.approx(1 / mad / spec.d)
    assert guidotti_distance(x, three, spec) == pytest.approx(3 * guidotti_distance(x, one, spec))
    nom_a, nom_b = x.copy(), x.copy()
    nom_a[2], nom_b[2] = 2.0, 3.0
    assert guidotti_distance(x, nom_a, spec) == guidotti_distance(x, nom_b, spec) == pytest.approx(1 / spec.d)


def test_all_distance_implementations_agree_on_ordinals(spec):
    from cfqd.evaluation import guidotti_to_set
    x = np.array([5.0, 0.0, 1.0, 30.0])
    R = np.array([[5.0, 3.0, 1.0, 30.0], [7.0, 1.0, 2.0, 30.0], [0.0, 4.0, 0.0, 20.0]])
    want = [guidotti_distance(x, r, spec) for r in R]
    assert np.allclose(guidotti_to_set(x, R, spec), want)


def test_mean_pairwise_distance_is_the_mean_over_pairs_and_fast(spec):
    """The whole returned set can hold thousands of counterfactuals (random search keeps
    every valid one): the mean over pairs must be vectorized, and equal to its definition."""
    import time
    from cfqd.metrics import mean_pairwise_distance
    rng = np.random.default_rng(0)
    C = np.column_stack([rng.uniform(0, 10, 40), rng.integers(0, 5, 40), rng.integers(0, 4, 40),
                         rng.uniform(20, 60, 40)])
    ref = np.mean([guidotti_distance(C[i], C[j], spec) for i in range(40) for j in range(i + 1, 40)])
    assert mean_pairwise_distance(C, spec) == pytest.approx(ref)
    big = np.repeat(C, 50, axis=0)                     # 2,000 rows
    t = time.perf_counter()
    mean_pairwise_distance(big, spec)
    assert time.perf_counter() - t < 5.0
