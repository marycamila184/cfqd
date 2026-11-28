"""The shared fitness: proximity only (the original) or proximity + plausibility."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, CountingModel, DatasetSpec, Feature, FeatureType
from cfqd import models as M
from cfqd.fitness import Fitness, guidotti_space
from cfqd.methods import GeneticSearch, MapElites
from cfqd.metrics import fitness as proximity_fitness
from cfqd.metrics import guidotti_distance


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    n = 1200
    X = np.column_stack([
        rng.normal(50, 15, n),
        rng.normal(20, 10, n),
        rng.integers(0, 5, n),
        rng.integers(0, 4, n),
        rng.integers(18, 70, n),
    ]).astype(float)
    y = ((X[:, 0] - X[:, 1] + 5 * X[:, 2] + rng.normal(0, 8, n)) > 45).astype(int)
    spec = DatasetSpec(name="syn", target="y", groups=["income", "debt", "education"], features=[
        Feature("income", FeatureType.NUMERIC, Constraint.FREE, "income"),
        Feature("debt", FeatureType.NUMERIC, Constraint.FREE, "debt"),
        Feature("education", FeatureType.ORDINAL, Constraint.INCREASE_ONLY, "education"),
        Feature("housing", FeatureType.NOMINAL, Constraint.FREE, "income"),
        Feature("age", FeatureType.NUMERIC, Constraint.IMMUTABLE),
    ]).fit_ranges(X)
    enc = M.Encoder.fit(spec, X)
    lr = M.train_lr_torch(X, y, enc, seed=0)
    x = X[np.flatnonzero(lr.predict(X) == 0)[0]]
    return X, y, spec, lr, x


def test_l1_in_guidotti_space_is_the_guidotti_distance(setup):
    X, y, spec, lr, x = setup
    Z = guidotti_space(X[:30], spec)
    for i in range(10):
        for j in range(10, 20):
            assert np.abs(Z[i] - Z[j]).sum() == pytest.approx(guidotti_distance(X[i], X[j], spec))


def test_proximity_kind_is_the_original_fitness(setup):
    X, y, spec, lr, x = setup
    f = Fitness(spec, kind="proximity")
    C = X[:20]
    assert np.allclose(f(x, C), [proximity_fitness(x, c, spec) for c in C])


def test_plausible_kind_prefers_a_real_point_at_the_same_distance(setup):
    """Two candidates equally far from x: the one ON a training point of the desired
    class is more plausible, so it must have the higher fitness."""
    X, y, spec, lr, x = setup
    f = Fitness(spec, kind="plausible", X_ref=X[y == 1])
    real = X[np.flatnonzero(y == 1)[0]]
    d = guidotti_distance(x, real, spec)
    # an artificial point at the same distance from x, but off the data
    fake = x.copy()
    fake[0] = x[0] + np.sign(real[0] - x[0] or 1) * d * spec.d * spec.features[0].mad
    assert guidotti_distance(x, fake, spec) == pytest.approx(d)
    fr, ff = f(x, np.array([real, fake]))
    assert fr == pytest.approx(1 / (1 + d)) and ff < fr


def test_plausible_fitness_is_bounded_and_vectorized(setup):
    X, y, spec, lr, x = setup
    f = Fitness(spec, kind="plausible", X_ref=X[y == 1])
    v = f(x, X[:50])
    assert v.shape == (50,) and ((v > 0) & (v <= 1)).all()


def test_unknown_kind_raises(setup):
    X, y, spec, lr, x = setup
    with pytest.raises(ValueError):
        Fitness(spec, kind="nope")
    with pytest.raises(ValueError):
        Fitness(spec, kind="plausible")          # needs the reference data


@pytest.mark.parametrize("make", [lambda f: MapElites(fitness=f), lambda f: GeneticSearch(fitness=f)])
def test_methods_use_the_fitness_they_are_given(setup, make):
    X, y, spec, lr, x = setup
    f = Fitness(spec, kind="plausible", X_ref=X[y == 1])
    m = make(f)
    m.explain(x, CountingModel(lr), spec, desired=1, budget=1000, seed=0)
    if isinstance(m, MapElites):
        stored = np.array([e.fitness for e in m._archive.cells.values()])
        elites = m._archive.elites()
    else:
        stored, elites = m._pop.fit, m._pop.X
    assert np.allclose(stored, f(x, elites))
