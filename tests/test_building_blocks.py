"""Building blocks kept for the QD replacements: constraint-aware operators, the
continuous behavior vector (novelty search) and the selection helpers."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, DatasetSpec, Descriptor, Feature, FeatureType
from cfqd import models as M
from cfqd.methods.selection import novelty_scores, pareto_select
from cfqd.metrics import guidotti_distance
from cfqd.operators import mutate


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    n = 1200
    X = np.column_stack([
        rng.normal(50, 15, n),        # income    numeric free
        rng.normal(20, 10, n),        # debt      numeric free
        rng.integers(0, 5, n),        # education ordinal increase-only
        rng.integers(0, 4, n),        # housing   nominal free
        rng.integers(18, 70, n),      # age       immutable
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
    return X, spec, lr, x


# ---------------------------------------------------------------- operators
def test_discrete_step_moves_ordinals_by_one_and_always_changes_nominals(setup):
    X, spec, lr, x = setup
    rng = np.random.default_rng(1)
    x0 = x.copy()
    x0[2] = 2.0                                   # education away from both bounds
    for _ in range(300):
        y = mutate(x0, x0, spec, rng, p_mut=1.0, discrete_step=True)
        assert y[2] in (2.0, 3.0)                 # +1, or -1 repaired back (increase-only)
        assert y[3] != x0[3]                      # a selected nominal never keeps its category
    steps = [mutate(x0, x0, spec, rng, p_mut=1.0, discrete_step=True)[2] for _ in range(300)]
    assert 3.0 in steps


def test_revert_undoes_exactly_one_change(setup):
    X, spec, lr, x = setup
    rng = np.random.default_rng(2)
    parent = x.copy()
    parent[[0, 1, 3]] = [x[0] + 5, x[1] - 3, (x[3] + 1) % 4]
    for _ in range(50):
        child = mutate(parent, x, spec, rng, p_revert=1.0)
        changed_parent = set(np.flatnonzero(parent != x))
        changed_child = set(np.flatnonzero(child != x))
        assert changed_child < changed_parent and len(changed_child) == 2
        for j in changed_child:
            assert child[j] == parent[j]


def test_revert_on_the_original_instance_still_mutates(setup):
    X, spec, lr, x = setup
    rng = np.random.default_rng(3)
    for _ in range(50):
        assert (mutate(x, x, spec, rng, p_mut=1.0, p_revert=1.0) != x).any()


# ----------------------------------------------------------------- descriptor
def test_continuous_behavior_vector(setup):
    X, spec, lr, x = setup
    desc = Descriptor(spec)
    assert np.allclose(desc.vector(x, x), 0.0)
    assert desc.vector(x, x).shape == (2 * desc.g + 1,)
    up = x.copy()
    up[0] += 10                                   # income group goes up
    v = desc.vector(x, up)
    assert v[0] > 0 and v[desc.g] == 0.5          # net change > 0; 1 of the 2 income features changed
    nominal_only = x.copy()
    nominal_only[3] = (x[3] + 1) % 4
    assert desc.vector(x, nominal_only)[desc.g] == 0.5   # a nominal change is visible to novelty
    assert v[-1] == pytest.approx(np.tanh(guidotti_distance(x, up, spec)))
    far = x.copy()
    far[0], far[1] = spec.features[0].high, spec.features[1].low
    assert desc.vector(x, far)[-1] <= 1.0          # bounded: novelty cannot grow by going ever farther


# ------------------------------------------------------------ shared helpers
def test_novelty_scores_rank_isolated_points_first():
    B = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0]])
    nov = novelty_scores(B, np.empty((0, 2)), k=2)
    assert nov.argmax() == 3
    # the archive counts as a neighbour: a point next to an archive member is less novel
    nov2 = novelty_scores(B, np.array([[5.0, 5.1]]), k=2)
    assert nov2[3] < nov[3]


def test_novelty_scores_ignore_the_point_itself():
    B = np.array([[0.0], [1.0]])
    assert np.allclose(novelty_scores(B, np.empty((0, 1)), k=5), [1.0, 1.0])


def test_pareto_select_keeps_the_front_first():
    F = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 0.0], [0.0, 3.0], [0.5, 0.5]])
    sel = pareto_select(F, 3)
    assert set(sel) == {1, 2, 3}                 # the non-dominated front (maximization)
    assert len(pareto_select(F, 4)) == 4 and 4 not in pareto_select(F, 4)
