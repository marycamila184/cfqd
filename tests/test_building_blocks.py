"""Building blocks of the QD variants: the continuous behavior vector (novelty search) and the
selection helpers (novelty, Pareto ranking)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, DatasetSpec, Descriptor, Feature, FeatureType
from cfqd import models as M
from cfqd.methods.selection import novelty_scores, pareto_select
from cfqd.metrics import guidotti_distance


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
