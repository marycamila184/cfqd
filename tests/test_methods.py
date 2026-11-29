"""Explained models (T5) on small synthetic data, and the batch redundancy metric."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, CountingModel, DatasetSpec, Feature, FeatureType
from cfqd import models as M
from cfqd.experiment import redundancy_batch
from cfqd.methods import RandomSearch
from cfqd.metrics import redundancy


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    n = 1500
    X = np.column_stack([
        rng.normal(50, 15, n),        # income   numeric free
        rng.normal(20, 10, n),        # debt     numeric free
        rng.integers(0, 5, n),        # education ordinal increase-only
        rng.integers(0, 4, n),        # housing  nominal free
        rng.integers(18, 70, n),      # age      immutable
        rng.integers(0, 3, n),        # delinq   ordinal irreversible
    ]).astype(float)
    y = ((X[:, 0] - X[:, 1] + 5 * X[:, 2] - 8 * X[:, 5] + rng.normal(0, 8, n)) > 35).astype(int)
    spec = DatasetSpec(name="syn", target="y", groups=["income", "debt", "education"], features=[
        Feature("income", FeatureType.NUMERIC, Constraint.FREE, "income"),
        Feature("debt", FeatureType.NUMERIC, Constraint.FREE, "debt"),
        Feature("education", FeatureType.ORDINAL, Constraint.INCREASE_ONLY, "education"),
        Feature("housing", FeatureType.NOMINAL, Constraint.FREE, "income"),
        Feature("age", FeatureType.NUMERIC, Constraint.IMMUTABLE),
        Feature("delinq", FeatureType.ORDINAL, Constraint.IRREVERSIBLE),
    ]).fit_ranges(X)
    enc = M.Encoder.fit(spec, X)
    lr = M.train_lr_torch(X, y, enc, seed=0)
    rf = M.train_rf(X, y, seed=0, n_estimators=30)
    x = X[np.flatnonzero(lr.predict(X) == 0)[0]]
    return X, y, spec, enc, lr, rf, x


def test_torch_and_sklearn_lr_agree(setup):
    X, y, spec, enc, lr, rf, x = setup
    sk = M.train_lr_sklearn(X, y, enc, seed=0)
    assert abs(np.mean(lr.predict(X) == y) - np.mean(sk.predict(X) == y)) < 0.01


def test_models_share_predict_proba(setup):
    X, y, spec, enc, lr, rf, x = setup
    for m in (lr, rf):
        p = m.predict_proba(X[:5])
        assert p.shape == (5, 2) and np.allclose(p.sum(axis=1), 1)


def test_torch_model_roundtrip(setup, tmp_path):
    X, y, spec, enc, lr, rf, x = setup
    lr.save(tmp_path / "m.pt")
    assert np.allclose(M.TorchModel.load(tmp_path / "m.pt").predict_proba(X[:20]), lr.predict_proba(X[:20]))


def test_redundancy_batch_matches_reference(setup):
    X, y, spec, enc, lr, rf, x = setup
    cm = CountingModel(lr)
    res = RandomSearch().explain(x, cm, spec, desired=1, budget=500, seed=0)
    assert len(res.cfs) > 0
    ref = [redundancy(cm, x, c, 1) for c in res.cfs]
    assert list(redundancy_batch(cm, x, res.cfs, 1)) == ref
