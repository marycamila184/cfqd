"""Explained models: class weighting and the parameter-aware model cache."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, DatasetSpec, Feature, FeatureType
from cfqd import models as M


@pytest.fixture(scope="module")
def imbalanced():
    """~7% unfavorable, as in GMC: unweighted models hardly ever predict the minority."""
    rng = np.random.default_rng(0)
    n = 3000
    X = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 1, n), rng.integers(0, 3, n)]).astype(float)
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 1.2, n) > -2.0).astype(int)
    spec = DatasetSpec(name="imb", target="y", groups=["a"], features=[
        Feature("a", FeatureType.NUMERIC, Constraint.FREE, "a"),
        Feature("b", FeatureType.NUMERIC, Constraint.FREE, "a"),
        Feature("c", FeatureType.NOMINAL, Constraint.FREE, "a"),
    ]).fit_ranges(X)
    return X, y, spec, M.Encoder.fit(spec, X)


def balanced_acc(y, p):
    return (np.mean(p[y == 1] == 1) + np.mean(p[y == 0] == 0)) / 2


@pytest.mark.parametrize("train", [
    lambda X, y, enc, cw: M.train_lr_torch(X, y, enc, seed=0, class_weight=cw),
    lambda X, y, enc, cw: M.train_lr_sklearn(X, y, enc, seed=0, class_weight=cw),
    lambda X, y, enc, cw: M.train_rf(X, y, seed=0, n_estimators=50, class_weight=cw),
    lambda X, y, enc, cw: M.train_mlp(X, y, enc, seed=0, max_epochs=30, class_weight=cw),
])
def test_balanced_weights_raise_balanced_accuracy(imbalanced, train):
    X, y, spec, enc = imbalanced
    plain = train(X, y, enc, None)
    weighted = train(X, y, enc, "balanced")
    assert balanced_acc(y, weighted.predict(X)) > balanced_acc(y, plain.predict(X)) + 0.05


def test_torch_and_sklearn_lr_agree_with_balanced_weights(imbalanced):
    X, y, spec, enc = imbalanced
    a = M.train_lr_torch(X, y, enc, seed=0, class_weight="balanced").predict(X)
    b = M.train_lr_sklearn(X, y, enc, seed=0, class_weight="balanced").predict(X)
    assert np.mean(a == b) > 0.99


def test_defaults_use_balanced_weights():
    for kind in ("lr", "rf", "nn"):
        assert M.DEFAULTS[kind]["class_weight"] == "balanced"


def test_cached_model_is_retrained_when_its_parameters_change(imbalanced, tmp_path, monkeypatch):
    X, y, spec, enc = imbalanced
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path)

    class DS:
        name, seed = "imb", 0
        X_train = X_test = X
        y_train = y_test = y
    DS.spec = spec
    a = M.get_model(DS, "lr", {"class_weight": None})
    same = M.get_model(DS, "lr", {"class_weight": None})
    assert np.array_equal(a.predict(X), same.predict(X))
    b = M.get_model(DS, "lr", {"class_weight": "balanced"})   # must NOT load the cached unweighted one
    assert balanced_acc(y, b.predict(X)) > balanced_acc(y, a.predict(X)) + 0.05


def test_cached_model_is_retrained_when_its_training_data_change(imbalanced, tmp_path, monkeypatch):
    """Same parameters, different data (e.g. a dataset rebuilt with new preprocessing):
    the cached model must not be reused."""
    X, y, spec, enc = imbalanced
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path)

    def make_ds(Xd, yd):
        class DS:
            name, seed = "imb", 0
            X_train = X_test = Xd
            y_train = y_test = yd
        DS.spec = spec
        return DS
    a = M.get_model(make_ds(X, y), "lr", {"class_weight": None})
    flipped = 1 - y                                   # same features, opposite labels
    b = M.get_model(make_ds(X, flipped), "lr", {"class_weight": None})
    assert np.mean(b.predict(X) == a.predict(X)) < 0.5
