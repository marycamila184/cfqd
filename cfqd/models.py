"""Training of the three explained models, all with balanced class weights.

| kind  | model                          | role                                   |
|-------|--------------------------------|----------------------------------------|
| lr    | logistic regression, PyTorch   | explained model                        |
| lr_sk | logistic regression, sklearn   | check only: must agree with ``lr``     |
| rf    | random forest, sklearn         | explained model                        |
| nn    | MLP, PyTorch, 2 hidden, ReLU   | explained model                        |
| nn_tuned | MLP, architecture and learning rate chosen on the train set | simulations only |

Every model takes the SAME input as the rest of cfqd (float vector in spec order,
categorical codes 0..k-1) and exposes ``predict_proba``; the encoding (standardization,
one-hot) lives inside the model. ``CountingModel`` wraps any of them.

Files (one folder per seed, because one seed controls the split, the training and
the search)::

    models/<dataset>/seed<k>/logreg_pt.pt  logreg_sk.pkl  trees.pkl  mlp.pt  metrics.json
                             [mlp_tuned.pt  tuning_nn_tuned.json]
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

from .schema import DatasetSpec, FeatureType

REPO = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO / "models"
FILES = {"lr": "logreg_pt.pt", "lr_sk": "logreg_sk.pkl", "rf": "trees.pkl", "nn": "mlp.pt",
         "nn_tuned": "mlp_tuned.pt"}
MODEL_KINDS = ("lr", "rf", "nn")      # the three explained models
# class_weight "balanced" (2026-11-28): without it the GMC models (93% favorable) reached a
# balanced accuracy of only ~0.57 and German Credit RF/NN barely beat the majority class.
# Weights are n / (2 n_c), as in sklearn; accuracy may drop, balanced accuracy rises.
DEFAULTS = {
    "lr": {"C": 1.0, "class_weight": "balanced"},
    "rf": {"n_estimators": 100, "min_samples_leaf": 5, "class_weight": "balanced"},
    "nn": {"hidden": [32, 16], "lr": 1e-3, "batch_size": 256, "max_epochs": 100,
           "patience": 10, "weight_decay": 1e-4, "class_weight": "balanced"},
    # Simulations only (2026-12-02): the 32-16 MLP above does not learn the spirals or the
    # springs (test accuracy ~0.5). Grid search on a stratified 20% holdout of the TRAIN set
    # (the test set is never seen) by balanced accuracy; the SMALLEST network within `tol` of
    # the best wins (smaller gaps are noise on a holdout of a few hundred points), then it is
    # retrained on the whole train set with the same early stopping as `nn`.
    "nn_tuned": {"grid": {"hidden": [[32, 16], [64, 64], [128, 128, 128], [256, 256, 256]],
                          "lr": [1e-3, 3e-3]},
                 "holdout": 0.2, "tol": 0.01, "batch_size": 128, "max_epochs": 600,
                 "patience": 60, "weight_decay": 0.0, "class_weight": "balanced"},
}


def sample_weights(y, class_weight) -> np.ndarray:
    """Per-sample weights: ones, or sklearn's 'balanced' n / (n_classes * n_c)."""
    y = np.asarray(y)
    if class_weight is None:
        return np.ones(len(y))
    if class_weight != "balanced":
        raise ValueError(f"class_weight must be None or 'balanced', not {class_weight!r}")
    classes, counts = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(classes) * n) for c, n in zip(classes, counts)}
    return np.array([w[v] for v in y])

# Published accuracies (Guidotti 2024, 70/30 split): compare as a RANGE, not equality.
GUIDOTTI_ACC = {
    "adult": {"rf": 0.85, "nn": 0.84},
    "german_credit": {"rf": 0.76, "nn": 0.81},
    "heloc": {"rf": 0.68, "nn": 0.67},     # raw FICO file (10,459 rows), not OpenML 45554
    "compas": {"rf": 0.56, "nn": 0.61},
    "compas_guidotti": {"rf": 0.56, "nn": 0.61},
}


# ================================================================ encoding
class Encoder:
    """Standardize numeric/ordinal features, one-hot nominal ones (fitted on train)."""

    def __init__(self, num_idx, nom_idx, nom_sizes, mean, std):
        self.num_idx = list(map(int, num_idx))
        self.nom_idx = list(map(int, nom_idx))
        self.nom_sizes = list(map(int, nom_sizes))
        self.mean = np.asarray(mean, dtype=float)
        self.std = np.asarray(std, dtype=float)

    @classmethod
    def fit(cls, spec: DatasetSpec, X_train: np.ndarray) -> "Encoder":
        num = [j for j, f in enumerate(spec.features) if f.ftype != FeatureType.NOMINAL]
        nom = [j for j, f in enumerate(spec.features) if f.ftype == FeatureType.NOMINAL]
        sizes = [int(spec.features[j].n_categories) for j in nom]
        mean = X_train[:, num].mean(axis=0) if num else np.zeros(0)
        std = X_train[:, num].std(axis=0) if num else np.ones(0)
        std = np.where(std > 0, std, 1.0)
        return cls(num, nom, sizes, mean, std)

    @property
    def dim(self) -> int:
        return len(self.num_idx) + sum(self.nom_sizes)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        parts = [(X[:, self.num_idx] - self.mean) / self.std]
        for j, k in zip(self.nom_idx, self.nom_sizes):
            codes = np.clip(np.rint(X[:, j]).astype(int), 0, k - 1)
            parts.append(np.eye(k)[codes])
        return np.hstack(parts)

    def state(self) -> dict:
        return dict(num_idx=self.num_idx, nom_idx=self.nom_idx, nom_sizes=self.nom_sizes,
                    mean=self.mean.tolist(), std=self.std.tolist())


class EncodedNet(nn.Module):
    """Raw cfqd vector -> encoding -> MLP (hidden=[] gives logistic regression).

    Numeric and ordinal inputs are standardized; nominal inputs go through a one-hot.
    """

    def __init__(self, enc: Encoder, hidden: list[int]):
        super().__init__()
        self.enc_state = enc.state()
        self.hidden = list(hidden)
        self.num_idx = enc.num_idx
        self.nom = list(zip(enc.nom_idx, enc.nom_sizes))
        self.register_buffer("mean", torch.tensor(enc.mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(enc.std, dtype=torch.float32))
        layers, d = [], enc.dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        parts = [(X[:, self.num_idx] - self.mean) / self.std]
        for j, k in self.nom:
            codes = torch.clamp(torch.round(X[:, j]).long(), 0, k - 1)
            parts.append(nn.functional.one_hot(codes, k).to(X.dtype))
        return torch.cat(parts, dim=1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(self.encode(X)).squeeze(-1)  # logit of the favorable class


# ================================================================ wrappers
class TorchModel:
    differentiable = True

    def __init__(self, net: EncodedNet, kind: str):
        self.net = net.eval()
        self.kind = kind

    def proba_torch(self, X: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(self.net(X))
        return torch.stack([1 - p, p], dim=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            Xt = torch.as_tensor(np.atleast_2d(np.asarray(X, dtype=np.float32)))
            return self.proba_torch(Xt).numpy().astype(float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path: Path) -> None:
        torch.save({"kind": self.kind, "enc": self.net.enc_state, "hidden": self.net.hidden,
                    "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "TorchModel":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        e = ck["enc"]
        enc = Encoder(e["num_idx"], e["nom_idx"], e["nom_sizes"], e["mean"], e["std"])
        net = EncodedNet(enc, ck["hidden"])
        net.load_state_dict(ck["state_dict"])
        return cls(net, ck["kind"])


class SklearnModel:
    differentiable = False

    def __init__(self, est, encoder: Encoder | None, kind: str):
        self.est = est
        self.encoder = encoder
        self.kind = kind

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.est.predict_proba(self.encoder.transform(X) if self.encoder else X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "SklearnModel":
        return joblib.load(path)


# ================================================================ training
def train_lr_torch(X, y, enc: Encoder, seed: int, C: float = 1.0, class_weight=None) -> TorchModel:
    """Full-batch L-BFGS on the same objective as sklearn's LogisticRegression(C, class_weight):
    (1/n) sum_i w_i log-loss_i + ||w||^2 / (2 C n), intercept not penalized."""
    torch.manual_seed(seed)
    net = EncodedNet(enc, hidden=[])
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    lin = net.net[0]
    opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=500, tolerance_grad=1e-7,
                            tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")
    bce = nn.BCEWithLogitsLoss(weight=torch.as_tensor(sample_weights(y, class_weight), dtype=torch.float32))
    reg = 1.0 / (2.0 * C * len(y))

    def closure():
        opt.zero_grad()
        loss = bce(net(Xt), yt) + reg * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    net.train()
    for _ in range(5):
        opt.step(closure)
    return TorchModel(net, "lr")


def train_lr_sklearn(X, y, enc: Encoder, seed: int, C: float = 1.0, class_weight=None) -> SklearnModel:
    est = LogisticRegression(C=C, max_iter=5000, random_state=seed,
                             class_weight=class_weight).fit(enc.transform(X), y)
    return SklearnModel(est, enc, "lr_sk")


def train_rf(X, y, seed: int, n_estimators: int = 100, min_samples_leaf: int = 5,
             class_weight=None) -> SklearnModel:
    """Trees take the integer codes directly (no one-hot)."""
    est = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                 class_weight=class_weight, n_jobs=-1, random_state=seed).fit(X, y)
    est.set_params(n_jobs=1)  # methods query small batches: threading overhead dominates
    return SklearnModel(est, None, "rf")


def train_mlp(X, y, enc: Encoder, seed: int, hidden=(32, 16), lr: float = 1e-3,
              batch_size: int = 256, max_epochs: int = 100, patience: int = 10,
              weight_decay: float = 1e-4, class_weight=None) -> TorchModel:
    """Adam + early stopping on a 10% stratified validation split of the TRAIN set."""
    torch.manual_seed(seed)
    tr, va = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=seed)
    Xtr = torch.as_tensor(X[tr], dtype=torch.float32)
    ytr = torch.as_tensor(y[tr], dtype=torch.float32)
    Xva = torch.as_tensor(X[va], dtype=torch.float32)
    yva = torch.as_tensor(y[va], dtype=torch.float32)
    sw = torch.as_tensor(sample_weights(y, class_weight), dtype=torch.float32)
    wtr, wva = sw[tr], sw[va]
    net = EncodedNet(enc, hidden=list(hidden))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    def bce(logits, target, w):
        return nn.functional.binary_cross_entropy_with_logits(logits, target, weight=w)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        perm = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            bce(net(Xtr[b]), ytr[b], wtr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(bce(net(Xva), yva, wva))
        if v < best - 1e-5:
            best, wait = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    return TorchModel(net, "nn")


def balanced_accuracy(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    return float(0.5 * (np.mean(p[y == 1] == 1) + np.mean(p[y == 0] == 0)))


def train_mlp_tuned(X, y, enc: Encoder, seed: int, grid: dict, holdout: float = 0.2,
                    tol: float = 0.01, **fixed) -> TorchModel:
    """``nn_tuned``: see DEFAULTS. The record of every trial is in ``model.tuning``."""
    fit, val = train_test_split(np.arange(len(y)), test_size=holdout, stratify=y, random_state=seed)
    trials = []
    for hidden in grid["hidden"]:
        for lr in grid["lr"]:
            m = train_mlp(X[fit], y[fit], enc, seed, hidden=hidden, lr=lr, **fixed)
            sizes = [enc.dim] + list(hidden) + [1]
            trials.append(dict(hidden=list(hidden), lr=lr,
                               n_params=int(sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))),
                               val_balanced_acc=balanced_accuracy(y[val], m.predict(X[val]))))
    top = max(t["val_balanced_acc"] for t in trials)
    best = min((t for t in trials if t["val_balanced_acc"] >= top - tol),
               key=lambda t: (t["n_params"], -t["val_balanced_acc"]))
    model = train_mlp(X, y, enc, seed, hidden=best["hidden"], lr=best["lr"], **fixed)
    model.kind = "nn_tuned"
    model.tuning = dict(chosen=dict(hidden=best["hidden"], lr=best["lr"], **fixed),
                        holdout=holdout, tol=tol, best_val_balanced_acc=top, trials=trials)
    return model


def _write_json(path: Path, obj) -> None:
    """Atomic: concurrent readers never see a half-written file."""
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ============================================================== train/load
def model_dir(dataset: str, seed: int) -> Path:
    return MODELS_DIR / dataset / f"seed{seed}"


def _train(kind: str, ds, params: dict):
    X, y = ds.X_train, ds.y_train
    p = {**DEFAULTS.get(kind.replace("_sk", ""), {}), **(params or {})}
    if kind == "rf":
        return train_rf(X, y, ds.seed, **p)
    enc = Encoder.fit(ds.spec, X)
    if kind == "lr":
        return train_lr_torch(X, y, enc, ds.seed, **p)
    if kind == "lr_sk":
        return train_lr_sklearn(X, y, enc, ds.seed, **p)
    if kind == "nn":
        return train_mlp(X, y, enc, ds.seed, **p)
    if kind == "nn_tuned":
        return train_mlp_tuned(X, y, enc, ds.seed, **p)
    raise ValueError(f"unknown model kind {kind!r}")


def load_model(dataset: str, seed: int, kind: str):
    path = model_dir(dataset, seed) / FILES[kind]
    return TorchModel.load(path) if path.suffix == ".pt" else SklearnModel.load(path)


def training_params(kind: str, params: dict | None) -> dict:
    return {**DEFAULTS.get(kind.replace("_sk", ""), {}), **(params or {})}


def data_fingerprint(ds) -> str:
    """Short hash of the training data, so a rebuilt dataset invalidates its models."""
    import hashlib
    h = hashlib.sha256(np.ascontiguousarray(ds.X_train, dtype=float).tobytes())
    h.update(np.ascontiguousarray(ds.y_train, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def get_model(ds, kind: str, params: dict | None = None, force: bool = False):
    """Load the model of (dataset, seed, kind), training and saving it if missing.
    A cached model trained with OTHER parameters (e.g. before class weighting) or on
    other data (e.g. new preprocessing) is retrained: params.json stores both."""
    path = model_dir(ds.name, ds.seed) / FILES[kind]
    ppath = model_dir(ds.name, ds.seed) / "params.json"
    want = {"params": json.loads(json.dumps(training_params(kind, params))),
            "data": data_fingerprint(ds)}
    stored = json.loads(ppath.read_text(encoding="utf-8")) if ppath.exists() else {}
    if path.exists() and not force and stored.get(kind) == want:
        return load_model(ds.name, ds.seed, kind)
    model = _train(kind, ds, params or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    if getattr(model, "tuning", None) is not None:
        _write_json(model_dir(ds.name, ds.seed) / f"tuning_{kind}.json", model.tuning)
    stored = json.loads(ppath.read_text(encoding="utf-8")) if ppath.exists() else {}
    stored[kind] = want
    _write_json(ppath, stored)
    _write_metrics(ds, kind, model)
    return model


def evaluate(model, ds) -> dict:
    p_tr = model.predict(ds.X_train)
    p_te = model.predict(ds.X_test)
    yte = ds.y_test
    tpr = float(np.mean(p_te[yte == 1] == 1))
    tnr = float(np.mean(p_te[yte == 0] == 0))
    return dict(acc_train=float(np.mean(p_tr == ds.y_train)), acc_test=float(np.mean(p_te == yte)),
                balanced_acc_test=(tpr + tnr) / 2, majority_baseline=float(max(yte.mean(), 1 - yte.mean())),
                unfavorable_rate_test=float(np.mean(p_te == 0)))


def _write_metrics(ds, kind: str, model) -> None:
    path = model_dir(ds.name, ds.seed) / "metrics.json"
    m = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    m[kind] = evaluate(model, ds)
    _write_json(path, m)


def train_all(ds, kinds=("lr", "lr_sk", "rf", "nn"), params: dict | None = None,
              force: bool = False) -> dict:
    params = params or {}
    return {k: get_model(ds, k, params.get(k), force=force) for k in kinds}
