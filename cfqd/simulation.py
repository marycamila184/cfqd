"""Simulations with a KNOWN answer: routes to flip the decision, and a bimodal landscape.

Synthetic data with K routes: route k is a group of features whose (signed)
mean must exceed a threshold t_k. Route 0 is NEAR the typical instance
(t_0 = near_distance); the others are FAR (t_k = far_distance). Because the
routes are known by construction, we can measure how many of them each method
finds: route recall = distinct routes found / routes that exist.

Hypothesis to test: classical methods get stuck on the near route; QD finds all.

Guard against "data designed to favor our hypothesis" (Mary's concern):
- the generator and its parameters live in configs/simulation.yaml with a
  ``frozen_on`` date, and their hash is written to the data manifest and to
  every run manifest; they must be fixed BEFORE running any method
- ``descriptor: shuffled`` assigns the features to the descriptor groups at
  random, so the strategy grid is NOT aligned with the routes (robustness check)
- report the cases where QD does not find every route

Label rule (on the TRUE generative function, not the model)::

    margin_k(x) = sign_k * mean(x[route_k]) - t_k
    y = 1  iff  max_k (margin_k(x) + eps_k) > 0,   eps_k ~ N(0, label_noise)

Sampling: a base cloud x ~ N(0, I) (mostly unfavorable) plus, for each route,
a cloud shifted along that route across its boundary, so that every model
can learn every route.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULTS = dict(seed=20261120, n_samples=6000, n_routes=4, features_per_route=2, n_noise=2,
                n_immutable=1, near_distance=1.0, far_distance=3.0, label_noise=0.1,
                base_fraction=0.6, directions="up", descriptor="aligned")


def params_hash(params: dict) -> str:
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]


def _layout(p: dict):
    K, m = p["n_routes"], p["features_per_route"]
    names, routes = [], []
    for k in range(K):
        routes.append(list(range(len(names), len(names) + m)))
        names += [f"r{k}_f{i}" for i in range(m)]
    noise = [f"noise_{i}" for i in range(p["n_noise"])]
    immut = [f"immutable_{i}" for i in range(p["n_immutable"])]
    signs = [1 if (p["directions"] == "up" or k % 2 == 0) else -1 for k in range(K)]
    thresholds = [p["near_distance"]] + [p["far_distance"]] * (K - 1)
    return names + noise + immut, routes, signs, thresholds, noise, immut


def expand_config(cfg: dict) -> dict:
    """Fill features/groups of a synthetic config from its generator parameters."""
    if (cfg.get("generator") or {}).get("kind") == "bimodal":
        return _expand_bimodal(cfg)
    p = {**DEFAULTS, **(cfg.get("generator") or {})}
    names, routes, signs, thr, noise, immut = _layout(p)
    K = p["n_routes"]
    route_feats = [j for r in routes for j in r]
    if p["descriptor"] == "aligned":
        group_of = {j: f"route_{k}" for k, r in enumerate(routes) for j in r}
        groups = [f"route_{k}" for k in range(K)]
    elif p["descriptor"] == "shuffled":
        rng = np.random.default_rng(p["seed"] + 1)
        perm = rng.permutation(route_feats)
        size = p["features_per_route"]
        group_of = {int(j): f"group_{i // size}" for i, j in enumerate(perm)}
        groups = [f"group_{k}" for k in range(K)]
    else:
        raise ValueError("descriptor must be 'aligned' or 'shuffled'")
    feats = []
    for j, n in enumerate(names):
        if n in immut:
            feats.append(dict(name=n, type="numeric", constraint="immutable"))
        elif n in noise:
            feats.append(dict(name=n, type="numeric", constraint="free"))
        else:
            feats.append(dict(name=n, type="numeric", constraint="free", group=group_of[j]))
    return {**cfg, "generator": p, "groups": groups, "ungrouped": list(noise),
            "features": feats, "target": cfg.get("target", "y"),
            "favorable_class": cfg.get("favorable_class", 1)}


@dataclass
class GroundTruth:
    routes: list
    signs: list
    thresholds: list

    def margins(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.column_stack([s * X[:, r].mean(axis=1) - t
                                for r, s, t in zip(self.routes, self.signs, self.thresholds)])

    def label(self, X: np.ndarray) -> np.ndarray:
        return (self.margins(X).max(axis=1) > 0).astype(int)

    def routes_hit(self, V: np.ndarray) -> set:
        if len(V) == 0:
            return set()
        return set(np.flatnonzero((self.margins(V) > 0).any(axis=0)).tolist())

    def summary(self, x: np.ndarray, V: np.ndarray) -> dict:
        """Per-instance route metrics over the VALID counterfactuals V."""
        hit = self.routes_hit(V)
        K = len(self.routes)
        # route_recall_single: only counterfactuals that satisfy exactly ONE route count.
        # One that changes everything and lands on several routes is one dense strategy,
        # not several (added 2026-11-28 after the first look at the results).
        H = self.margins(V) > 0 if len(V) else np.zeros((0, K), bool)
        single = H[H.sum(axis=1) == 1].any(axis=0).sum()
        return dict(n_routes=K, routes_found=len(hit), route_recall=len(hit) / K,
                    route_recall_single=float(single) / K,
                    near_route_found=0 in hit, far_routes_found=len(hit - {0}),
                    cf_on_no_true_route=int(np.sum(self.margins(V).max(axis=1) <= 0)) if len(V) else 0,
                    # valid for the DATA, not only for the model: share on at least one true route
                    true_validity=float(np.mean(H.any(axis=1))) if len(V) else np.nan)

    @classmethod
    def from_meta(cls, meta: dict) -> "GroundTruth":
        g = meta["ground_truth"]
        return cls(g["routes"], g["signs"], g["thresholds"])


def generate(params: dict) -> tuple[pd.DataFrame, dict]:
    if (params or {}).get("kind") == "bimodal":
        return _generate_bimodal(params)
    p = {**DEFAULTS, **(params or {})}
    names, routes, signs, thr, noise, immut = _layout(p)
    rng = np.random.default_rng(p["seed"])
    n, d, K = p["n_samples"], len(names), p["n_routes"]
    n_base = int(round(p["base_fraction"] * n))
    X = [rng.normal(0, 1, (n_base, d))]
    per = (n - n_base) // K
    for k in range(K):
        Xk = rng.normal(0, 1, (per, d))
        shift = rng.uniform(0, thr[k] + 1.0, size=per)       # spread across the boundary
        Xk[:, routes[k]] += signs[k] * shift[:, None]
        X.append(Xk)
    X = np.vstack(X)
    gt = GroundTruth(routes, signs, thr)
    eps = rng.normal(0, p["label_noise"], (len(X), K))
    y = ((gt.margins(X) + eps).max(axis=1) > 0).astype(int)
    df = pd.DataFrame(X, columns=names)
    df["y"] = y
    df = df.sample(frac=1.0, random_state=p["seed"]).reset_index(drop=True)
    route_share = np.bincount(gt.margins(X[y == 1]).argmax(axis=1), minlength=K) / max(1, (y == 1).sum())
    meta = dict(generator=p, generator_hash=params_hash(p),
                ground_truth=dict(routes=routes, signs=signs, thresholds=thr),
                favorable_share_by_route=[round(float(s), 3) for s in route_share])
    return df, meta


# ==================================================================== bimodal
"""Bimodal simulation: a local and a global optimum (professor's suggestion).

The favorable class is the union of two boxes in the (f_a, f_b) plane:

  wide    far along f_a, large: most favorable points, so it dominates the learned
          probability around the base cloud and pulls the gradient (LOCAL optimum)
  narrow  nearer along f_b, small: for instances near the origin it is the CLOSEST
          favorable region (GLOBAL optimum), but its pull does not reach them

The MOAT is what makes the narrow box a trap for gradient methods: ``moat_share`` of
the points are drawn in a band of width ``moat_width`` around the narrow box (all
unfavorable by the label rule). Moving from x toward the narrow box first LOWERS the
predicted probability, so the gradient leads to the wide box, while the narrow box
stays the closest favorable region. Without it the NN's gradient pointed to the narrow
box in 80-97% of the instances where it is optimal (calibration of 2026-11-28).

A method that follows the model's gradient from x should end in the wide box; the
question is whether QD methods also find the narrow one. Because the boxes are
known, the optimal (minimal Guidotti) distance to each one is exact for every
instance, so we can say which mode is optimal and how far each method is from it.

Label rule (on the TRUE boxes, not the model)::

    margin_m(x) = min_j (half_m[j] - |x[j] - center_m[j]|)      j in {f_a, f_b}
    y = 1  iff  max_m (margin_m(x) + eps_m) > 0,   eps_m ~ N(0, label_noise)
"""

BIMODAL_DEFAULTS = dict(kind="bimodal", seed=20261128, n_samples=6000, base_fraction=0.6,
                        n_noise=2, n_immutable=1,
                        wide_center=[3.0, 0.0], wide_half=[1.0, 2.0],
                        narrow_center=[0.0, 1.7], narrow_half=[0.35, 0.35],
                        narrow_share=0.3, spread=1.5, label_noise=0.05,
                        moat_width=0.0, moat_share=0.0)
MODES = ("wide", "narrow")
# Region metrics: a counterfactual within this distance (in the units of f_a, f_b; the narrow
# box's half-width) of a box has reached that box's region. Added 2026-11-29 after the first
# look at the results: a distance-minimizing search stops on the MODEL's boundary, often just
# outside the true box, and the strict metrics (inside the box) read that as "no mode found".
REGION_TOLERANCE = 0.35


def _bimodal_layout(p: dict):
    noise = [f"noise_{i}" for i in range(p["n_noise"])]
    immut = [f"immutable_{i}" for i in range(p["n_immutable"])]
    return ["f_a", "f_b"] + noise + immut, noise, immut


def _expand_bimodal(cfg: dict) -> dict:
    p = {**BIMODAL_DEFAULTS, **(cfg.get("generator") or {})}
    names, noise, immut = _bimodal_layout(p)
    feats = [dict(name="f_a", type="numeric", constraint="free", group="a"),
             dict(name="f_b", type="numeric", constraint="free", group="b")]
    feats += [dict(name=n, type="numeric", constraint="free") for n in noise]
    feats += [dict(name=n, type="numeric", constraint="immutable") for n in immut]
    return {**cfg, "generator": p, "groups": ["a", "b"], "ungrouped": list(noise),
            "features": feats, "target": cfg.get("target", "y"),
            "favorable_class": cfg.get("favorable_class", 1)}


def _box(p: dict, mode: str) -> dict:
    return dict(center=[float(v) for v in p[f"{mode}_center"]], half=[float(v) for v in p[f"{mode}_half"]])


def _generate_bimodal(params: dict) -> tuple[pd.DataFrame, dict]:
    p = {**BIMODAL_DEFAULTS, **(params or {})}
    names, _, _ = _bimodal_layout(p)
    rng = np.random.default_rng(p["seed"])
    n, d = p["n_samples"], len(names)
    n_base = int(round(p["base_fraction"] * n))
    n_narrow = int(round(p["narrow_share"] * (n - n_base)))
    counts = {"wide": n - n_base - n_narrow, "narrow": n_narrow}
    n_moat = int(round(p["moat_share"] * n))       # taken from the base cloud: n stays fixed
    X = [rng.normal(0, 1, (n_base - n_moat, d))]
    if n_moat:
        X.append(_moat_points(_box(p, "narrow"), p["moat_width"], n_moat, d, rng))
    for mode in MODES:
        b = _box(p, mode)
        Xm = rng.normal(0, 1, (counts[mode], d))
        for j in (0, 1):   # uniform over the box widened by `spread`, so points cross its boundary
            h = b["half"][j] * p["spread"]
            Xm[:, j] = rng.uniform(b["center"][j] - h, b["center"][j] + h, counts[mode])
        X.append(Xm)
    X = np.vstack(X)
    truth = BimodalTruth(_box(p, "wide"), _box(p, "narrow"))
    eps = rng.normal(0, p["label_noise"], (len(X), 2))
    y = ((truth.margins(X) + eps).max(axis=1) > 0).astype(int)
    df = pd.DataFrame(X, columns=names)
    df["y"] = y
    df = df.sample(frac=1.0, random_state=p["seed"]).reset_index(drop=True)
    inside = truth.margins(X[y == 1]).argmax(axis=1)
    share = {m: round(float(np.mean(inside == i)), 3) for i, m in enumerate(MODES)}
    meta = dict(generator=p, generator_hash=params_hash(p),
                ground_truth=dict(kind="bimodal", wide=_box(p, "wide"), narrow=_box(p, "narrow")),
                favorable_share_by_mode=share)
    return df, meta


def _moat_points(box: dict, width: float, n: int, d: int, rng) -> np.ndarray:
    """n points uniform in the band 0 < max_j(|x_j - c_j| - h_j) <= width around the box
    (rejection sampling), other features N(0, 1)."""
    c, h = np.array(box["center"]), np.array(box["half"])
    out = []
    while sum(len(o) for o in out) < n:
        P = rng.uniform(c - h - width, c + h + width, size=(4 * n, 2))
        gap = (np.abs(P - c) - h).max(axis=1)
        out.append(P[(gap > 0) & (gap <= width)])
    ab = np.vstack(out)[:n]
    Xm = rng.normal(0, 1, (n, d))
    Xm[:, :2] = ab
    return Xm


class BimodalTruth:
    """Known favorable boxes; MAD-weighted distances match metrics.guidotti_distance
    (all simulation features are numeric: distance = mean_j |delta_j| / MAD_j)."""

    def __init__(self, wide: dict, narrow: dict, mads: np.ndarray | None = None, d: int | None = None):
        self.boxes = {"wide": wide, "narrow": narrow}
        self.mads, self.d = mads, d

    def margins(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        cols = []
        for m in MODES:
            c, h = np.array(self.boxes[m]["center"]), np.array(self.boxes[m]["half"])
            cols.append((h - np.abs(X[:, :2] - c)).min(axis=1))
        return np.column_stack(cols)

    def label(self, X: np.ndarray) -> np.ndarray:
        return (self.margins(X).max(axis=1) > 0).astype(int)

    def gaps(self, X: np.ndarray) -> np.ndarray:
        """Chebyshev distance from each row to each box in the (f_a, f_b) plane (0 inside)."""
        X = np.atleast_2d(X)
        cols = []
        for m in MODES:
            c, h = np.array(self.boxes[m]["center"]), np.array(self.boxes[m]["half"])
            cols.append(np.maximum(np.abs(X[:, :2] - c) - h, 0.0).max(axis=1))
        return np.column_stack(cols)

    def optimal_distances(self, x: np.ndarray) -> dict:
        """Minimal Guidotti distance from x to each box (only f_a and f_b move)."""
        out = {}
        for m in MODES:
            c, h = np.array(self.boxes[m]["center"]), np.array(self.boxes[m]["half"])
            gap = np.maximum(np.abs(x[:2] - c) - h, 0.0)
            out[m] = float(np.sum(gap / self.mads[:2]) / self.d)
        return out

    def summary(self, x: np.ndarray, V: np.ndarray) -> dict:
        """Per-instance metrics over the VALID counterfactuals V."""
        opt = self.optimal_distances(x)
        best = min(MODES, key=lambda m: opt[m])
        M = self.margins(V) if len(V) else np.empty((0, 2))
        hit = {m for i, m in enumerate(MODES) if (M[:, i] > 0).any()} if len(V) else set()
        excess = np.nan
        if best in hit and opt[best] > 0:
            inside = V[M[:, MODES.index(best)] > 0]
            dist = np.sum(np.abs(inside - x) / self.mads, axis=1) / self.d
            excess = float(dist.min() / opt[best] - 1.0)
        reached = set()
        if len(V):
            G = self.gaps(V)
            near = G.argmin(axis=1)                       # each counterfactual's nearest box
            ok = G.min(axis=1) <= REGION_TOLERANCE
            reached = {MODES[i] for i in np.unique(near[ok])}
        return dict(
            regions_reached=len(reached), optimal_region_reached=best in reached,
            local_region_only=bool(reached) and best not in reached,
            n_modes=2, modes_found=len(hit), optimum_is_narrow=best == "narrow",
            optimal_mode_found=best in hit, local_only=bool(hit) and best not in hit,
            narrow_found="narrow" in hit, wide_found="wide" in hit, optimum_excess=excess,
            cf_on_no_true_mode=int(np.sum(M.max(axis=1) <= 0)) if len(V) else 0,
            # valid for the DATA, not only for the model: share inside a true favorable box
            true_validity=float(np.mean(M.max(axis=1) > 0)) if len(V) else np.nan)

    @classmethod
    def from_meta(cls, meta: dict, mads: np.ndarray, d: int) -> "BimodalTruth":
        g = meta["ground_truth"]
        return cls(g["wide"], g["narrow"], np.asarray(mads, dtype=float), int(d))


def make_truth(meta: dict, spec):
    """Ground truth of a synthetic dataset: known routes or the bimodal boxes."""
    if meta["ground_truth"].get("kind") == "bimodal":
        return BimodalTruth.from_meta(meta, np.array([f.mad for f in spec.features]), spec.d)
    return GroundTruth.from_meta(meta)
