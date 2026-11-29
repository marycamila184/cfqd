import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cfqd import simulation as S
from cfqd import datasets as D


def test_generator_is_deterministic():
    a, ma = S.generate({"n_samples": 800})
    b, mb = S.generate({"n_samples": 800})
    assert a.equals(b) and ma["generator_hash"] == mb["generator_hash"]


def test_every_route_produces_favorable_points():
    df, meta = S.generate({"n_samples": 4000})
    assert all(s > 0.05 for s in meta["favorable_share_by_route"])


def test_route_hits_and_recall():
    gt = S.GroundTruth(routes=[[0, 1], [2, 3]], signs=[1, 1], thresholds=[1.0, 3.0])
    x = np.zeros(4)
    near = np.array([1.5, 1.5, 0, 0])
    far = np.array([0, 0, 3.5, 3.5])
    assert gt.routes_hit(np.array([near])) == {0}
    s = gt.summary(x, np.array([near, far]))
    assert s["route_recall"] == 1.0 and s["far_routes_found"] == 1


def test_shuffled_descriptor_is_not_aligned():
    cfg = S.expand_config({"name": "s", "source": {"kind": "synthetic"},
                           "generator": {"descriptor": "shuffled"}})
    by_group = {}
    for f in cfg["features"]:
        if f.get("group"):
            by_group.setdefault(f["group"], set()).add(f["name"].split("_")[0])
    assert any(len(v) > 1 for v in by_group.values())   # groups mix routes
    assert D.validate_config(cfg) == []


def _route_case():
    from cfqd import Constraint, DatasetSpec, Feature, FeatureType
    spec = DatasetSpec(name="r", target="y", groups=["a", "b"], features=[
        Feature(f"f{j}", FeatureType.NUMERIC, Constraint.FREE, "a" if j < 2 else "b") for j in range(4)
    ]).fit_ranges(np.random.default_rng(0).normal(0, 1, (200, 4)))
    gt = S.GroundTruth(routes=[[0, 1], [2, 3]], signs=[1, 1], thresholds=[1.0, 3.0])
    x = np.zeros(4)
    near = np.array([[1.5 + 0.01 * i, 1.5, 0, 0] for i in range(9)])   # 9 on the near route
    far = np.array([[0, 0, 3.5, 3.5]])                                   # 1 on the far route
    return spec, gt, x, np.vstack([near, far])


def test_truth_metrics_at_k_use_the_same_k_subset_as_the_other_metrics():
    """A method that returns many counterfactuals must not get route credit for the
    sheer size of its set: at k, the route metrics are taken on select_k's subset."""
    from cfqd.evaluation import select_k
    from cfqd.experiment import truth_at_k
    spec, gt, x, V = _route_case()
    out = truth_at_k(gt, x, V, spec, ks=(1, 2, 10))
    assert out["route_recall_at_1"] == 0.5          # only the closest: the near route
    assert out["route_recall_at_2"] == 1.0          # farthest-point adds the far one
    assert out["route_recall_at_10"] == gt.summary(x, V)["route_recall"]
    for k in (1, 2):
        assert out[f"cf_on_no_true_route_at_{k}"] == gt.summary(x, V[select_k(V, x, spec, k)])["cf_on_no_true_route"]
    assert "n_routes_at_1" not in out                # constants are not repeated per k


def test_summarize_reports_truth_metrics_at_k():
    from cfqd import Descriptor
    from cfqd.experiment import K_MATCHED, summarize
    from cfqd.methods.base import CFResult
    spec, gt, x, V = _route_case()

    class AllValid:
        def predict_uncounted(self, X):
            return np.ones(len(np.atleast_2d(X)), dtype=int)
    res = CFResult(method="m", cfs=V, n_queries=10, seconds=0.0)
    row = summarize(x, res, AllValid(), spec, 1, Descriptor(spec), truth=gt)
    for k in K_MATCHED:
        assert f"route_recall_at_{k}" in row
    assert row["route_recall_at_1"] == 0.5 and row["route_recall"] == 1.0


def test_single_route_recall_ignores_counterfactuals_that_hit_several_routes():
    """A counterfactual that changes everything and satisfies two routes at once is ONE
    (dense) strategy: route_recall counts both routes, route_recall_single counts neither."""
    gt = S.GroundTruth(routes=[[0, 1], [2, 3]], signs=[1, 1], thresholds=[1.0, 3.0])
    x = np.zeros(4)
    dense = np.array([1.5, 1.5, 3.5, 3.5])
    near = np.array([1.5, 1.5, 0, 0])
    s = gt.summary(x, np.array([dense]))
    assert s["route_recall"] == 1.0 and s["route_recall_single"] == 0.0
    s = gt.summary(x, np.array([dense, near]))
    assert s["route_recall_single"] == 0.5
    assert gt.summary(x, np.empty((0, 4)))["route_recall_single"] == 0.0


def test_true_validity_is_the_share_of_counterfactuals_on_a_true_route():
    """Valid for the MODEL is not valid for the data: a counterfactual the model accepts by
    mistake lies on no true route. true_validity = share on at least one true route."""
    gt = S.GroundTruth(routes=[[0, 1], [2, 3]], signs=[1, 1], thresholds=[1.0, 3.0])
    x = np.zeros(4)
    on = np.array([1.5, 1.5, 0, 0])
    off = np.array([0.5, 0.5, 0, 0])                    # the model may accept it; the data do not
    s = gt.summary(x, np.array([on, off, off, off]))
    assert s["true_validity"] == 0.25
    assert np.isnan(gt.summary(x, np.empty((0, 4)))["true_validity"])
