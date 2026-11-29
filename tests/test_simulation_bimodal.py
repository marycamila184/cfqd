"""Bimodal simulation (professor's suggestion): a local and a global optimum.

Two favorable boxes in the (f_a, f_b) plane: a WIDE box far along f_a, which pulls
the model's gradient, and a NARROW box nearer along f_b, which is the global
optimum for instances near the origin but whose pull does not reach them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import datasets as D
from cfqd import simulation as S
from cfqd.metrics import guidotti_distance

CFG = {"name": "b", "source": {"kind": "synthetic"}, "generator": {"kind": "bimodal"}}


def test_routes_generator_is_untouched_by_the_bimodal_kind():
    a, _ = S.generate({"n_samples": 800})
    b, _ = S.generate({"n_samples": 800, "kind": "routes"})
    assert a.equals(b)


def test_bimodal_generator_is_deterministic_and_hashed():
    a, ma = S.generate({"kind": "bimodal", "n_samples": 1000})
    b, mb = S.generate({"kind": "bimodal", "n_samples": 1000})
    assert a.equals(b) and ma["generator_hash"] == mb["generator_hash"]
    assert ma["ground_truth"]["kind"] == "bimodal"


def test_bimodal_config_is_valid_with_one_group_per_axis():
    cfg = S.expand_config(CFG)
    assert D.validate_config(cfg) == []
    assert cfg["groups"] == ["a", "b"]
    assert [f["name"] for f in cfg["features"]][:2] == ["f_a", "f_b"]


def test_both_modes_have_favorable_points_and_the_wide_one_has_more():
    df, meta = S.generate({"kind": "bimodal"})
    share = meta["favorable_share_by_mode"]
    assert share["narrow"] > 0.1 and share["wide"] > share["narrow"]


def test_narrow_mode_is_the_global_optimum_at_the_origin():
    truth = S.BimodalTruth.from_meta(S.generate({"kind": "bimodal"})[1], mads=np.ones(5), d=5)
    opt = truth.optimal_distances(np.zeros(5))
    assert opt["narrow"] < opt["wide"]


def test_optimal_distance_is_the_guidotti_distance_to_the_box(sim_spec):
    df, meta = S.generate({"kind": "bimodal"})
    mads = np.array([f.mad for f in sim_spec.features])
    truth = S.BimodalTruth.from_meta(meta, mads=mads, d=sim_spec.d)
    x = np.zeros(sim_spec.d)
    g = meta["ground_truth"]["narrow"]
    edge = x.copy()
    edge[1] = g["center"][1] - g["half"][1]          # closest point of the narrow box
    assert truth.optimal_distances(x)["narrow"] == pytest.approx(guidotti_distance(x, edge, sim_spec))


def test_summary_flags_local_only_and_global_found(sim_spec):
    df, meta = S.generate({"kind": "bimodal"})
    mads = np.array([f.mad for f in sim_spec.features])
    truth = S.BimodalTruth.from_meta(meta, mads=mads, d=sim_spec.d)
    x = np.zeros(sim_spec.d)
    w, n = meta["ground_truth"]["wide"], meta["ground_truth"]["narrow"]
    in_wide = x.copy()
    in_wide[0] = w["center"][0]
    in_narrow = x.copy()
    in_narrow[1] = n["center"][1]
    s = truth.summary(x, np.array([in_wide]))
    assert s["optimum_is_narrow"] and not s["optimal_mode_found"] and s["local_only"]
    s = truth.summary(x, np.array([in_wide, in_narrow]))
    assert s["optimal_mode_found"] and not s["local_only"] and s["modes_found"] == 2
    assert s["optimum_excess"] >= 0
    empty = truth.summary(x, np.empty((0, sim_spec.d)))
    assert empty["modes_found"] == 0 and np.isnan(empty["optimum_excess"])


def test_moat_surrounds_the_narrow_box_with_unfavorable_points():
    """The valley before the global optimum: extra points in a band around the narrow
    box, all unfavorable by the label rule (none of them inside either box)."""
    p = {"kind": "bimodal", "n_samples": 3000, "moat_width": 0.6, "moat_share": 0.15, "label_noise": 0.0}
    df, meta = S.generate(p)
    no_moat, _ = S.generate({**p, "moat_share": 0.0})
    n = meta["ground_truth"]["narrow"]
    c, h = np.array(n["center"]), np.array(n["half"])
    gap = np.abs(df[["f_a", "f_b"]].to_numpy() - c) - h
    in_band = (gap.max(axis=1) > 0) & (gap.max(axis=1) <= 0.6)
    gap0 = np.abs(no_moat[["f_a", "f_b"]].to_numpy() - c) - h
    in_band0 = (gap0.max(axis=1) > 0) & (gap0.max(axis=1) <= 0.6)
    # net gain a bit below n_moat = 450: the moat replaces base points, some already in the band
    assert in_band.sum() >= in_band0.sum() + 0.15 * 3000 * 0.8
    assert df.loc[in_band, "y"].mean() < 0.05
    assert len(df) == len(no_moat) == 3000            # the moat replaces base points, n is fixed


def test_make_truth_dispatches_on_the_generator_kind(sim_spec):
    _, routes = S.generate({"n_samples": 800})
    _, bimodal = S.generate({"kind": "bimodal", "n_samples": 800})
    assert isinstance(S.make_truth(routes, sim_spec), S.GroundTruth)
    assert isinstance(S.make_truth(bimodal, sim_spec), S.BimodalTruth)


@pytest.fixture(scope="module")
def sim_spec():
    cfg = S.expand_config(CFG)
    df, _ = S.generate(cfg["generator"])
    spec = D.spec_from_config(cfg)
    return spec.fit_ranges(df[spec.names].to_numpy())


def test_region_metrics_count_a_counterfactual_just_outside_a_box_as_having_reached_it():
    """A search that minimizes distance stops on the MODEL's boundary, which can sit just outside
    the true box: the strict metrics (inside the box) call that 'no mode found'. The region
    metrics count a counterfactual within the tolerance of a box as having reached its region,
    so 'went to the right place' is told apart from 'landed inside' (true_validity)."""
    truth = S.BimodalTruth.from_meta(S.generate({"kind": "bimodal"})[1], mads=np.ones(5), d=5)
    x = np.zeros(5)                                     # the narrow box is optimal at the origin
    near_narrow = np.array([0.0, 1.7 - 0.35 - 0.1, 0, 0, 0])   # 0.1 below the narrow box
    near_wide = np.array([3.0 - 1.0 - 0.1, 0.0, 0, 0, 0])      # 0.1 left of the wide box
    far = np.array([-3.0, -3.0, 0, 0, 0])                      # near no box
    s = truth.summary(x, np.array([near_narrow]))
    assert not s["optimal_mode_found"] and s["optimal_region_reached"]
    assert s["regions_reached"] == 1 and not s["local_region_only"]
    s = truth.summary(x, np.array([near_wide]))
    assert s["regions_reached"] == 1 and s["local_region_only"] and not s["optimal_region_reached"]
    s = truth.summary(x, np.array([far]))
    assert s["regions_reached"] == 0 and not s["optimal_region_reached"] and not s["local_region_only"]
    assert S.REGION_TOLERANCE == 0.35                   # the narrow box's half-width
