"""Evaluation of the controlled GA-vs-QD comparison: plausibility, yNN, k-matched
set metrics, and coverage checks that do not depend on the search grid."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, CountingModel, DatasetSpec, Descriptor, Feature, FeatureType
from cfqd import models as M
from cfqd.metrics import guidotti_distance
from cfqd.evaluation import Plausibility, count_diversity, select_k, shuffled_descriptors
from cfqd.experiment import K_MATCHED, summarize
from cfqd.methods import RandomSearch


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


# ------------------------------------------------------------- plausibility
def test_a_training_point_is_plausible_and_a_far_point_is_not(setup):
    X, y, spec, lr, x = setup
    pl = Plausibility(X, y, CountingModel(lr), spec, desired=1)
    inside = X[np.flatnonzero(y == 1)[:5]]
    outside = inside.copy()
    outside[:, 0] = spec.features[0].high        # extreme income and debt together
    outside[:, 1] = spec.features[1].low
    a, b = pl.per_cf(inside), pl.per_cf(outside)
    assert np.allclose(a["implausibility"], 0.0)  # its own nearest neighbour
    assert (b["implausibility"] > a["implausibility"]).all()
    assert b["lof"].mean() > a["lof"].mean()


def test_ynn_is_the_share_of_neighbours_predicted_desired(setup):
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    pl = Plausibility(X, y, cm, spec, desired=1, k_ynn=5)
    pred = cm.predict_uncounted(X)
    fav, unf = X[pred == 1][:20], X[pred == 0][:20]
    assert pl.per_cf(fav)["ynn"].mean() > pl.per_cf(unf)["ynn"].mean()
    assert ((pl.per_cf(fav)["ynn"] >= 0) & (pl.per_cf(fav)["ynn"] <= 1)).all()


def test_plausibility_does_not_spend_the_budget(setup):
    X, y, spec, lr, x = setup
    cm = CountingModel(lr, budget=0)
    Plausibility(X, y, cm, spec, desired=1).summary(X[:3])
    assert cm.n_queries == 0


# ------------------------------------------------------------------ select_k
def test_select_k_starts_at_the_closest_and_spreads_out(setup):
    X, y, spec, lr, x = setup
    V = np.array([x + [1, 0, 0, 0, 0], x + [2, 0, 0, 0, 0], x + [40, 0, 0, 0, 0]], dtype=float)
    assert list(select_k(V, x, spec, 2)) == [0, 2]   # closest first, then the farthest from it
    assert sorted(select_k(V, x, spec, 10)) == [0, 1, 2]
    assert len(select_k(np.empty((0, spec.d)), x, spec, 5)) == 0


# ---------------------------------------------------- DiCE's count diversity
def test_count_diversity_is_the_share_of_differing_features_over_pairs():
    """Mothilal et al. (2020): mean over pairs of the fraction of features that differ."""
    a = np.array([0.0, 0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0, 0.0])        # differs from a in 1 of 4 features
    c = np.array([1.0, 1.0, 1.0, 1.0])        # differs from a in 4, from b in 3
    assert count_diversity(np.array([a, a])) == 0.0
    assert count_diversity(np.array([a, b, c])) == pytest.approx((1 / 4 + 4 / 4 + 3 / 4) / 3)
    assert np.isnan(count_diversity(np.array([a])))


# ------------------------------------------------------- reshuffled groups
def test_shuffled_descriptors_keep_group_sizes_and_are_deterministic(setup):
    X, y, spec, lr, x = setup
    a = shuffled_descriptors(spec, n=3, seed=0)
    b = shuffled_descriptors(spec, n=3, seed=0)
    sizes = sorted(len(spec.group_indices(g)) for g in spec.groups)
    for da, db in zip(a, b):
        assert [f.group for f in da.spec.features] == [f.group for f in db.spec.features]
        assert sorted(len(da.spec.group_indices(g)) for g in da.spec.groups) == sizes
    assert [f.group for f in spec.features] == ["income", "debt", "education", "income", None]  # untouched
    assert any([f.group for f in d.spec.features] != [f.group for f in spec.features] for d in a)


# ------------------------------------------------------------------ summarize
def test_summary_reports_set_metrics_at_k_and_plausibility(setup):
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = RandomSearch().explain(x, cm, spec, desired=1, budget=1000, seed=0)
    desc = Descriptor(spec)
    row = summarize(x, res, cm, spec, 1, desc, plaus=Plausibility(X, y, cm, spec, desired=1))
    for k in K_MATCHED:
        assert row[f"coverage_at_{k}"] <= row["coverage"]
        assert row[f"n_cells_at_{k}"] <= k
        for m in ("dist_mean", "l0_mean", "implausibility_mean", "lof_outlier_frac"):
            assert np.isfinite(row[f"{m}_at_{k}"])
        if k > 1:
            assert 0 <= row[f"count_diversity_at_{k}"] <= 1
    assert row["coverage_at_1"] == pytest.approx(1 / desc.n_feasible_cells)
    assert row["qd_score_norm"] == pytest.approx(row["qd_score"] / desc.n_feasible_cells)
    assert 0 <= row["coverage_shuffled"] <= 1
    for col in ("implausibility_mean", "lof_mean", "lof_outlier_frac", "ynn_mean"):
        assert np.isfinite(row[col])
    assert "domain_violations" not in row


def test_summary_reports_the_three_selection_rules(setup):
    """A: closest then farthest-point (_at_k); B: the k nearest (_at_k_near); C: the k of lowest
    DiCE loss (_at_k_loss), DiCE's own criterion."""
    from cfqd.evaluation import DiceLoss
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = RandomSearch().explain(x, cm, spec, desired=1, budget=1500, seed=0)
    assert len(res.cfs) > 30
    dl = DiceLoss(X, spec)
    row = summarize(x, res, cm, spec, 1, Descriptor(spec), dice_loss=dl)
    V = res.cfs[cm.predict_uncounted(res.cfs) == 1]
    d = np.array([guidotti_distance(x, c, spec) for c in V])
    assert row["dist_mean_at_10_near"] == pytest.approx(np.sort(d)[:10].mean())
    assert row["dist_mean_at_10_near"] <= row["dist_mean_at_10"]
    lo = np.argsort(dl(x, V), kind="stable")[:10]
    assert row["dist_mean_at_10_loss"] == pytest.approx(d[lo].mean())
    assert row["dice_loss_mean_at_10_loss"] <= row["dice_loss_mean_at_10"]
    for rule in ("", "_near", "_loss"):
        for m in ("diversity", "count_diversity", "l0_mean", "implausibility_mean", "redundancy_mean"):
            assert f"{m}_at_10{rule}" in row


def test_revert_unneeded_leaves_only_necessary_changes(setup):
    """Post-hoc cleanup: every change that can go back to x keeping the desired class is undone,
    so the result is still valid, has redundancy 0 and changes a subset of what it changed."""
    from cfqd.evaluation import revert_unneeded
    from cfqd.metrics import redundancy
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = RandomSearch(max_changes=3).explain(x, cm, spec, desired=1, budget=1500, seed=0)
    V = res.cfs[cm.predict_uncounted(res.cfs) == 1][:30]
    extra = V.copy()
    extra[:, 3] = (x[3] + 1) % 4                    # an unneeded nominal change on top
    extra = extra[cm.predict_uncounted(extra) == 1]
    assert len(extra) and any(redundancy(cm, x, c, 1) > 0 for c in extra)
    clean = revert_unneeded(cm, x, extra, 1, spec)
    assert (cm.predict_uncounted(clean) == 1).all()
    assert all(redundancy(cm, x, c, 1) == 0 for c in clean)
    changed_before = np.abs(extra - x) > 1e-9
    changed_after = np.abs(clean - x) > 1e-9
    assert not (changed_after & ~changed_before).any()
    assert changed_after.sum() < changed_before.sum()
    assert (clean[changed_after] == extra[changed_after]).all()   # kept changes keep their value
    assert cm.n_queries == res.n_queries                         # the cleanup spends no budget


def test_revert_unneeded_in_one_batch_equals_one_counterfactual_at_a_time(setup):
    """The cleanup runs every counterfactual in lockstep (one model call per step for all of them,
    each with its own original x); the result must be what cleaning each one alone gives."""
    from cfqd.evaluation import revert_unneeded
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    pred = cm.predict_uncounted(X)
    xs = X[np.flatnonzero(pred == 0)[:3]]
    C, owners = [], []
    for i, xi in enumerate(xs):
        res = RandomSearch().explain(xi, cm, spec, desired=1, budget=800, seed=i)
        V = res.cfs[cm.predict_uncounted(res.cfs) == 1][:8]
        V[:, 3] = (xi[3] + 1) % 4
        C.append(V)
        owners += [i] * len(V)
    C, owners = np.vstack(C), np.array(owners)
    batch = revert_unneeded(cm, xs[owners], C, 1, spec)
    one = np.vstack([_revert_one(cm, xs[o], C[j], spec) for j, o in enumerate(owners)])
    assert np.array_equal(batch, one)


def _revert_one(model, x, c, spec, desired=1):
    """Reference: the cleanup of one counterfactual, written as plainly as possible."""
    nom = np.array([f.is_nominal for f in spec.features])
    mads = np.array([f.mad or 1.0 for f in spec.features])
    c = c.copy()
    reverted = True
    while reverted:
        reverted = False
        changed = np.flatnonzero(np.abs(c - x) > 1e-9)
        cost = np.where(nom[changed], 1.0, np.abs(c[changed] - x[changed]) / mads[changed])
        for j in changed[np.argsort(-cost, kind="stable")]:
            y = c.copy()
            y[j] = x[j]
            if model.predict_uncounted(y[None, :])[0] == desired:
                c, reverted = y, True
    return c


def test_summary_reports_the_ten_before_and_after_cleanup(setup):
    """The same 10 of each rule, after revert_unneeded: columns <metric>_clean_at_10[rule]."""
    from cfqd.evaluation import DiceLoss
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = RandomSearch().explain(x, cm, spec, desired=1, budget=1500, seed=0)
    row = summarize(x, res, cm, spec, 1, Descriptor(spec), plaus=Plausibility(X, y, cm, spec, desired=1),
                    dice_loss=DiceLoss(X, spec))
    for rule in ("", "_near", "_loss"):
        assert row[f"redundancy_mean_clean_at_10{rule}"] == 0
        assert row[f"l0_mean_clean_at_10{rule}"] <= row[f"l0_mean_at_10{rule}"]
        assert row[f"dist_mean_clean_at_10{rule}"] <= row[f"dist_mean_at_10{rule}"] + 1e-12
        for m in ("diversity", "count_diversity", "dice_loss_mean", "implausibility_mean",
                  "n_strategies", "n_distinct"):
            assert np.isfinite(row[f"{m}_clean_at_10{rule}"])


def test_summary_reports_redundancy_on_the_k_picked_by_each_rule(setup):
    """CARLA's redundancy (changed features that can go back to x keeping the desired class),
    averaged over the same k counterfactuals as the other set metrics, besides the mean over
    every valid counterfactual."""
    from cfqd.evaluation import DiceLoss
    from cfqd.metrics import redundancy
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = RandomSearch().explain(x, cm, spec, desired=1, budget=1500, seed=0)
    dl = DiceLoss(X, spec)
    row = summarize(x, res, cm, spec, 1, Descriptor(spec), dice_loss=dl)
    V = res.cfs[cm.predict_uncounted(res.cfs) == 1]
    red = np.array([redundancy(cm, x, c, 1) for c in V])
    d = np.array([guidotti_distance(x, c, spec) for c in V])
    near = np.argsort(d, kind="stable")[:10]
    lo = np.argsort(dl(x, V), kind="stable")[:10]
    assert row["redundancy_mean"] == pytest.approx(red.mean())
    assert row["redundancy_mean_at_10_near"] == pytest.approx(red[near].mean())
    assert row["redundancy_mean_at_10_loss"] == pytest.approx(red[lo].mean())
    assert row["redundancy_mean_at_10"] == pytest.approx(red[select_k(V, x, spec, 10)].mean())
