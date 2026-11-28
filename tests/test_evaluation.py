"""Evaluation of the controlled GA-vs-QD comparison: plausibility, yNN, k-matched
set metrics, and coverage checks that do not depend on the search grid."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, CountingModel, DatasetSpec, Descriptor, Feature, FeatureType
from cfqd import models as M
from cfqd.evaluation import AltGrid, Plausibility, count_diversity, select_k, shuffled_descriptors
from cfqd.experiment import K_MATCHED, summarize
from cfqd.methods import GeneticSearch, MapElites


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


# ------------------------------------------------- grids nobody searched with
def test_alt_grid_ignores_direction_and_bins_the_number_of_changes(setup):
    X, y, spec, lr, x = setup
    g = AltGrid(spec)
    up, down = x.copy(), x.copy()
    up[0] += 5
    down[0] -= 5
    assert g.cell(x, up) == g.cell(x, down)        # same groups changed, direction ignored
    two = up.copy()
    two[1] += 1                                    # a second group, a second feature
    assert g.cell(x, two) != g.cell(x, up)
    many = two.copy()
    many[2] += 1
    many[3] = (x[3] + 1) % 4                       # 4 changed features -> the "4+" bin
    assert g.cell(x, many)[1] == 3
    five = many.copy()
    five[4] += 1                                   # 5 changed features: still the "4+" bin
    assert g.cell(x, five)[1] == 3
    assert g.n_cells == (2 ** 3 - 1) * 4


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
@pytest.mark.parametrize("make", [lambda: MapElites(), lambda: GeneticSearch()])
def test_summary_reports_controlled_comparison_metrics(setup, make):
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = make().explain(x, cm, spec, desired=1, budget=1000, seed=0)
    desc = Descriptor(spec)
    row = summarize(x, res, cm, spec, 1, desc, plaus=Plausibility(X, y, cm, spec, desired=1))
    for k in K_MATCHED:
        assert row[f"coverage_at_{k}"] <= row["coverage"]
        assert row[f"n_cells_at_{k}"] <= k
        for m in ("dist_mean", "l0_mean", "implausibility_mean", "lof_outlier_frac"):
            assert np.isfinite(row[f"{m}_at_{k}"])
        assert row[f"coverage_alt_at_{k}"] <= row["coverage_alt"]   # grid-blind diversity at equal k
        if k > 1:
            assert 0 <= row[f"count_diversity_at_{k}"] <= 1
    assert row["coverage_at_1"] == pytest.approx(1 / desc.n_feasible_cells)
    assert row["qd_score_norm"] == pytest.approx(row["qd_score"] / desc.n_feasible_cells)
    assert 0 <= row["coverage_plausible"] <= row["coverage"]
    assert 0 <= row["coverage_closed"] <= 1 and 0 <= row["coverage_alt"] <= 1
    assert 0 <= row["coverage_shuffled"] <= 1
    for col in ("implausibility_mean", "lof_mean", "lof_outlier_frac", "ynn_mean"):
        assert np.isfinite(row[col])
    assert "domain_violations" not in row


def test_plausible_coverage_drops_cells_held_only_by_outliers(setup):
    """An implausible counterfactual alone in its cell fills it for coverage, not for
    coverage_plausible."""
    X, y, spec, lr, x = setup
    from cfqd.methods import CFResult
    cm = CountingModel(lr)
    pl = Plausibility(X, y, cm, spec, desired=1)
    fav = X[(y == 1) & (cm.predict_uncounted(X) == 1)]
    plausible = fav[np.argmin([np.abs(c - x).sum() for c in fav])]
    absurd = x.copy()
    absurd[0], absurd[1] = spec.features[0].high, spec.features[1].low
    assert cm.predict_uncounted(absurd[None])[0] == 1 and pl.per_cf(absurd[None])["lof_outlier"][0]
    desc = Descriptor(spec)
    res = CFResult("t", np.array([plausible, absurd]), 0, 0.0)
    row = summarize(x, res, cm, spec, 1, desc, plaus=pl)
    assert desc.cell(x, plausible) != desc.cell(x, absurd)
    assert row["coverage_plausible"] < row["coverage"]
