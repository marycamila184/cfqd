"""DiCE's genetic search (dice-ml 0.12) and its QD replacements."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, CountingModel, DatasetSpec, Descriptor, Feature, FeatureType
from cfqd import models as M
from cfqd.metrics import constraint_violations

SELECTIONS = ["genetic", "genetic_fixed", "genetic_full", "archive", "noselect", "map_elites", "ns", "nslc", "surprise",
              "novelty_surprise"]


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    n = 1200
    X = np.column_stack([
        rng.normal(50, 15, n),        # income    numeric free
        rng.normal(20, 10, n),        # debt      numeric free
        rng.integers(0, 5, n),        # education ordinal increase-only
        rng.integers(0, 4, n),        # housing   nominal free
        rng.integers(18, 70, n),      # age       numeric immutable
    ]).astype(float)
    y = ((X[:, 0] - X[:, 1] + 5 * X[:, 2] + rng.normal(0, 8, n)) > 45).astype(int)
    spec = DatasetSpec(name="syn", target="y", groups=["income", "debt", "education"], features=[
        Feature("income", FeatureType.NUMERIC, Constraint.FREE, "income"),
        Feature("debt", FeatureType.NUMERIC, Constraint.FREE, "debt"),
        Feature("education", FeatureType.ORDINAL, Constraint.INCREASE_ONLY, "education"),
        Feature("housing", FeatureType.NOMINAL, Constraint.FREE, "income"),
        Feature("age", FeatureType.NUMERIC, Constraint.IMMUTABLE),
    ]).fit_ranges(X)
    lr = M.train_lr_torch(X, y, M.Encoder.fit(spec, X), seed=0)
    x = X[np.flatnonzero(lr.predict(X) == 0)[0]]
    return X, y, spec, lr, x


def make(setup, selection, **kw):
    from cfqd.methods import Dice
    X, y, spec, lr, x = setup
    return Dice(X, y, spec, selection=selection, **kw)


@pytest.mark.parametrize("selection", SELECTIONS)
def test_every_variant_returns_valid_feasible_counterfactuals_within_budget(setup, selection):
    X, y, spec, lr, x = setup
    cm = CountingModel(lr)
    res = make(setup, selection).explain(x, cm, spec, desired=1, budget=1500, seed=0)
    assert res.n_queries <= 1500
    assert len(res.cfs) > 0 and (lr.predict(res.cfs) == 1).all()
    assert sum(constraint_violations(x, c, spec) for c in res.cfs) == 0
    if selection in ("genetic", "genetic_fixed"):
        assert len(res.cfs) <= 10                       # total_CFs, as in DiCE


@pytest.mark.parametrize("selection", SELECTIONS)
def test_every_variant_is_deterministic_given_the_seed(setup, selection):
    X, y, spec, lr, x = setup
    a = make(setup, selection).explain(x, CountingModel(lr), spec, desired=1, budget=800, seed=4)
    b = make(setup, selection).explain(x, CountingModel(lr), spec, desired=1, budget=800, seed=4)
    assert np.array_equal(a.cfs, b.cfs)


def test_fixed_mutation_draws_over_the_whole_range_and_the_original_pins_the_minimum(setup):
    """dice-ml 0.12 mutates a continuous feature with uniform(low, low) (open PR #472)."""
    import random
    from cfqd.methods.dice import mate_fixed
    X, y, spec, lr, x = setup
    m = make(setup, "genetic")
    exp = m._prepare(x, CountingModel(lr), 1)          # a configured dice-ml explainer
    q = exp.x1
    random.seed(0)
    np.random.seed(0)
    lo = exp.feature_range["income"][0]
    orig = [exp.mate(q, q, ["income"], q)[0] for _ in range(400)]
    fixed = [mate_fixed(exp, q, q, ["income"], q)[0] for _ in range(400)]
    mutated_orig = [v for v in orig if v != q[0]]
    mutated_fixed = [v for v in fixed if v != q[0]]
    assert mutated_orig and all(v == lo for v in mutated_orig)
    assert len(set(mutated_fixed)) > 50 and min(mutated_fixed) >= lo


def test_fixed_parents_come_from_the_fitter_half():
    """dice-ml draws parents from the first half of a population np.unique re-sorted
    lexicographically; the fix draws them from the fitter half (loss-sorted)."""
    from cfqd.methods.dice import next_generation
    ranked = np.arange(20, dtype=float)[:, None]        # already sorted by loss: row i has loss i
    seen = []

    def mate(a, b):
        seen.extend([a[0], b[0]])
        return a
    pop = next_generation(ranked, n_elite=2, size=20, mate=mate)
    assert len(pop) == 20 and np.array_equal(pop[:2], ranked[:2])   # elites kept
    assert max(seen) < 10                                            # parents in the fitter half


def test_archive_control_holds_the_fixed_gas_result(setup):
    """Same trajectory as genetic_fixed (same seed), plus memory of every valid candidate."""
    X, y, spec, lr, x = setup
    ga = make(setup, "genetic_fixed").explain(x, CountingModel(lr), spec, desired=1, budget=1500, seed=2)
    ar = make(setup, "archive").explain(x, CountingModel(lr), spec, desired=1, budget=1500, seed=2)
    assert ga.n_queries == ar.n_queries
    rows = {c.tobytes() for c in ar.cfs}
    assert all(c.tobytes() in rows for c in ga.cfs) and len(ar.cfs) > len(ga.cfs)


def test_map_elites_keeps_one_elite_per_cell(setup):
    X, y, spec, lr, x = setup
    res = make(setup, "map_elites").explain(x, CountingModel(lr), spec, desired=1, budget=1500, seed=0)
    desc = Descriptor(spec)
    cells = [desc.cell(x, c) for c in res.cfs]
    assert len(cells) == len(set(cells)) > 1


def test_repeated_rows_are_charged_once(setup):
    """DiCE re-predicts its elites every generation; a row already paid for is not paid again."""
    from cfqd.methods.dice import _Proxy
    X, y, spec, lr, x = setup
    import pandas as pd
    cm = CountingModel(lr)
    p = _Proxy(spec.names)
    p.counting = cm
    df = pd.DataFrame(X[:5], columns=spec.names)
    a = p.predict_proba(df)
    b = p.predict_proba(pd.concat([df, df]))
    assert cm.n_queries == 5 and np.allclose(b[:5], a) and np.allclose(b[5:], a)


def test_every_variant_is_registered():
    from cfqd.experiment import REGISTRY
    for s in SELECTIONS:
        assert f"dice_{s}" in REGISTRY


def test_fast_label_decode_is_identical_to_dice_mls(setup):
    """dice-ml decodes one value at a time (95% of DiCE's run time); the vectorized
    decoder must give the very same DataFrame, values and dtypes."""
    from cfqd.methods.dice import fast_label_decode
    X, y, spec, lr, x = setup
    exp = make(setup, "genetic")._prepare(x, CountingModel(lr), 1)
    orig = type(exp).label_decode
    rng = np.random.default_rng(0)
    pop = exp.cfs.copy()
    pop[:, 3] = rng.integers(0, 4, len(pop))            # every housing code
    for P in (pop, pop[0]):
        a, b = orig(exp, P), fast_label_decode(exp, P)
        assert a.equals(b) and list(a.dtypes) == list(b.dtypes)


def test_fixed_ga_searches_until_the_budget_and_the_original_stops_early(setup):
    """dice-ml stops once the best loss is stable for 5 generations (a few hundred queries
    out of 10,000); the GA compared with the QD variants spends the same budget."""
    X, y, spec, lr, x = setup
    orig = make(setup, "genetic").explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=0)
    fixed = make(setup, "genetic_fixed").explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=0)
    assert orig.n_queries < 2500 and fixed.n_queries > 4000


def test_fixed_mutation_keeps_integer_features_integer(setup):
    """dice-ml's random init rounds every draw to the feature's decimal precision; the fixed
    mutation must do the same, or ages and counts become 33.7."""
    import random
    from cfqd.methods import Dice
    from cfqd.methods.dice import mate_fixed
    X, y, spec, lr, x = setup
    Xi = X.copy()
    Xi[:, 1] = np.round(Xi[:, 1])                       # debt: integer-valued
    m = Dice(Xi, y, spec, selection="genetic_fixed")
    exp = m._prepare(Xi[np.flatnonzero(lr.predict(Xi) == 0)[0]], CountingModel(lr), 1)
    q = exp.x1
    random.seed(0)
    np.random.seed(0)
    vals = [mate_fixed(exp, q, q, ["debt"], q)[1] for _ in range(400)]
    mutated = [v for v in vals if v != q[1]]
    assert len(mutated) > 20 and all(float(v).is_integer() for v in mutated)


@pytest.mark.parametrize("selection", ["ns", "nslc", "surprise", "novelty_surprise"])
def test_novelty_population_and_archive_hold_no_duplicates(setup, selection):
    """A child identical to a member (two equal parents, no mutation) is free to evaluate
    (cached) but must not enter the population again: copies would crowd out diversity."""
    X, y, spec, lr, x = setup
    m = make(setup, selection)
    m.explain(x, CountingModel(lr), spec, desired=1, budget=3000, seed=0)
    for P in (m._pop, m._arch):
        assert len(np.unique(P["enc"], axis=0)) == len(P["enc"])


def test_map_elites_keeps_valid_counterfactuals_that_change_only_ungrouped_features(setup):
    """A valid counterfactual that changes only features outside every group has no strategy
    (and no coverage cell), but the search archive must not throw it away: DiCE's GA keeps it."""
    from cfqd.methods import Dice
    X, y, spec, lr, x = setup
    only_education = DatasetSpec(name="syn2", target="y", groups=["education"], features=[
        Feature("income", FeatureType.NUMERIC, Constraint.FREE),          # ungrouped
        Feature("debt", FeatureType.NUMERIC, Constraint.FREE),            # ungrouped
        Feature("education", FeatureType.ORDINAL, Constraint.INCREASE_ONLY, "education"),
        Feature("housing", FeatureType.NOMINAL, Constraint.FREE),         # ungrouped
        Feature("age", FeatureType.NUMERIC, Constraint.IMMUTABLE),
    ]).fit_ranges(X)
    m = Dice(X, y, only_education, selection="map_elites")
    res = m.explain(x, CountingModel(lr), only_education, desired=1, budget=1500, seed=0)
    no_strategy = [c for c in res.cfs if Descriptor(only_education).strategy(x, c) == (0,)]
    assert no_strategy and (lr.predict(np.array(no_strategy)) == 1).all()


def test_dice_loss_outside_dice_matches_dice_mls_own(setup):
    """Rule C picks the 10 counterfactuals of lowest DiCE loss for EVERY method (random search
    included), so the loss must be computable without dice-ml, and equal to dice-ml's."""
    from cfqd.evaluation import DiceLoss
    X, y, spec, lr, x = setup
    m = make(setup, "genetic")
    exp = m._prepare(x, CountingModel(lr), 1)
    P = exp.cfs
    qn = exp.data_interface.normalize_data(exp.x1).astype(float)
    prox = exp.compute_proximity_loss(P, qn)
    spars = exp.compute_sparsity_loss(P)
    C = m._decode(exp, P)
    ours = DiceLoss(X, spec)
    assert np.allclose(ours.proximity(x, C), prox) and np.allclose(ours.sparsity(x, C), spars)
    assert np.allclose(ours(x, C), 0.2 * prox + 0.2 * spars)


def test_noselect_draws_parents_blindly_and_returns_every_valid_candidate(setup):
    """The selection floor: DiCE's initialization and crossover, parents drawn uniformly from the
    current population whatever their loss or novelty; it returns every valid candidate, as the
    archive control does, so the two differ only in selection."""
    X, y, spec, lr, x = setup
    ns = make(setup, "noselect").explain(x, CountingModel(lr), spec, desired=1, budget=1500, seed=0)
    ga = make(setup, "genetic_fixed").explain(x, CountingModel(lr), spec, desired=1, budget=1500, seed=0)
    assert ns.n_queries > 1400 and len(ns.cfs) > 10
    from cfqd.evaluation import DiceLoss
    loss = DiceLoss(X, spec)
    assert loss(x, ga.cfs).min() <= loss(x, ns.cfs).min()      # selection pays off on DiCE's loss


# ------------------------------------------------------------ 2x2 ablation (bugs x early stop)
@pytest.mark.parametrize("seed", [0, 3])
def test_genetic_full_with_early_stop_reproduces_dice_mls_own_ga(setup, seed):
    """genetic_full runs dice-ml's GA (its mate and its parent draw, bugs included) in our loop;
    with dice-ml's stopping rule switched on it must give exactly dice-ml's result. This is what
    licenses reading genetic_full (the same GA without the early stop) as 'dice-ml, full budget'."""
    X, y, spec, lr, x = setup
    orig = make(setup, "genetic").explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=seed)
    ours = make(setup, "genetic_full", early_stop=True).explain(x, CountingModel(lr), spec, desired=1,
                                                                budget=5000, seed=seed)
    assert len(orig.cfs) > 0 and orig.cfs.shape == ours.cfs.shape
    # same rows; dice-ml's output DataFrame rounds them at the 8th significant digit
    assert np.allclose(np.unique(orig.cfs, axis=0), np.unique(ours.cfs, axis=0), rtol=1e-6, atol=1e-6)
    assert orig.n_queries == ours.n_queries


def test_genetic_full_runs_every_generation_but_its_bugs_stall_the_search(setup):
    """Without the early stop, dice-ml's GA runs all maxiterations generations; with its bugs
    the population stagnates (children repeat already-queried rows, which are free), so it
    spends far less than the budget. The fixed GA keeps finding new rows."""
    X, y, spec, lr, x = setup
    full = make(setup, "genetic_full")
    res = full.explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=0)
    early = make(setup, "genetic_full", early_stop=True)
    early.explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=0)
    fixed = make(setup, "genetic_fixed").explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=0)
    assert full._generations == 500 > early._generations
    assert 0 < len(res.cfs) <= 10
    assert res.n_queries < fixed.n_queries


def test_ablation_variants_are_registered_with_their_stopping_rule(setup):
    from cfqd.experiment import REGISTRY, build_method
    import types
    X, y, spec, lr, x = setup
    ds = types.SimpleNamespace(X_train=X, y_train=y, spec=spec)
    full = build_method("dice_genetic_full", {}, ds, {})
    early = build_method("dice_genetic_fixed_early", {}, ds, {})
    assert (full.selection, full.early_stop) == ("genetic_full", False)
    assert (early.selection, early.early_stop) == ("genetic_fixed", True)
    res = early.explain(x, CountingModel(lr), spec, desired=1, budget=5000, seed=0)
    assert res.n_queries < 2500 and len(res.cfs) > 0          # stops early, like dice-ml
