"""QD methods (T8, T10): shared operators, MAP-Elites, NS, NSLC, surprise and novelty + surprise."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from cfqd import Constraint, CountingModel, DatasetSpec, Descriptor, Feature, FeatureType, GridArchive
from cfqd import datasets as D
from cfqd import models as M
from cfqd.experiment import REGISTRY, RunKey, build_method, run_config
from cfqd.methods import GeneticSearch, GeneticSharing, MapElites, MocShared, NSLC, NoveltySearch, SurpriseSearch
from cfqd.methods.genetic import shared_fitness
from cfqd.methods._qd import kmeans, novelty_scores, pareto_select
from cfqd.methods.novelty import local_competition
from cfqd.methods.surprise import predict_centroids
from cfqd.metrics import constraint_violations, guidotti_distance
from cfqd.operators import crossover, mutate, random_neighbor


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


class Recorder:
    """Real model, plus a record of every row it was asked about."""

    def __init__(self, model):
        self.model, self.rows = model, []

    def predict_proba(self, X):
        self.rows.extend(map(bytes, np.asarray(X, dtype=float)))
        return self.model.predict_proba(X)


# ---------------------------------------------------------------- operators
def test_discrete_step_moves_ordinals_by_one_and_always_changes_nominals(setup):
    X, spec, lr, x = setup
    rng = np.random.default_rng(1)
    x0 = x.copy()
    x0[2] = 2.0                                   # education away from both bounds
    for _ in range(300):
        y = mutate(x0, x0, spec, rng, p_mut=1.0, discrete_step=True)
        assert y[2] in (2.0, 3.0)                 # +1, or -1 repaired back (increase-only)
        assert y[3] != x0[3]                      # a selected nominal never keeps its category
    steps = [mutate(x0, x0, spec, rng, p_mut=1.0, discrete_step=True)[2] for _ in range(300)]
    assert 3.0 in steps


def test_revert_undoes_exactly_one_change(setup):
    X, spec, lr, x = setup
    rng = np.random.default_rng(2)
    parent = x.copy()
    parent[[0, 1, 3]] = [x[0] + 5, x[1] - 3, (x[3] + 1) % 4]
    for _ in range(50):
        child = mutate(parent, x, spec, rng, p_revert=1.0)
        changed_parent = set(np.flatnonzero(parent != x))
        changed_child = set(np.flatnonzero(child != x))
        assert changed_child < changed_parent and len(changed_child) == 2
        for j in changed_child:
            assert child[j] == parent[j]


def test_revert_on_the_original_instance_still_mutates(setup):
    X, spec, lr, x = setup
    rng = np.random.default_rng(3)
    for _ in range(50):
        assert (mutate(x, x, spec, rng, p_mut=1.0, p_revert=1.0) != x).any()


# ------------------------------------------------- MAP-Elites: no regression
def _legacy_map_elites(x, cm, spec, desired, budget, seed):
    """The MAP-Elites loop of the versioned full run (results/full_rerun), verbatim."""
    from cfqd.model import BudgetExceeded
    cm.reset(budget)
    rng = np.random.default_rng(seed)
    arch = GridArchive(Descriptor(spec), x)

    def insert(batch):
        pred = cm.predict(batch)
        for c in batch[pred == desired]:
            arch.add(c, found_at=cm.n_queries)

    try:
        insert(np.array([random_neighbor(x, spec, rng, n_changes=rng.integers(1, 4))
                         for _ in range(200)]))
        while True:
            elites = arch.elites()
            if len(elites) == 0:
                batch = [random_neighbor(x, spec, rng, n_changes=rng.integers(1, spec.d))
                         for _ in range(50)]
            else:
                batch = []
                for _ in range(50):
                    a = elites[rng.integers(len(elites))]
                    if rng.random() < 0.3 and len(elites) > 1:
                        b = elites[rng.integers(len(elites))]
                        a = crossover(a, b, x, spec, rng)
                    batch.append(mutate(a, x, spec, rng))
            insert(np.array(batch))
    except BudgetExceeded:
        return arch.elites(), [e.found_at for e in arch.cells.values()]


@pytest.mark.parametrize("budget", [500, 2000])
def test_map_elites_defaults_reproduce_the_versioned_run(setup, budget):
    X, spec, lr, x = setup
    ref_cfs, ref_found = _legacy_map_elites(x, CountingModel(lr), spec, 1, budget, seed=7)
    res = MapElites().explain(x, CountingModel(lr), spec, desired=1, budget=budget, seed=7)
    assert np.array_equal(res.cfs, ref_cfs)
    assert res.found_at == ref_found


def test_last_partial_batch_is_evaluated(setup):
    X, spec, lr, x = setup
    res = MapElites(batch_size=50, n_init=200).explain(x, CountingModel(lr), spec, desired=1,
                                                         budget=530, seed=0)
    assert res.n_queries == 530


def test_skip_duplicates_never_queries_the_same_row_twice(setup):
    X, spec, lr, x = setup
    rec = Recorder(lr)
    res = MapElites(skip_duplicates=True, discrete_step=True).explain(
        x, CountingModel(rec), spec, desired=1, budget=2000, seed=0)
    assert len(rec.rows) == len(set(rec.rows)) == res.n_queries
    assert bytes(np.asarray(x, dtype=float)) not in set(rec.rows)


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


def test_local_competition_counts_worse_neighbours():
    B = np.array([[0.0], [0.1], [0.2], [10.0]])
    fit = np.array([0.9, 0.5, 0.1, 0.2])
    lc = local_competition(B, fit, np.empty((0, 1)), np.empty(0), k=2)
    assert lc[0] == 2 and lc[2] == 0


def test_kmeans_is_deterministic_and_recovers_two_blobs():
    rng = np.random.default_rng(0)
    B = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    c1 = kmeans(B, 2, np.random.default_rng(1))
    c2 = kmeans(B, 2, np.random.default_rng(1))
    assert np.array_equal(c1, c2)
    assert sorted(np.round(c1[:, 0])) == [0.0, 5.0]


def test_predict_centroids_extrapolates_linearly():
    prev2 = np.array([[0.0, 0.0], [1.0, 1.0]])
    prev1 = np.array([[1.0, 0.0], [1.0, 2.0]])
    assert np.allclose(predict_centroids(prev1, prev2), [[2.0, 0.0], [1.0, 3.0]])
    assert predict_centroids(prev1, None) is None


# -------------------------------------------------------- the methods proper
QD_METHODS = [
    lambda: NoveltySearch(),
    lambda: NSLC(),
    lambda: SurpriseSearch(lam=0.0),
    lambda: SurpriseSearch(lam=0.5),
]


@pytest.mark.parametrize("make", QD_METHODS)
def test_qd_method_returns_valid_feasible_counterfactuals_within_budget(setup, make):
    X, spec, lr, x = setup
    cm = CountingModel(lr)
    res = make().explain(x, cm, spec, desired=1, budget=2000, seed=0)
    assert res.n_queries == 2000
    assert res.cfs.ndim == 2 and res.cfs.shape[1] == spec.d and len(res.cfs) > 0
    assert (cm.predict_uncounted(res.cfs) == 1).all()            # validity is a constraint
    assert all(constraint_violations(x, c, spec) == 0 for c in res.cfs)
    assert len({bytes(c) for c in res.cfs}) == len(res.cfs)       # no duplicates
    assert len(res.found_at) == len(res.cfs) and max(res.found_at) <= 2000


@pytest.mark.parametrize("make", QD_METHODS + [lambda: MapElites()])
def test_qd_method_survives_batches_with_nothing_valid(setup, make):
    """Hard instances: whole batches with no valid candidate (seen on German Credit)."""
    X, spec, lr, x = setup

    class NeverFavorable:
        def predict_proba(self, X):
            return np.tile([1.0, 0.0], (len(X), 1))

    res = make().explain(x, CountingModel(NeverFavorable()), spec, desired=1, budget=600, seed=0)
    assert res.cfs.shape == (0, spec.d) and res.n_queries == 600


@pytest.mark.parametrize("make", QD_METHODS)
def test_qd_method_is_deterministic_given_the_seed(setup, make):
    X, spec, lr, x = setup
    a = make().explain(x, CountingModel(lr), spec, desired=1, budget=1000, seed=3)
    b = make().explain(x, CountingModel(lr), spec, desired=1, budget=1000, seed=3)
    assert np.array_equal(a.cfs, b.cfs)


def test_novelty_search_grows_its_archive(setup):
    X, spec, lr, x = setup
    small = NoveltySearch().explain(x, CountingModel(lr), spec, desired=1, budget=500, seed=0)
    big = NoveltySearch().explain(x, CountingModel(lr), spec, desired=1, budget=3000, seed=0)
    assert len(big.extra["novelty_archive"]) > len(small.extra["novelty_archive"])


# ------------------------------------------------- GA: the controlled baseline
def test_ga_is_the_qd_pipeline_with_fitness_selection(setup):
    """Same init, operators, fitness, validity rule and budget as the QD methods;
    only selection differs: the mu fittest survive, and the final population is returned."""
    X, spec, lr, x = setup
    cm = CountingModel(lr)
    res = GeneticSearch(mu=50).explain(x, cm, spec, desired=1, budget=2000, seed=0)
    assert res.n_queries == 2000
    assert 0 < len(res.cfs) <= 50
    assert (cm.predict_uncounted(res.cfs) == 1).all()
    assert all(constraint_violations(x, c, spec) == 0 for c in res.cfs)
    assert len({bytes(c) for c in res.cfs}) == len(res.cfs)


def test_ga_converges_closer_than_novelty_search(setup):
    """Selection by fitness pulls the population toward x; novelty pushes it apart."""
    X, spec, lr, x = setup
    d = {}
    for name, m in (("ga", GeneticSearch()), ("ns", NoveltySearch())):
        res = m.explain(x, CountingModel(lr), spec, desired=1, budget=3000, seed=0)
        d[name] = np.mean([guidotti_distance(x, c, spec) for c in res.cfs])
    assert d["ga"] < d["ns"]


GA_FAMILY = [lambda X: GeneticSearch(), lambda X: GeneticSharing(), lambda X: MocShared(X)]


@pytest.mark.parametrize("make", GA_FAMILY)
def test_ga_family_returns_valid_feasible_counterfactuals(setup, make):
    X, spec, lr, x = setup
    cm = CountingModel(lr)
    res = make(X).explain(x, cm, spec, desired=1, budget=2000, seed=0)
    assert res.n_queries == 2000 and 0 < len(res.cfs) <= 50
    assert (cm.predict_uncounted(res.cfs) == 1).all()
    assert all(constraint_violations(x, c, spec) == 0 for c in res.cfs)
    assert len({bytes(c) for c in res.cfs}) == len(res.cfs)


@pytest.mark.parametrize("make", GA_FAMILY)
def test_ga_family_is_deterministic_given_the_seed(setup, make):
    X, spec, lr, x = setup
    a = make(X).explain(x, CountingModel(lr), spec, desired=1, budget=1000, seed=3)
    b = make(X).explain(x, CountingModel(lr), spec, desired=1, budget=1000, seed=3)
    assert np.array_equal(a.cfs, b.cfs)


def test_shared_fitness_penalizes_crowded_individuals():
    B = np.array([[0.0], [0.01], [0.02], [1.0]])
    fit = np.ones(4)
    sh = shared_fitness(B, fit, sigma=0.2)
    assert sh.argmax() == 3 and sh[3] == pytest.approx(1.0)   # alone in its niche: unshared
    assert (sh[:3] < 0.5).all()


def test_fitness_sharing_keeps_a_more_spread_population_than_the_plain_ga(setup):
    X, spec, lr, x = setup
    desc = Descriptor(spec)
    spread = {}
    for name, m in (("ga", GeneticSearch()), ("sharing", GeneticSharing())):
        res = m.explain(x, CountingModel(lr), spec, desired=1, budget=3000, seed=0)
        B = np.array([desc.vector(x, c) for c in res.cfs])
        spread[name] = np.mean(np.linalg.norm(B[:, None] - B[None], axis=-1))
    assert spread["sharing"] > spread["ga"]


def test_moc_objectives_distance_changes_and_plausibility(setup):
    X, spec, lr, x = setup
    m = MocShared(X)
    m._spec, m._x = spec, x
    F = m.objectives(np.array([x, X[0]]))
    assert F.shape == (2, 3)
    assert F[0, 0] == 0 and F[0, 1] == 0                      # x itself: no distance, no change
    assert F[1, 2] == pytest.approx(0.0, abs=1e-12)           # a training point is its own neighbour


def test_moc_returns_its_first_pareto_front(setup):
    X, spec, lr, x = setup
    m = MocShared(X)
    res = m.explain(x, CountingModel(lr), spec, desired=1, budget=2000, seed=0)
    F = m.objectives(res.cfs)
    for i in range(len(F)):                                   # nobody in the answer is dominated
        dominated = ((F <= F[i]).all(axis=1) & (F < F[i]).any(axis=1)).any()
        assert not dominated


# ------------------------------------------------------------------ batch runner
@pytest.mark.parametrize("name", ["ga", "ga_sharing", "ns", "nslc", "surprise", "novelty_surprise"])
def test_registered_for_the_batch_runner(name):
    assert name in REGISTRY and REGISTRY[name][1] is False       # no gradient needed
    m = build_method(name, {}, ds=None, exp={})
    assert m.name == name


def test_moc_registered_with_the_training_data(setup):
    X, spec, lr, x = setup

    class DS:
        X_train = X
    assert build_method("moc_shared", {}, DS, {}).name == "moc_shared"


def test_run_config_with_a_qd_method(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(M, "MODELS_DIR", tmp_path / "models")
    exp = dict(name="t", datasets=["simulation"], models=["lr"], methods={"nslc": {}}, seeds=[0],
               budgets=[500], n_instances=2, out=str(tmp_path / "results"),
               model_params={})
    run_config(RunKey("simulation", "lr", "nslc", 0), exp)
    import pandas as pd
    sm = pd.read_csv(tmp_path / "results" / "summary" / "simulation__lr__nslc__seed0.csv")
    assert len(sm) == 2 and (sm.violations == 0).all() and (sm.n_queries == 500).all()
