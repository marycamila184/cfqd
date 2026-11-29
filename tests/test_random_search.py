"""Random search: the sanity baseline with no selection at all."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from cfqd import CountingModel
from cfqd.metrics import constraint_violations
from test_building_blocks import setup  # noqa: F401  (shared fixture)


def test_random_search_samples_neighbors_for_the_whole_budget_and_returns_every_valid(setup):
    from cfqd.methods import RandomSearch
    X, spec, lr, x = setup
    m = RandomSearch()
    cm = CountingModel(lr)
    res = m.explain(x, cm, spec, desired=1, budget=600, seed=0)
    assert res.n_queries == 600                                 # the whole budget, no more
    assert len(res.cfs) > 0 and (lr.predict(res.cfs) == 1).all()  # only valid ones
    changes = (np.abs(res.cfs - x) > 1e-9).sum(axis=1)
    assert changes.min() >= 1 and changes.max() <= 3             # the initial population's rule
    assert sum(constraint_violations(x, c, spec) for c in res.cfs) == 0
    assert len(np.unique(res.cfs, axis=0)) == len(res.cfs)


def test_random_search_is_deterministic_and_registered(setup):
    from cfqd.experiment import REGISTRY
    from cfqd.methods import RandomSearch
    X, spec, lr, x = setup
    a = RandomSearch().explain(x, CountingModel(lr), spec, desired=1, budget=400, seed=3)
    b = RandomSearch().explain(x, CountingModel(lr), spec, desired=1, budget=400, seed=3)
    assert np.array_equal(a.cfs, b.cfs)
    assert "random" in REGISTRY


def test_random_search_keeps_integer_valued_features_integer(setup):
    """Ages and counts stay integer, as in every DiCE variant: the schema marks a numeric
    feature integer when all its data are, and repair rounds it."""
    from cfqd import Constraint, DatasetSpec, Feature, FeatureType
    from cfqd.methods import RandomSearch
    X, spec, lr, x = setup
    Xi = X.copy()
    Xi[:, 1] = np.round(Xi[:, 1])                       # debt: integer-valued
    spec_i = DatasetSpec(name="syn_i", target="y", groups=spec.groups,
                         features=[Feature(f.name, f.ftype, f.constraint, f.group) for f in spec.features]
                         ).fit_ranges(Xi)
    assert spec_i.features[1].integer and not spec_i.features[0].integer
    xi = Xi[np.flatnonzero(lr.predict(Xi) == 0)[0]]
    res = RandomSearch().explain(xi, CountingModel(lr), spec_i, desired=1, budget=600, seed=0)
    assert len(res.cfs) and all(float(v).is_integer() for v in res.cfs[:, 1])
