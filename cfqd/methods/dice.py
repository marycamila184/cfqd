"""DiCE's genetic search (Mothilal et al. 2020; ``dice-ml`` 0.12) and its QD replacements.

Every variant runs inside dice-ml: the same KD-tree initialization (nearest training points
of the desired class), the same loss (hinge y-loss + 0.2 proximity + 0.2 sparsity), the same
crossover (``mate``) and the same population size (10 x total_CFs). Only the SELECTION of the
parents, and what is kept and returned, changes:

  genetic           dice-ml as it is (its own find_counterfactuals, both bugs included)
  genetic_full      dice-ml's GA, bugs included, run in our loop so that it can search until
                    the budget (with early_stop=True it reproduces ``genetic`` exactly, tested)
  genetic_fixed     the same GA with two bugs fixed:
                      - continuous mutation drew uniform(low, low), i.e. always the minimum
                        (open upstream PR #472);
                      - parents were drawn from the "first half" of a population that
                        np.unique had re-sorted lexicographically, not from the fitter half
  archive           genetic_fixed + memory: returns every valid candidate it evaluated
                    (the control for "QD wins only because it keeps its history")
  noselect          no selection at all: parents drawn uniformly from the current population,
                    whatever their loss or novelty; returns every valid candidate, like
                    archive (the floor: what DiCE's initialization and crossover give alone)
  map_elites        MAP-Elites on the strategy x effort grid; quality = -DiCE loss
  ns                novelty search on the continuous behavior vector
  nslc              novelty + local competition (on -DiCE loss), NSGA-II ranking
  surprise          surprise search; novelty_surprise = 0.5 novelty + 0.5 surprise

The QD variants use genetic_fixed's mutation. Validity is a constraint for them, as in
MAP-Elites: only valid candidates (DiCE's y-loss = 0) enter the archive / population; until
one exists, parents come from the fitter half by DiCE's loss.

Stopping: dice-ml's own GA (``genetic``) stops once its best loss is stable for 5 generations,
after a few hundred queries out of 10,000. Every other variant, the fixed GA and the archive
control included, searches until the budget or dice-ml's limit of ``maxiterations`` (500)
generations, so the comparison is at equal effort (``early_stop=True`` restores dice-ml's rule).
The 2 x 2 ablation separates the two changes: bugs (genetic / genetic_full) vs fixed
(genetic_fixed with early_stop=True / genetic_fixed), each with and without the early stop.

Adapter rules shared by every variant (kept from the earlier DiCE baseline):
- every model query goes through CountingModel; a row already queried in this explain() is
  not charged again (DiCE re-predicts its elites every generation);
- the KD-tree's predictions of the training set are free (the labels of the training data
  are treated as known; counting them would charge N_train queries per instance);
- the KD initialization is the capped one of ``_kd_init_fill`` (dice-ml's own fallback could
  burn the whole budget predicting one random row at a time);
- post-hoc sparsity is off: the comparison is about the search;
- if the budget runs out, a variant returns what it holds at that moment.
"""
from __future__ import annotations

import os
import random
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ..descriptor import Descriptor
from ..schema import Constraint, FeatureType
from ._utils import empty, instance_bounds
from .base import CFResult, CounterfactualMethod
from .selection import (_pairwise, kmeans, local_competition, minmax_scale, novelty_scores,
                        pareto_select, predict_centroids)

os.environ.setdefault("TQDM_DISABLE", "1")  # dice-ml wraps every call in a tqdm bar
OUTCOME = "__favorable__"
SELECTIONS = ("genetic", "genetic_full", "genetic_fixed", "archive", "noselect", "map_elites", "ns", "nslc",
              "surprise", "novelty_surprise")
GA_SELECTIONS = ("genetic_full", "genetic_fixed", "archive")
NOVELTY_SELECTIONS = ("ns", "nslc", "surprise", "novelty_surprise")


class _Done(Exception):
    """Raised by our search loop to leave dice-ml once the search is over."""


class _Prepared(Exception):
    """Raised to stop dice-ml right after its set-up (tests inspect the explainer)."""


class _Proxy:
    """sklearn-like model handed to dice-ml; forwards to the current CountingModel and
    charges each distinct row once per explain() call."""

    def __init__(self, names: list[str]):
        self.names = names
        self.counting = None
        self.free = False
        self.cache: dict[bytes, np.ndarray] = {}

    def _array(self, df: pd.DataFrame) -> np.ndarray:
        return np.ascontiguousarray(df[self.names].astype(float).to_numpy())

    def predict_proba(self, df):
        X = self._array(df)
        if self.free:
            return self.counting.predict_proba_uncounted(X)
        keys = [r.tobytes() for r in X]
        new, pending = [], set()
        for i, k in enumerate(keys):
            if k not in self.cache and k not in pending:
                pending.add(k)
                new.append(i)
        if new:
            for i, p in zip(new, self.counting.predict_proba(X[new])):
                self.cache[keys[i]] = p
        return np.array([self.cache[k] for k in keys])

    def predict(self, df):
        return self.predict_proba(df).argmax(axis=1)

    @contextmanager
    def uncounted(self):
        self.free = True
        try:
            yield
        finally:
            self.free = False


# ============================================================ the two fixes
def _precisions(exp) -> list:
    """Decimal precision of every feature, as dice-ml's random init uses it (cached: dice-ml
    recomputes it from the training data at every call)."""
    if getattr(exp, "_cfqd_precisions", None) is None:
        exp._cfqd_precisions = exp.data_interface.get_decimal_precisions()
    return exp._cfqd_precisions


def mate_fixed(exp, k1, k2, features_to_vary, query_instance):
    """dice-ml 0.12's ``mate`` with the continuous mutation drawing over [low, high], rounded
    to the feature's decimal precision as dice-ml's own random init does (integer features
    stay integer)."""
    one = np.zeros(exp.data_interface.number_of_features)
    cont = exp.data_interface.continuous_feature_names
    prec = _precisions(exp)
    for j in range(exp.data_interface.number_of_features):
        name = exp.data_interface.feature_names[j]
        prob = random.random()
        if prob < 0.40:
            one[j] = k1[j]
        elif prob < 0.80:
            one[j] = k2[j]
        elif name in features_to_vary:
            if name in cont:
                one[j] = np.round(np.random.uniform(exp.feature_range[name][0],
                                                    exp.feature_range[name][1]), prec[j])
            else:
                one[j] = np.random.choice(exp.feature_range[name])
        else:
            one[j] = query_instance[j]
    return one


def next_generation(ranked: np.ndarray, n_elite: int, size: int, mate) -> np.ndarray:
    """DiCE's generation step with the parent fix: the n_elite best are kept and the rest
    are children of parents drawn from the fitter half. ``ranked`` is sorted by loss."""
    elites = ranked[:n_elite]
    half = ranked[: max(len(ranked) // 2, 1)]
    kids = [mate(half[np.random.randint(len(half))], half[np.random.randint(len(half))])
            for _ in range(size - n_elite)]
    return np.vstack([elites, np.array(kids).reshape(-1, ranked.shape[1])]) if kids else elites


def next_generation_original(pop: np.ndarray, ranked: np.ndarray, n_elite: int, size: int, mate):
    """dice-ml 0.12's generation step, bug included: the elites are the n_elite best, but the
    parents are drawn with ``random.randrange`` from the first half of ``pop``, the population
    as np.unique sorted it (lexicographically), not by loss. Same draws, in the same order, as
    dice-ml's find_counterfactuals."""
    elites = ranked[:n_elite]
    half = int(len(pop) / 2)
    kids = []
    for _ in range(size - n_elite):
        i, j = random.randrange(half), random.randrange(half)
        kids.append(mate(pop[i], pop[j]))
    return np.vstack([elites, np.array(kids).reshape(-1, ranked.shape[1])]) if kids else elites


# ======================================================== speed only
def fast_label_decode(exp, labelled_input):
    """Vectorized ``DiceGenetic.label_decode``: same DataFrame (values and dtypes), but one
    lookup per column instead of one LabelEncoder call per value (that loop was 95% of
    DiCE's run time). Changes no result: tests/test_dice.py checks it against dice-ml's."""
    di = exp.data_interface
    P = np.asarray(labelled_input)
    P = P.reshape(1, -1) if P.ndim == 1 else P
    cats = set(di.categorical_feature_names)
    cols = {}
    for i, name in enumerate(di.feature_names):
        if name in cats:
            classes = exp.labelencoder[name].classes_
            codes = P[:, i].astype(np.int32)
            if len(codes) and (codes.min() < 0 or codes.max() >= len(classes)):
                raise ValueError(f"y contains previously unseen labels: {name}")
            cols[name] = classes[codes].astype(object)
        else:
            cols[name] = P[:, i]
    return pd.DataFrame(cols, columns=di.feature_names)


# ===================================================== capped KD initialization
def _kd_init_fill(exp, budget_left):
    """Replacement for dice-ml 0.12 ``DiceGenetic.do_KD_init`` (same rules per row).

    dice-ml retrieves population_size * total_CFs nearest neighbours of the desired class,
    builds the population from the FIRST population_size only and, when those collapse into
    duplicates (non-varying features are set to the query's values), fills the gap with
    ``do_random_init``: uniform draws predicted ONE ROW AT A TIME until enough are VALID, with
    no limit (on COMPAS a uniform draw is valid with probability 0.035%, and DiCE burned the
    whole budget in that loop). Here, in order: (1) the first population_size neighbours,
    exactly as dice-ml; (2) dice-ml's random draws, capped at a fifth of the remaining budget;
    (3) the remaining retrieved neighbours. dice-ml's uncapped random init is kept only if
    fewer than two candidates exist.
    """
    def do_KD_init(features_to_vary, query_instance, cfs, desired_class, desired_range):
        cfs = exp.label_encode(cfs).reset_index(drop=True)
        names = exp.data_interface.feature_names
        cont = set(exp.data_interface.continuous_feature_names)
        fr = exp.feature_range
        size = exp.population_size

        def project(kx):
            one = np.zeros(exp.data_interface.number_of_features)
            for jx, feature in enumerate(names):
                v, q = cfs.iat[kx, jx], query_instance[jx]
                if feature not in features_to_vary:
                    one[jx] = q
                elif feature in cont:
                    lo, hi = fr[feature][0], fr[feature][1]
                    one[jx] = v if lo <= v <= hi else (q if lo <= q <= hi else np.random.uniform(lo, hi))
                else:
                    one[jx] = v if v in fr[feature] else (q if q in fr[feature]
                                                          else np.random.choice(fr[feature]))
            return one

        rows, seen = [], set()

        def add(one):
            key = tuple(one)
            if key not in seen:
                seen.add(key)
                rows.append(one)

        for kx in range(min(size, len(cfs))):          # (1) dice-ml's own block
            add(project(kx))
        missing = size - len(rows)
        if missing > 0:                                # (2) capped random draws
            rem = budget_left()
            cap = 10 * missing if rem is None else min(10 * missing, max(rem // 5, 0))
            for one in _random_valid(exp, missing, cap, features_to_vary, query_instance):
                add(one)
        kx = size
        while len(rows) < size and kx < len(cfs):     # (3) the other neighbours
            add(project(kx))
            kx += 1
        if len(rows) < 2:                              # dice-ml's original fallback
            for one in exp.do_random_init(size - len(rows), features_to_vary, query_instance,
                                          desired_class, desired_range):
                add(one)
        exp.cfs = np.array(rows)
    return do_KD_init


def _random_valid(exp, n: int, cap: int, features_to_vary, query_instance) -> list:
    """Up to n valid uniform draws, trying at most ``cap`` single-row queries."""
    precisions = exp.data_interface.get_decimal_precisions()
    cont = exp.data_interface.continuous_feature_names
    out = []
    for _ in range(int(cap)):
        if len(out) >= n:
            break
        one = np.zeros(exp.data_interface.number_of_features)
        for jx, feature in enumerate(exp.data_interface.feature_names):
            if feature in features_to_vary:
                if feature in cont:
                    one[jx] = np.round(np.random.uniform(exp.feature_range[feature][0],
                                                         exp.feature_range[feature][1]), precisions[jx])
                else:
                    one[jx] = np.random.choice(exp.feature_range[feature])
            else:
                one[jx] = query_instance[jx]
        if exp.is_cf_valid(exp.predict_fn_scores(one)):
            out.append(one)
    return out


# ================================================================== method
class Dice(CounterfactualMethod):
    def __init__(self, X_train: np.ndarray, y_train: np.ndarray, spec, selection: str = "genetic",
                 total_cfs: int = 10, effort_edges: list[float] | None = None, k: int = 15,
                 n_add: int = 1, n_clusters: int = 10, n_nearest: int = 1, maxiterations: int = 500,
                 early_stop: bool = False, **gen_kwargs):
        if selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, not {selection!r}")
        self.selection = selection
        self.name = f"dice_{selection}"
        self.total_cfs = total_cfs
        self.effort_edges = effort_edges
        self.k, self.n_add = k, n_add
        self.n_clusters, self.n_nearest = n_clusters, n_nearest
        self.lam = {"surprise": 0.0, "novelty_surprise": 0.5}.get(selection)
        self.maxiterations = maxiterations
        self.early_stop = early_stop
        self.gen_kwargs = gen_kwargs
        self._spec = spec
        self._cat = [f.name for f in spec.features if f.ftype != FeatureType.NUMERIC]
        self._num = [f.name for f in spec.features if f.ftype == FeatureType.NUMERIC]
        self._int_num = [f.name for j, f in enumerate(spec.features)
                         if f.ftype == FeatureType.NUMERIC and np.all(np.mod(X_train[:, j], 1) == 0)]
        self._train_df = self._frame(X_train)
        self._train_df[OUTCOME] = np.asarray(y_train).astype(int)
        self._exp = None
        self._proxy = _Proxy(spec.names)
        self._desc = Descriptor(spec, effort_edges)

    # ------------------------------------------------------------ frames
    def _frame(self, X: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(np.atleast_2d(X), columns=self._spec.names)
        for c in self._cat:
            df[c] = df[c].round().astype(int).astype(str)
        for c in self._int_num:
            df[c] = df[c].round().astype(np.int64)
        return df

    def _decode(self, exp, P: np.ndarray) -> np.ndarray:
        """dice-ml's label-encoded rows -> our float representation."""
        P = np.atleast_2d(P)
        if len(P) == 0:
            return empty(self._spec)
        return exp.label_decode(P)[self._spec.names].astype(float).to_numpy()

    def _explainer(self):
        if self._exp is None:
            import dice_ml
            import dice_ml.explainer_interfaces.explainer_base as eb
            eb.tqdm = lambda it, *a, **k: it  # silence the per-call progress bar
            data = dice_ml.Data(dataframe=self._train_df, continuous_features=self._num,
                                outcome_name=OUTCOME)
            m = dice_ml.Model(model=self._proxy, backend="sklearn", model_type="classifier")
            exp = dice_ml.Dice(data, m, method="genetic")
            orig_kd = exp.build_KD_tree

            def kd_tree_uncounted(*a, **k):
                with self._proxy.uncounted():
                    return orig_kd(*a, **k)
            exp.build_KD_tree = kd_tree_uncounted
            exp.do_KD_init = _kd_init_fill(exp, lambda: self._proxy.counting.remaining)
            exp.label_decode = lambda P: fast_label_decode(exp, P)   # speed only
            orig_scores = exp.predict_fn_scores

            def scores_spy(inp):
                # remember the last population dice-ml evaluated (already paid for), so
                # that a budget cut of the original GA does not throw it away
                out = orig_scores(inp)
                arr = np.asarray(inp)
                if arr.ndim == 2 and len(arr) > 1:
                    self._last_scores = (arr.copy(), np.asarray(out).copy())
                return out
            exp.predict_fn_scores = scores_spy
            self._orig_find = exp.find_counterfactuals
            self._exp = exp
        return self._exp

    # ------------------------------------------------------------ set-up
    def _kwargs(self, x, spec, desired, model):
        lo, hi, frozen = instance_bounds(x, spec)
        to_vary, permitted = [], {}
        for j, f in enumerate(spec.features):
            if frozen[j] or hi[j] < lo[j]:
                continue
            to_vary.append(f.name)
            if f.ftype == FeatureType.NUMERIC:
                if f.name in self._int_num:
                    permitted[f.name] = [int(np.ceil(lo[j])), int(np.floor(hi[j]))]
                else:
                    permitted[f.name] = [float(lo[j]), float(hi[j])]
            else:
                seen = sorted(int(v) for v in self._train_df[f.name].unique())
                if f.constraint == Constraint.INCREASE_ONLY:
                    seen = [v for v in seen if v >= x[j]]
                permitted[f.name] = [str(v) for v in seen]
        kw = dict(total_CFs=self.total_cfs, desired_class=int(desired), features_to_vary=to_vary,
                  permitted_range=permitted, verbose=False, posthoc_sparsity_param=None,
                  maxiterations=self.maxiterations)
        kw.update(self.gen_kwargs)
        return to_vary, kw

    def _start(self, x, model, desired, seed: int):
        exp = self._explainer()
        self._proxy.counting = model
        self._proxy.cache = {}
        self._x, self._desired, self._model = x, int(desired), model
        self._last_scores = None
        self._reset_state()
        random.seed(seed)
        np.random.seed(seed)
        self._rng = np.random.default_rng(seed)
        return exp

    def _prepare(self, x, model, desired):
        """Run dice-ml's set-up only and return the configured explainer (for tests)."""
        exp = self._start(x, model, desired, 0)

        def stop(*a, **k):
            raise _Prepared
        exp.find_counterfactuals = stop
        _, kw = self._kwargs(x, self._spec, desired, model)
        try:
            exp.generate_counterfactuals(self._frame(x[None]), **kw)
        except _Prepared:
            pass
        finally:
            exp.find_counterfactuals = self._orig_find
        return exp

    # ------------------------------------------------------------ search
    def _search(self, x, model, spec, desired, rng) -> CFResult:
        from raiutils.exceptions import UserConfigValidationException
        exp = self._start(x, model, desired, int(rng.integers(2**31)))
        to_vary, kw = self._kwargs(x, spec, desired, model)
        if not to_vary:
            return CFResult(self.name, empty(spec), 0, 0.0)
        exp.find_counterfactuals = (self._orig_find if self.selection == "genetic"
                                    else self._loop)
        try:
            out = exp.generate_counterfactuals(self._frame(x[None]), **kw)
        except _Done:
            return self._result()
        except UserConfigValidationException:  # "No counterfactuals found"
            return CFResult(self.name, empty(spec), 0, 0.0)
        ex = out.cf_examples_list[0]
        df = ex.final_cfs_df
        if df is None or len(df) == 0:
            return CFResult(self.name, empty(spec), 0, 0.0)
        cfs = df[spec.names].astype(float).to_numpy()
        return CFResult(self.name, cfs, 0, 0.0, found_at=[model.n_queries] * len(cfs))

    def _on_budget_exceeded(self) -> CFResult:
        if self.selection != "genetic":
            return self._result()
        # the original GA: valid members of the last evaluated population, best DiCE loss first
        if self._last_scores is None or self._exp is None:
            return CFResult(self.name, empty(self._spec), 0, 0.0)
        pop, scores = self._last_scores
        valid = np.asarray(scores).argmax(axis=1) == self._desired
        if not valid.any():
            return CFResult(self.name, empty(self._spec), 0, 0.0)
        loss = self._local_loss(pop, scores)
        idx = np.flatnonzero(valid)[np.argsort(loss[valid], kind="stable")][: self.total_cfs]
        cfs = self._decode(self._exp, pop[idx])
        return CFResult(self.name, cfs, 0, 0.0, found_at=[self._model.n_queries] * len(cfs),
                        extra={"anytime_fallback": True})

    def _local_loss(self, pop, scores):
        """DiCE's loss from already-paid scores (no query)."""
        exp = self._exp
        s = np.asarray(scores)
        others = np.delete(s, self._desired, axis=1).max(axis=1)
        yloss = np.maximum(0, others - s[:, self._desired])
        prox = exp.compute_proximity_loss(pop, exp.query_instance_normalized) if exp.proximity_weight > 0 else 0
        spar = exp.compute_sparsity_loss(pop) if exp.sparsity_weight > 0 else 0
        return yloss + exp.proximity_weight * prox + exp.sparsity_weight * spar

    # ------------------------------------------------------------ state
    def _reset_state(self):
        self._generations = 0                     # generations evaluated by _loop
        self._ranked = None                       # last evaluated population, by loss
        self._ranked_valid = None
        self._seen: dict[bytes, tuple[np.ndarray, int]] = {}   # archive control
        self._cells: dict[tuple, tuple] = {}      # MAP-Elites: key -> (enc, dec, fit, found)
        g = self._desc.g
        self._pop = self._empty_pool(2 * g + 1)   # novelty family: population and archive
        self._arch = self._empty_pool(2 * g + 1)
        self._c1 = self._c2 = None                # surprise: centroids at t-1 and t-2

    def _empty_pool(self, bd):
        d = self._spec.d
        return dict(enc=np.empty((0, d)), dec=np.empty((0, d)), B=np.empty((0, bd)),
                    fit=np.empty(0), found=np.empty(0, dtype=int))

    @staticmethod
    def _take(P, idx):
        idx = np.asarray(idx, dtype=int)
        return {k: v[idx] for k, v in P.items()}

    @staticmethod
    def _concat(P, Q):
        return {k: (np.vstack([P[k], Q[k]]) if P[k].ndim == 2 else np.concatenate([P[k], Q[k]]))
                for k in P}

    # ------------------------------------------------------------ our loop
    def _loop(self, query_instance, desired_range, desired_class, features_to_vary, maxiterations,
              thresh, verbose):
        """dice-ml's find_counterfactuals with a pluggable selection (every variant but
        'genetic'). Evaluation, loss and crossover are dice-ml's own."""
        exp = self._exp
        exp.query_instance_normalized = exp.data_interface.normalize_data(exp.x1).astype("float")
        n_elite, size = exp.total_CFs, exp.population_size

        original = self.selection == "genetic_full"

        def mate(a, b):
            if original:
                return exp.mate(a, b, features_to_vary, query_instance)   # dice-ml's, bug included
            return mate_fixed(exp, a, b, features_to_vary, query_instance)
        pop = exp.cfs.copy()
        prev_best, stop_cnt = -np.inf, 0
        for _ in range(maxiterations):
            pop = np.unique(pop, axis=0)
            loss = exp.compute_loss(pop, desired_range, desired_class)[:, 1]   # queries
            valid = np.asarray(exp.yloss) <= 0
            # dice-ml sorts with numpy's default kind; genetic_full keeps it so ties break the same way
            order = np.argsort(loss) if original else np.argsort(loss, kind="stable")
            ranked, rvalid = pop[order], valid[order]
            self._ranked, self._ranked_valid = ranked, rvalid
            self._generations += 1
            found = self._model.n_queries
            if self.selection in GA_SELECTIONS:
                if self.selection == "archive":
                    for c in self._decode(exp, ranked[rvalid]):
                        self._seen.setdefault(c.tobytes(), (c, found))
                best = loss[order[0]]
                elites_ok = bool(rvalid[:n_elite].all())
                stop_cnt = stop_cnt + 1 if (abs(prev_best - best) <= thresh and elites_ok) else 0
                prev_best = best
                if self.early_stop and stop_cnt >= 5:
                    break
                pop = (next_generation_original(pop, ranked, n_elite, size, mate) if original
                       else next_generation(ranked, n_elite, size, mate))
                continue
            parents = self._observe(exp, ranked, loss[order], rvalid, found)
            if len(parents) == 0:                      # nothing valid yet: DiCE's fitter half
                parents = ranked[: max(len(ranked) // 2, 1)]
            pop = np.array([mate(parents[np.random.randint(len(parents))],
                                 parents[np.random.randint(len(parents))]) for _ in range(size)])
        raise _Done

    def _observe(self, exp, ranked, loss, valid, found) -> np.ndarray:
        """Update the QD structure with the valid candidates; return the parent pool."""
        enc = ranked[valid]
        dec = self._decode(exp, enc)
        fit = -loss[valid]
        x = self._x
        if self.selection == "noselect":
            for c in dec:
                self._seen.setdefault(c.tobytes(), (c, found))
            return ranked                     # every member, valid or not, whatever its loss
        if self.selection == "map_elites":
            # a valid counterfactual that changes only ungrouped features has the all-zero
            # strategy: it gets cells of its own here (DiCE's GA keeps such counterfactuals too),
            # while the coverage metric ignores them (no group changed = no strategy)
            for e, c, f in zip(enc, dec, fit):
                strat, eff = self._desc.cell(x, c)
                cur = self._cells.get((strat, eff))
                if cur is None or f > cur[2]:
                    self._cells[(strat, eff)] = (e, c, f, found)
            return np.array([v[0] for v in self._cells.values()]).reshape(-1, ranked.shape[1])
        # a child identical to a population member is free (cached) but is not new: drop it,
        # or copies crowd out diversity
        in_pop = {r.tobytes() for r in self._pop["enc"]}
        fresh = np.array([r.tobytes() not in in_pop for r in enc], dtype=bool)
        enc, dec, fit = enc[fresh], dec[fresh], fit[fresh]
        g = self._desc.g
        B = np.array([self._desc.vector(x, c) for c in dec]).reshape(len(dec), 2 * g + 1)
        new = dict(enc=enc, dec=dec, B=B, fit=fit, found=np.full(len(enc), found, dtype=int))
        Q = self._concat(self._pop, new)
        if len(Q["enc"]) == 0:
            return Q["enc"]
        nov = novelty_scores(Q["B"], self._arch["B"], self.k)
        if len(enc) and self.n_add > 0:
            in_arch = {r.tobytes() for r in self._arch["enc"]}
            cand = np.flatnonzero([r.tobytes() not in in_arch for r in enc])
            nov_new = nov[len(self._pop["enc"]):][cand]
            top = cand[np.argsort(-nov_new, kind="stable")[: self.n_add]]
            self._arch = self._concat(self._arch, self._take(new, top))
        mu = exp.population_size // 2
        self._pop = self._take(Q, self._select(Q, nov, mu))
        return self._pop["enc"]

    def _select(self, Q, nov, mu) -> np.ndarray:
        if self.selection == "ns":
            return np.argsort(-nov, kind="stable")[:mu]
        if self.selection == "nslc":
            lc = local_competition(Q["B"], Q["fit"], self._arch["B"], self._arch["fit"], self.k)
            return pareto_select(np.column_stack([nov, lc]), mu)
        pred = predict_centroids(self._c1, self._c2)                      # surprise family
        if pred is None:
            score = nov
        else:
            sur = np.sort(_pairwise(Q["B"], pred), axis=1)[:, : self.n_nearest].mean(axis=1)
            score = self.lam * minmax_scale(nov) + (1 - self.lam) * minmax_scale(sur)
        sel = np.argsort(-score, kind="stable")[:mu]
        c = kmeans(Q["B"][sel], self.n_clusters, self._rng, init=self._c1)
        self._c2, self._c1 = self._c1, c
        return sel

    # ------------------------------------------------------------ output
    def _result(self) -> CFResult:
        spec, n = self._spec, self._model.n_queries
        if self.selection in ("genetic_full", "genetic_fixed"):
            if self._ranked is None:
                return CFResult(self.name, empty(spec), 0, 0.0)
            top = self._ranked[: self.total_cfs][self._ranked_valid[: self.total_cfs]]
            cfs = self._decode(self._exp, top)
            return CFResult(self.name, cfs, 0, 0.0, found_at=[n] * len(cfs))
        if self.selection in ("archive", "noselect"):
            rows = list(self._seen.values())
            cfs = np.array([c for c, _ in rows]).reshape(-1, spec.d)
            return CFResult(self.name, cfs, 0, 0.0, found_at=[q for _, q in rows])
        if self.selection == "map_elites":
            vals = list(self._cells.values())
            cfs = np.array([v[1] for v in vals]).reshape(-1, spec.d)
            return CFResult(self.name, cfs, 0, 0.0, found_at=[int(v[3]) for v in vals])
        both = self._concat(self._arch, self._pop)
        _, first = np.unique(both["dec"], axis=0, return_index=True)
        keep = np.sort(first)
        return CFResult(self.name, both["dec"][keep], 0, 0.0,
                        found_at=[int(v) for v in both["found"][keep]])
