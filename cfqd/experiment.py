"""Batch execution: datasets x models x methods x seeds x budgets.

One CONFIGURATION = (dataset, model, method, seed). For each configuration the
same ``n_instances`` test instances (predicted unfavorable by that model) are
explained at every budget of the curve. Budgets are measured in model
queries (``CountingModel``), never in time.

Budget curves: each budget is an independent run with the SAME search seed.
Every method stops when its budget runs out and returns what it holds then.

Outputs, under the experiment's ``out`` folder (resumable: a configuration whose summary
exists is skipped)::

    runs/<dataset>__<model>__<method>__seed<k>.csv      one row per counterfactual
    summary/<dataset>__<model>__<method>__seed<k>.csv   one row per (instance, budget)
    manifest/<stem>.json, manifest.jsonl                one entry per configuration
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import datasets as D
from . import models as M
from .archive import GridArchive
from .descriptor import Descriptor
from .evaluation import (DiceLoss, Plausibility, count_diversity, revert_unneeded, select_k,
                         select_lowest, select_nearest, shuffled_descriptors)
from .metrics import constraint_violations, guidotti_distance, l0, mean_pairwise_distance
from .model import CountingModel
from .results import to_frame

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BUDGETS = [500, 1000, 2000, 5000, 10000]


# ================================================================ registry
# DiCE's and MOC's genetic search, their QD replacements (the GA's selection swapped
# for MAP-Elites or novelty search) and random search as the sanity floor.
# name -> factory(params, ds, experiment) -> CounterfactualMethod
def _dice(selection: str, **fixed):
    def make(p, ds, exp):
        from .methods import Dice
        return Dice(ds.X_train, ds.y_train, ds.spec, selection=selection,
                    **{"effort_edges": exp.get("effort_edges"), **fixed, **p})
    return make


def _random(p, ds, exp):
    from .methods import RandomSearch
    return RandomSearch(**p)


REGISTRY = {
    **{f"dice_{s}": _dice(s) for s in
       ("genetic", "genetic_fixed", "archive", "noselect", "map_elites", "ns", "nslc", "surprise",
        "novelty_surprise")},
    # 2 x 2 ablation of dice-ml's GA: bugs x early stop (dice_genetic = bugs + early stop,
    # dice_genetic_fixed = fixed + full budget)
    "dice_genetic_full": _dice("genetic_full"),
    "dice_genetic_fixed_early": _dice("genetic_fixed", early_stop=True),
    "random": _random,
}


def build_method(name: str, params: dict, ds, exp: dict):
    factory = REGISTRY[name]
    m = factory(dict(params or {}), ds, exp)
    m.name = name
    return m


# =================================================================== grid
@dataclass(frozen=True)
class RunKey:
    dataset: str
    model: str
    method: str
    seed: int

    @property
    def stem(self) -> str:
        return f"{self.dataset}__{self.model}__{self.method}__seed{self.seed}"


def load_experiment(path: str | Path) -> dict:
    exp = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    exp.setdefault("models", list(M.MODEL_KINDS))
    exp.setdefault("seeds", [0])
    exp.setdefault("budgets", DEFAULT_BUDGETS)
    exp.setdefault("n_instances", 10)
    exp.setdefault("out", "results")
    exp.setdefault("model_params", {})
    exp["methods"] = {k: (v or {}) for k, v in exp["methods"].items()}
    unknown = set(exp["methods"]) - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}; registered: {sorted(REGISTRY)}")
    return exp


def expand_grid(exp: dict) -> tuple[list[RunKey], list[tuple[RunKey, str]]]:
    """Return (runnable configurations, skipped configurations with the reason)."""
    keys, skipped = [], []
    for ds_name in exp["datasets"]:
        spec = D.spec_from_config(D.load_config(ds_name))
        no_action = not spec.mutable_mask.any()
        for model in exp["models"]:
            for method in exp["methods"]:
                for seed in exp["seeds"]:
                    k = RunKey(ds_name, model, method, int(seed))
                    if no_action:
                        skipped.append((k, "no actionable feature (strict actionability)"))
                    else:
                        keys.append(k)
    return keys, skipped


def out_dir(exp: dict) -> Path:
    p = Path(exp["out"])
    return p if p.is_absolute() else REPO / p


def is_done(key: RunKey, exp: dict) -> bool:
    o = out_dir(exp)
    return (o / "runs" / f"{key.stem}.csv").exists() and (o / "summary" / f"{key.stem}.csv").exists()


# ============================================================== instances
def select_instances(ds, cm: CountingModel, n: int, seed: int) -> np.ndarray:
    """Test rows predicted UNFAVORABLE by this model (uncounted), sampled with the seed.
    Returned as positions in ds.idx_test (stable ids: ds.idx_test[pos] = row of data.parquet)."""
    pred = cm.predict_uncounted(ds.X_test)
    pos = np.flatnonzero(pred != ds.desired)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 17]))
    if len(pos) > n:
        pos = np.sort(rng.choice(pos, size=n, replace=False))
    return pos


def search_seed(seed: int, row: int) -> int:
    return int(np.random.SeedSequence([seed, int(row)]).generate_state(1)[0])


# ================================================================ metrics
def redundancy_batch(cm: CountingModel, x: np.ndarray, cfs: np.ndarray, desired: int) -> np.ndarray:
    """Same definition as metrics.redundancy (CARLA), vectorized: ONE model call for every
    (counterfactual, changed feature) pair (returned sets can hold ~10,000 rows)."""
    cfs = np.atleast_2d(np.asarray(cfs, dtype=float))
    out = np.zeros(len(cfs), dtype=int)
    if len(cfs) == 0:
        return out
    rows, cols = np.nonzero(np.abs(cfs - x) > 1e-9)
    if len(rows) == 0:
        return out
    Y = cfs[rows].copy()
    Y[np.arange(len(rows)), cols] = x[cols]                # revert one changed feature
    ok = (cm.predict_uncounted(Y) == desired).astype(int)
    np.add.at(out, rows, ok)
    return out


K_MATCHED = (1, 5, 10)
K_CLEAN = 10   # the k at which the set metrics are also reported after revert_unneeded


def selection_rules(V, x, spec, k, loss=None) -> dict:
    """The rules that pick the same k counterfactuals from every method, by column suffix:
      ""       A: the closest to x, then farthest-point (spread out)
      "_near"  B: the k closest to x
      "_loss"  C: the k of lowest DiCE loss (DiCE's own criterion; needs ``loss``)
    A favors methods with large returned sets on diversity, B and C on proximity; a claim is
    made only if it holds under every rule."""
    rules = {"": select_k(V, x, spec, k), "_near": select_nearest(V, x, spec, k)}
    if loss is not None:
        rules["_loss"] = select_lowest(loss, k)
    return rules


def cleaned_metrics(x, Vk, cm, spec, desired, desc: Descriptor, plaus=None, dice_loss=None,
                    rule: str = "", cleaned=None) -> dict:
    """Set metrics of the k counterfactuals a rule picked, after revert_unneeded (post-hoc cleanup):
    columns <metric>_clean_at_<k><rule>. The same k before cleanup are the <metric>_at_<k><rule>
    columns, so the two compare directly. Cleanup can turn two counterfactuals into the same point
    (they shared the needed changes): n_distinct counts what is left, and diversity keeps the copies.
    ``cleaned`` = revert_unneeded(Vk) already computed (scripts/backfill_metrics.py batches it)."""
    k = K_CLEAN
    sfx = f"_clean_at_{k}{rule}"
    names = ("dist_mean", "l0_mean", "dice_loss_mean", "diversity", "count_diversity",
             "implausibility_mean", "n_strategies", "n_distinct", "redundancy_mean")
    if len(Vk) == 0:
        return {f"{m}{sfx}": np.nan for m in names}
    C = revert_unneeded(cm, x, Vk, desired, spec) if cleaned is None else cleaned
    arch = GridArchive(desc, x)
    arch.add_many(C)
    out = {
        "dist_mean": float(np.mean([guidotti_distance(x, c, spec) for c in C])),
        "l0_mean": float(np.mean([l0(x, c) for c in C])),
        "dice_loss_mean": float(dice_loss(x, C).mean()) if dice_loss is not None else np.nan,
        "diversity": mean_pairwise_distance(C, spec) if len(C) > 1 else np.nan,
        "count_diversity": count_diversity(C),
        "implausibility_mean": (float(plaus.per_cf(C)["implausibility"].mean()) if plaus is not None
                                else np.nan),
        "n_strategies": arch.n_strategies(),
        "n_distinct": len(np.unique(C, axis=0)),
        "redundancy_mean": float(redundancy_batch(cm, x, C, desired).mean()),
    }
    return {f"{m}{sfx}": v for m, v in out.items()}


def summarize(x, res, cm, spec, desired, desc: Descriptor, plaus=None,
              dice_loss=None) -> dict:
    cfs = np.asarray(res.cfs, dtype=float)
    if cfs.size == 0:
        cfs = np.empty((0, spec.d))
    valid = cm.predict_uncounted(cfs) == desired if len(cfs) else np.zeros(0, bool)
    V = cfs[valid]
    arch = GridArchive(desc, x)
    arch.add_many(V)
    dists = np.array([guidotti_distance(x, c, spec) for c in V])
    loss = dice_loss(x, V) if (dice_loss is not None and len(V)) else (np.zeros(0) if dice_loss else None)
    red = redundancy_batch(cm, x, V, desired)   # per valid counterfactual, reused by the k-subsets
    row = dict(
        n_cfs=len(cfs), n_valid=int(valid.sum()),
        validity=float(valid.mean()) if len(cfs) else np.nan,
        success=bool(valid.any()),
        coverage=arch.coverage() if desc.n_feasible_cells else np.nan,
        qd_score=arch.qd_score(), n_cells=len(arch), n_strategies=arch.n_strategies(),
        dist_mean=float(dists.mean()) if len(V) else np.nan,
        dist_min=float(dists.min()) if len(V) else np.nan,
        l0_mean=float(np.mean([l0(x, c) for c in V])) if len(V) else np.nan,
        violations=int(sum(constraint_violations(x, c, spec) for c in cfs)),
        diversity=mean_pairwise_distance(V, spec) if len(V) > 1 else np.nan,
        redundancy_mean=float(red.mean()) if len(V) else np.nan,
        dice_loss_mean=float(loss.mean()) if loss is not None and len(loss) else np.nan,
        dice_loss_min=float(loss.min()) if loss is not None and len(loss) else np.nan,
        n_queries=int(res.n_queries), seconds=float(res.seconds),
        anytime_fallback=bool(res.extra.get("anytime_fallback", False)),
    )
    # Set-level metrics at the SAME k for every method (DiCE returns its 10 elites, MAP-Elites one
    # per filled cell, the archive control and random search every valid candidate), picked by
    # each of the selection rules; a normalized QD-score; plausibility.
    nf = desc.n_feasible_cells
    row["qd_score_norm"] = row["qd_score"] / nf if nf else np.nan
    pc = plaus.per_cf(V) if (plaus is not None and len(V)) else None
    for k in K_MATCHED:
        for rule, idx in selection_rules(V, x, spec, k, loss).items():
            sfx = f"_at_{k}{rule}"
            Vk = V[idx]
            ak = GridArchive(desc, x)
            ak.add_many(Vk)
            row[f"coverage{sfx}"] = ak.coverage() if nf else np.nan
            row[f"n_cells{sfx}"] = len(ak)
            row[f"n_strategies{sfx}"] = ak.n_strategies()
            row[f"dist_mean{sfx}"] = float(dists[idx].mean()) if len(idx) else np.nan
            row[f"redundancy_mean{sfx}"] = float(red[idx].mean()) if len(idx) else np.nan
            row[f"l0_mean{sfx}"] = float(np.mean([l0(x, c) for c in Vk])) if len(idx) else np.nan
            row[f"diversity{sfx}"] = mean_pairwise_distance(Vk, spec) if len(idx) > 1 else np.nan
            row[f"count_diversity{sfx}"] = count_diversity(Vk)
            row[f"implausibility_mean{sfx}"] = float(pc["implausibility"][idx].mean()) if pc else np.nan
            row[f"lof_outlier_frac{sfx}"] = float(pc["lof_outlier"][idx].mean()) if pc else np.nan
            row[f"dice_loss_mean{sfx}"] = (float(loss[idx].mean()) if loss is not None and len(idx)
                                           else np.nan)
            if k == K_CLEAN:
                row.update(cleaned_metrics(x, Vk, cm, spec, desired, desc, plaus, dice_loss, rule))
    # Coverage with the YAML groups reassigned at random: the grouping is a subjective choice.
    covs = []
    for d in shuffled_descriptors(spec, n=5, seed=0, effort_edges=list(desc.effort_edges)):
        a = GridArchive(d, x)
        a.add_many(V)
        covs.append(a.coverage() if d.n_feasible_cells else np.nan)
    row["coverage_shuffled"] = float(np.nanmean(covs)) if covs else np.nan
    if plaus is not None:
        row.update(plaus.summary(V))
    return row


# =================================================================== runs
def code_version() -> str:
    """Hash of the package sources (the repo is not always a git checkout)."""
    h = hashlib.sha1()
    for p in sorted((REPO / "cfqd").rglob("*.py")):
        h.update(p.read_bytes())
    try:
        import subprocess
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                           text=True, timeout=5)
        if c.returncode == 0:
            return f"git:{c.stdout.strip()}|src:{h.hexdigest()[:10]}"
    except Exception:
        pass
    return f"src:{h.hexdigest()[:10]}"


def library_versions() -> dict:
    """Versions a run depends on beyond Python and torch: the cached models are pickles tied
    to the scikit-learn that trained them, and DiCE's search depends on dice-ml, numpy and pandas."""
    from importlib.metadata import version
    return {k: version(dist) for k, dist in
            (("sklearn", "scikit-learn"), ("numpy", "numpy"), ("pandas", "pandas"), ("dice_ml", "dice-ml"))}


def run_config(key: RunKey, exp: dict, verbose: bool = False) -> dict:
    """Run one configuration over all instances and budgets; write its files.
    Single-threaded: run_grid parallelizes across configurations, and native pools
    (OpenBLAS, the OpenMP of sklearn's neighbor searches) default to one thread per core,
    which with --jobs 22 oversubscribed the machine ~20x (main run, 28/11)."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _run_config(key, exp, verbose)


def _run_config(key: RunKey, exp: dict, verbose: bool = False) -> dict:
    t0 = time.perf_counter()
    import torch
    torch.set_num_threads(1)
    ds = D.load_dataset(key.dataset, seed=key.seed)
    model = M.get_model(ds, key.model, exp["model_params"].get(key.model))
    cm = CountingModel(model)
    method = build_method(key.method, exp["methods"][key.method], ds, exp)
    desc = Descriptor(ds.spec, exp.get("effort_edges"))
    plaus = (Plausibility(ds.X_train, ds.y_train, cm, ds.spec, ds.desired, seed=key.seed)
             if exp.get("plausibility", True) else None)
    positions = select_instances(ds, cm, exp["n_instances"], key.seed)
    dice_loss = DiceLoss(ds.X_train, ds.spec)   # rule C, the same for every method
    cf_frames, rows = [], []
    for pos in positions:
        row_id = int(ds.idx_test[pos])
        x = ds.X_test[pos]
        s = search_seed(key.seed, row_id)
        for b in sorted(exp["budgets"]):
            res = method.explain(x, cm, ds.spec, desired=ds.desired, budget=int(b), seed=s)
            res.method = key.method
            if len(res.cfs):
                cf_frames.append(to_frame(res, ds.spec, dataset=key.dataset, model=key.model,
                                          seed=key.seed, instance_id=row_id, budget=int(b)))
            r = dict(dataset=key.dataset, model=key.model, method=key.method, seed=key.seed,
                     instance_id=row_id, budget=int(b))
            r.update(summarize(x, res, cm, ds.spec, ds.desired, desc, plaus, dice_loss))
            rows.append(r)
        if verbose:
            print(f"  {key.stem} instance {row_id} done", flush=True)
    o = out_dir(exp)
    for sub in ("runs", "summary"):
        (o / sub).mkdir(parents=True, exist_ok=True)
    cols = ["dataset", "model", "method", "seed", "instance_id", "budget", "cf_id", "found_at",
            "n_queries", "seconds"] + ds.spec.names
    cf_df = pd.concat(cf_frames, ignore_index=True) if cf_frames else pd.DataFrame(columns=cols)
    sm_df = pd.DataFrame(rows)
    entry = dict(
        key=key.stem, dataset=key.dataset, model=key.model, method=key.method, seed=key.seed,
        budgets=sorted(exp["budgets"]), n_instances=len(positions),
        method_params=exp["methods"][key.method], effort_edges=list(desc.effort_edges),
        code=code_version(),
        dataset_md5=ds.meta.get("source", {}).get("md5"),
        seconds=round(time.perf_counter() - t0, 2),
        python=platform.python_version(), torch=torch.__version__, versions=library_versions(),
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    # Every file is written to a temporary name and renamed (atomic). One manifest file per
    # configuration: parallel workers appending to a shared manifest.jsonl corrupted lines
    # (an earlier run, 2026-11-20). The summary goes last, since it marks a configuration done.
    (o / "manifest").mkdir(parents=True, exist_ok=True)
    for sub, name, write in (
        ("runs", f"{key.stem}.csv", lambda p: cf_df.to_csv(p, index=False)),
        ("manifest", f"{key.stem}.json", lambda p: p.write_text(json.dumps(entry, default=str),
                                                                 encoding="utf-8")),
        ("summary", f"{key.stem}.csv", lambda p: sm_df.to_csv(p, index=False)),
    ):
        tmp = o / sub / f"{name}.tmp"
        write(tmp)
        os.replace(tmp, o / sub / name)
    return entry


def read_manifest(exp_dir: Path) -> list[dict]:
    """Per-configuration manifest files, plus the lines of an older manifest.jsonl
    (unreadable lines are skipped). Per-configuration files win on duplicate keys."""
    exp_dir = Path(exp_dir)
    out: dict[str, dict] = {}
    legacy = exp_dir / "manifest.jsonl"
    if legacy.exists():
        for line in legacy.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except (ValueError, KeyError):
                pass
    for p in sorted((exp_dir / "manifest").glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
            out[r["key"]] = r
        except (ValueError, KeyError):
            pass
    return sorted(out.values(), key=lambda r: r.get("finished_at") or "")


def write_manifest_jsonl(exp_dir: Path) -> int:
    """Rebuild manifest.jsonl from read_manifest (one process only, e.g. at the end of a run)."""
    recs = read_manifest(exp_dir)
    path = Path(exp_dir) / "manifest.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, default=str) + "\n" for r in recs), encoding="utf-8")
    os.replace(tmp, path)
    return len(recs)


def _worker(key: RunKey, exp: dict) -> tuple[RunKey, dict | None, str | None]:
    try:
        return key, run_config(key, exp), None
    except Exception:
        return key, None, traceback.format_exc()


def run_grid(exp: dict, jobs: int = 1, force: bool = False, only=None, verbose: bool = True) -> list:
    keys, skipped = expand_grid(exp)
    if only:
        keys = [k for k in keys if only(k)]
    todo = [k for k in keys if force or not is_done(k, exp)]
    if verbose:
        print(f"{len(keys)} configurations, {len(keys) - len(todo)} already done, "
              f"{len(todo)} to run, {len(skipped)} skipped", flush=True)
    for k in todo:  # build datasets/models once, before forking workers
        ds = D.load_dataset(k.dataset, seed=k.seed)
        M.get_model(ds, k.model, exp["model_params"].get(k.model))
    done, failures = [], []
    if jobs <= 1:
        for i, k in enumerate(todo, 1):
            k, e, err = _worker(k, exp)
            (done if e else failures).append((k, e or err))
            if verbose:
                print(f"[{i}/{len(todo)}] {k.stem}: " + (f"{e['seconds']}s" if e else "FAILED"), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(_worker, k, exp) for k in todo]
            for i, f in enumerate(as_completed(futs), 1):
                k, e, err = f.result()
                (done if e else failures).append((k, e or err))
                if verbose:
                    print(f"[{i}/{len(todo)}] {k.stem}: " + (f"{e['seconds']}s" if e else "FAILED"),
                          flush=True)
    for k, err in failures:
        print(f"FAILED {k.stem}\n{err}")
    if todo:
        write_manifest_jsonl(out_dir(exp))
    return done


# ================================================================ dry run
def estimate(exp: dict) -> pd.DataFrame:
    """Grid size and cost in queries; seconds estimated from earlier manifests if any."""
    keys, skipped = expand_grid(exp)
    per_instance = sum(exp["budgets"])
    df = pd.DataFrame([dict(dataset=k.dataset, model=k.model, method=k.method, seed=k.seed,
                            done=is_done(k, exp)) for k in keys])
    if df.empty:
        return df
    df["queries_max"] = exp["n_instances"] * per_instance
    # calibrate with every manifest already produced (smoke runs included)
    dirs = {p.parent for p in (REPO / "results").rglob("manifest.jsonl")}
    dirs |= {p.parent for p in (REPO / "results").rglob("manifest") if p.is_dir()}
    dirs.add(out_dir(exp))
    recs = [r for d in dirs for r in read_manifest(d) if r.get("seconds") is not None]
    rate = {}
    if recs:
        m = pd.DataFrame(recs)
        m["s_per_kquery"] = m["seconds"] / (m["n_instances"].clip(lower=1)
                                            * m["budgets"].map(sum) / 1000)
        rate = m.groupby(["dataset", "method"])["s_per_kquery"].median().to_dict()
    df["est_seconds"] = [rate.get((r.dataset, r.method), np.nan) * r.queries_max / 1000
                         for r in df.itertuples()]
    return df


def dry_run(exp: dict) -> str:
    keys, skipped = expand_grid(exp)
    est = estimate(exp)
    lines = [
        f"experiment: {exp.get('name', '?')}",
        f"datasets={exp['datasets']} models={exp['models']} methods={list(exp['methods'])}",
        f"seeds={exp['seeds']} budgets={exp['budgets']} n_instances={exp['n_instances']}",
        f"configurations: {len(keys)} runnable, {len(skipped)} skipped, "
        f"{int(est['done'].sum()) if len(est) else 0} already done",
        f"explain() calls: {len(keys) * exp['n_instances'] * len(exp['budgets']):,}",
        f"query ceiling: {len(keys) * exp['n_instances'] * sum(exp['budgets']):,}",
    ]
    if len(est) and est["est_seconds"].notna().any():
        known = est["est_seconds"].notna()
        lines.append(f"estimated time (from manifest rates, {known.sum()} of {len(est)} configs "
                     f"covered): {est.loc[known, 'est_seconds'].sum() / 3600:.1f} h sequential")
    else:
        lines.append("estimated time: unknown (run a smoke experiment first to calibrate)")
    reasons = pd.Series([r for _, r in skipped]).value_counts()
    for r, n in reasons.items():
        lines.append(f"skipped {n}: {r}")
    return "\n".join(lines)


def load_summaries(exp: dict) -> pd.DataFrame:
    files = sorted((out_dir(exp) / "summary").glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
