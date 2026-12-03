"""Add to the summaries of a finished run the metrics introduced after it, from the counterfactuals
saved in runs/, without searching again:

    redundancy_mean_at_<k>[_near|_loss]   CARLA redundancy on the k each rule picks (2026-12-02)
    <metric>_clean_at_10[_near|_loss]     the same 10 after revert_unneeded, the post-hoc cleanup
                                          (experiment.cleaned_metrics, 2026-12-02)

    python scripts/backfill_metrics.py results/main --config configs/experiments/main.yaml --jobs 20

For every (instance, budget) it rebuilds what summarize() saw: the same model, the same instance and
the returned counterfactuals in order, then the valid ones, the DiCE loss and the three rules. Before
writing, it recomputes columns the summary already holds and stops on any mismatch (the number of
valid counterfactuals, redundancy_mean, dice_loss_mean, dist_mean and implausibility_mean of every
rule and k), so a different model, instance, selection or reference set cannot pass unnoticed.
Configurations whose summary already has every new column are skipped (--force redoes them).
"""
import argparse
import os
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")   # one native thread per worker: 20 workers oversubscribed 24 cores
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cfqd import CountingModel  # noqa: E402
from cfqd import datasets as D  # noqa: E402
from cfqd import models as M  # noqa: E402
from cfqd.descriptor import Descriptor  # noqa: E402
from cfqd.evaluation import DiceLoss, Plausibility, revert_unneeded  # noqa: E402
from cfqd.experiment import (K_CLEAN, K_MATCHED, cleaned_metrics, load_experiment,  # noqa: E402
                             redundancy_batch, selection_rules)
from cfqd.metrics import guidotti_distance  # noqa: E402

RULES = ("", "_near", "_loss")
CLEAN = ("dist_mean", "l0_mean", "dice_loss_mean", "diversity", "count_diversity",
         "implausibility_mean", "n_strategies", "n_distinct", "redundancy_mean")
NEW = ([f"redundancy_mean_at_{k}{r}" for k in K_MATCHED for r in RULES]
       + [f"{m}_clean_at_{K_CLEAN}{r}" for m in CLEAN for r in RULES])


def _check(where: str, col: str, value: float, stored: float) -> None:
    if not (np.isclose(value, stored) or (np.isnan(value) and np.isnan(stored))):
        raise ValueError(f"{where}: {col} recomputed {value} != stored {stored}")


def backfill(summary_path: Path, runs_path: Path, exp: dict, force: bool = False) -> str:
    from threadpoolctl import threadpool_limits
    import torch
    torch.set_num_threads(1)
    # round_trip: pandas' default float parser can be off in the last digit, and DiCE's sparsity
    # counts any difference from x as a change (a first pass got rule C wrong on GMC that way)
    sm = pd.read_csv(summary_path, float_precision="round_trip")
    if not force and all(c in sm.columns for c in NEW):
        return "skipped"
    dataset, model_kind, seed = sm["dataset"].iloc[0], sm["model"].iloc[0], int(sm["seed"].iloc[0])
    with threadpool_limits(limits=1):
        ds = D.load_dataset(dataset, seed=seed)
        cm = CountingModel(M.get_model(ds, model_kind, exp["model_params"].get(model_kind)))
        est = getattr(cm.model, "est", None)
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1   # a forest predicts with every core by default; parallelism is across files
        dice_loss = DiceLoss(ds.X_train, ds.spec)
        desc = Descriptor(ds.spec, exp.get("effort_edges"))
        plaus = (Plausibility(ds.X_train, ds.y_train, cm, ds.spec, ds.desired, seed=seed)
                 if exp.get("plausibility", True) else None)
        runs = pd.read_csv(runs_path, float_precision="round_trip")
        groups = {k: g.sort_values("cf_id")[ds.spec.names].to_numpy(dtype=float)
                  for k, g in runs.groupby(["instance_id", "budget"])}
        pos_of = {int(r): i for i, r in enumerate(ds.idx_test)}
        new = {c: np.full(len(sm), np.nan) for c in NEW}
        tasks = []   # (summary row, rule, x, the k picked): cleaned together after the loop
        for i, row in enumerate(sm.to_dict("records")):
            where = f"{summary_path.name} {row['instance_id']}/{row['budget']}"
            x = ds.X_test[pos_of[int(row["instance_id"])]]
            cfs = groups.get((row["instance_id"], row["budget"]), np.empty((0, ds.spec.d)))
            valid = cm.predict_uncounted(cfs) == ds.desired if len(cfs) else np.zeros(0, bool)
            V = cfs[valid]
            if len(V) != row["n_valid"]:
                raise ValueError(f"{where}: {len(V)} valid, summary says {row['n_valid']}")
            if not len(V):
                continue
            red = redundancy_batch(cm, x, V, ds.desired)
            loss = dice_loss(x, V)
            dist = np.array([guidotti_distance(x, c, ds.spec) for c in V])
            imp = plaus.per_cf(V)["implausibility"] if plaus is not None else None
            _check(where, "redundancy_mean", red.mean(), row["redundancy_mean"])
            _check(where, "dice_loss_mean", loss.mean(), row["dice_loss_mean"])
            for k in K_MATCHED:
                for rule, idx in selection_rules(V, x, ds.spec, k, loss).items():
                    sfx = f"_at_{k}{rule}"
                    _check(where, f"dist_mean{sfx}", dist[idx].mean(), row[f"dist_mean{sfx}"])
                    if imp is not None:
                        _check(where, f"implausibility_mean{sfx}", imp[idx].mean(),
                               row[f"implausibility_mean{sfx}"])
                    new[f"redundancy_mean{sfx}"][i] = float(red[idx].mean())
                    if k == K_CLEAN:
                        tasks.append((i, rule, x, V[idx]))
        if tasks:   # one cleanup for every set of the configuration: one model call per step
            X0 = np.vstack([np.repeat(x[None, :], len(Vk), axis=0) for _, _, x, Vk in tasks])
            clean = revert_unneeded(cm, X0, np.vstack([Vk for *_, Vk in tasks]), ds.desired, ds.spec)
            start = 0
            for i, rule, x, Vk in tasks:
                part = clean[start:start + len(Vk)]
                start += len(Vk)
                for col, val in cleaned_metrics(x, Vk, cm, ds.spec, ds.desired, desc, plaus, dice_loss,
                                                rule, cleaned=part).items():
                    new[col][i] = val
    for c in NEW:
        sm[c] = new[c]
    tmp = summary_path.with_suffix(".csv.tmp")
    sm.to_csv(tmp, index=False)
    os.replace(tmp, summary_path)
    return "done"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--config", required=True, help="the experiment YAML the run used (model parameters)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", help="substring of the configuration stem, e.g. german_credit__lr")
    ap.add_argument("--force", action="store_true", help="recompute even if the columns exist")
    a = ap.parse_args(argv)
    exp = load_experiment(a.config)
    run_dir = Path(a.run_dir)
    files = sorted((run_dir / "summary").glob("*.csv"))
    if a.only:
        files = [f for f in files if a.only in f.stem]
    failures = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(backfill, f, run_dir / "runs" / f.name, exp, a.force): f for f in files}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                status = f.result()
            except Exception as e:  # report and go on; nothing is written for a failed file
                status, failures = f"FAILED: {e}", failures + 1
            print(f"[{n}/{len(files)}] {futs[f].stem}: {status}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
