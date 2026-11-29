"""Add the simulation metrics at k (experiment.truth_at_k) to finished simulation runs.

The routes and bimodal runs of 2026-11-28 computed route_recall, modes_found, ... on the
whole returned set, whose size differs by method (MAP-Elites ~15, GA 50, NS ~250).
This recomputes them on select_k's k-subset from runs/ (every returned counterfactual),
without rerunning any search. As a check, the whole-set metrics are recomputed too and
must match summary/ exactly; any mismatch is reported and the row is flagged.

    python scripts/simulation_at_k.py results/simulation_routes results/simulation_bimodal

Writes <run dir>/summary_at_k.csv: one row per (configuration, instance, budget).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfqd import CountingModel  # noqa: E402
from cfqd import datasets as D  # noqa: E402
from cfqd import models as M  # noqa: E402
from cfqd.experiment import truth_at_k  # noqa: E402
from cfqd.simulation import make_truth  # noqa: E402

KEYS = ["dataset", "model", "method", "seed", "instance_id", "budget"]


def same(a, b) -> bool:
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12))


def one_config(summary_path: Path) -> list[dict]:
    runs_path = summary_path.parent.parent / "runs" / summary_path.name
    sm = pd.read_csv(summary_path)
    cf = pd.read_csv(runs_path)
    first = sm.iloc[0]
    ds = D.load_dataset(first["dataset"], seed=int(first["seed"]))
    # load_model, not get_model: these runs used the models as they are on disk
    cm = CountingModel(M.load_model(ds.name, ds.seed, first["model"]))
    truth = make_truth(ds.meta, ds.spec)
    out = []
    for _, r in sm.iterrows():
        x = ds.X[int(r["instance_id"])]
        C = cf[(cf.instance_id == r["instance_id"]) & (cf.budget == r["budget"])][ds.spec.names]
        C = C.to_numpy(dtype=float).reshape(-1, ds.spec.d)
        V = C[cm.predict_uncounted(C) == ds.desired] if len(C) else C
        full = truth.summary(x, V)
        row = {k: r[k] for k in KEYS}
        mism = [m for m, v in full.items() if m in r and not same(v, r[m])]
        if len(V) != r["n_valid"]:
            mism.append("n_valid")
        row["check_mismatch"] = ",".join(mism)
        row.update({m: v for m, v in full.items() if m not in r})   # metrics added later
        row.update(truth_at_k(truth, x, V, ds.spec))
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    for d in a.run_dirs:
        paths = sorted((d / "summary").glob("*.csv"))
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            rows = [r for rs in pool.map(one_config, paths) for r in rs]
        df = pd.DataFrame(rows)
        bad = df[df.check_mismatch != ""]
        df.to_csv(d / "summary_at_k.csv", index=False)
        print(f"{d}: {len(paths)} configurations, {len(df)} rows, "
              f"{len(bad)} rows whose whole-set metrics do not match summary/")
        if len(bad):
            print(bad[KEYS + ["check_mismatch"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
