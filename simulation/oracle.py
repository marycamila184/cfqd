"""What only a simulation can measure: how far each method's counterfactuals are from the GLOBAL
optimum, and how many distinct target regions they reach.

    .venv/bin/python simulation/oracle.py --jobs 22      # after the run of simulation/experiment.yaml

For every (dataset, model, seed), the model is evaluated on a fine grid over the box where every
method searches (the data range of each feature: spec.clip keeps counterfactuals inside it):
400 x 400 cells in 2D, 64 x 64 x 320 in 3D (the springs: the whole box, the empty interior of the
cylinder included, where the model only extrapolates). On that grid:

  regions   connected components of the cells predicted favorable (face-connected), labeled
            once; a counterfactual belongs to the region of its nearest favorable cell.
  d_global  for every explained point x, the Guidotti distance (the paper's distance) to the
            nearest favorable cell, or to the nearest valid counterfactual any method found for
            x, if that is closer (the grid has a finite resolution). Its region is the
            "global region".

Per (dataset, model, method, seed, instance, budget), written to results/simulation/oracle/:

  excess_min               dist_min - d_global over every valid counterfactual returned (0 = the
                           method found the global optimum), in the paper's distance
  gap_min                  dist_min / d_global (1 = found it); NaN when d_global < 0.01, where x
                           sits on the boundary and the ratio explodes
  hit_global               dist_min <= 1.05 d_global + 0.005 (the grid's resolution)
  excess_at_10{rule}, gap_at_10{rule}  the same on the 10 picked by each rule (A "", B "_near", C "_loss")
  regions_at_10{rule}      distinct target regions among those 10
  global_region_at_10{rule} 1 if one of the 10 lies in the region of the global optimum
  regions_total            target regions of this model (context: the most there is to reach)

plus instances.csv: per explained point, x, the global optimum and d_global (for Vitor's panel),
and summary.csv: mean per (dataset, model, method, budget) over instances and seeds.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cfqd import datasets as D, models as M  # noqa: E402
from cfqd.evaluation import DiceLoss  # noqa: E402
from cfqd.experiment import load_experiment, out_dir, selection_rules  # noqa: E402

GRID = {2: (400, 400), 3: (64, 64, 320)}
HIT_TOL = 1.05
ABS_TOL = 0.005   # Guidotti units, about the grid's resolution: hit if dist <= 1.05 d_global + this
MIN_D = 0.01      # below this the ratio dist / d_global is unstable (x sits on the boundary): NaN
RULES = {"": "A", "_near": "B", "_loss": "C"}


def grid_axes(spec):
    shape = GRID[spec.d]
    return [np.linspace(f.low, f.high, n) for f, n in zip(spec.features, shape)]


def model_grid(ds, model):
    """Favorable mask on the grid, region labels, and the favorable cells' coordinates."""
    axes = grid_axes(ds.spec)
    mesh = np.meshgrid(*axes, indexing="ij")
    G = np.column_stack([m.ravel() for m in mesh])
    fav = np.zeros(len(G), bool)
    for i in range(0, len(G), 200_000):
        fav[i:i + 200_000] = model.predict_proba(G[i:i + 200_000])[:, 1] >= 0.5
    fav = fav.reshape(mesh[0].shape)
    labels, n = ndimage.label(fav)
    return axes, G, fav.ravel(), labels.ravel(), n


def one(task):
    exp, ds_name, model_kind, seed = task
    ds = D.load_dataset(ds_name, seed=seed)
    spec = ds.spec
    model = M.get_model(ds, model_kind, exp["model_params"].get(model_kind))
    _, G, fav, labels, n_regions = model_grid(ds, model)
    mad = np.array([f.mad or 1.0 for f in spec.features])
    favG = G[fav] / mad                                   # MAD-scaled: L1 here = d * Guidotti
    tree = cKDTree(favG)
    lab_fav = labels[fav]
    dice_loss = DiceLoss(ds.X_train, spec)
    o = out_dir(exp)
    runs = {}
    for method in exp["methods"]:
        p = o / "runs" / f"{ds_name}__{model_kind}__{method}__seed{seed}.csv"
        if p.exists():
            runs[method] = pd.read_csv(p, float_precision="round_trip")   # exact: sparsity counts any difference
    if not runs:
        return pd.DataFrame(), pd.DataFrame()
    allcf = pd.concat(runs.values(), ignore_index=True)
    rows, inst_rows = [], []
    for iid, g_inst in allcf.groupby("instance_id"):
        x = ds.X[int(iid)]
        C = g_inst[spec.names].to_numpy(float)
        valid = model.predict_proba(C)[:, 1] >= 0.5 if len(C) else np.zeros(0, bool)
        d_grid, j = tree.query(x / mad, p=1)
        d_grid /= spec.d
        g_opt, g_lab = favG[j] * mad, lab_fav[j]
        if valid.any():                                   # a method may beat the grid resolution
            dv = np.abs(C[valid] - x).dot(1 / mad) / spec.d
            if dv.min() < d_grid:
                g_opt = C[valid][dv.argmin()]
                g_lab = lab_fav[tree.query(g_opt / mad, p=1)[1]]
                d_grid = float(dv.min())
        d_global = float(d_grid)
        inst_rows.append(dict(dataset=ds_name, model=model_kind, seed=seed, instance_id=int(iid),
                              **{f"x_{n}": v for n, v in zip(spec.names, x)},
                              **{f"opt_{n}": v for n, v in zip(spec.names, g_opt)},
                              d_global=d_global, global_region=int(g_lab), regions_total=n_regions))
        for (method, budget), g in g_inst.groupby(["method", "budget"]):
            V = g[spec.names].to_numpy(float)
            V = V[model.predict_proba(V)[:, 1] >= 0.5]
            r = dict(dataset=ds_name, model=model_kind, method=method, seed=seed, instance_id=int(iid),
                     budget=int(budget), d_global=d_global, regions_total=n_regions)
            if len(V) == 0:
                rows.append(r)
                continue
            dist = np.abs(V - x).dot(1 / mad) / spec.d
            reg = lab_fav[tree.query(V / mad, p=1)[1]]
            r["excess_min"] = dist.min() - d_global
            r["gap_min"] = dist.min() / d_global if d_global >= MIN_D else np.nan
            r["hit_global"] = float(dist.min() <= HIT_TOL * d_global + ABS_TOL)
            r["regions_all"] = len(set(reg))
            for sfx, idx in selection_rules(V, x, spec, 10, dice_loss(x, V)).items():
                idx = np.asarray(idx, dtype=int)
                r[f"excess_at_10{sfx}"] = dist[idx].min() - d_global
                r[f"gap_at_10{sfx}"] = dist[idx].min() / d_global if d_global >= MIN_D else np.nan
                r[f"regions_at_10{sfx}"] = len(set(reg[idx]))
                r[f"global_region_at_10{sfx}"] = float(g_lab in set(reg[idx]))
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(inst_rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "simulation" / "experiment.yaml"))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    exp = load_experiment(a.config)
    tasks = [(exp, d, m, s) for d in exp["datasets"] for m in exp["models"] for s in exp["seeds"]]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = list(pool.map(one, tasks))
    per = pd.concat([r[0] for r in res], ignore_index=True)
    inst = pd.concat([r[1] for r in res], ignore_index=True)
    out = out_dir(exp) / "oracle"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_instance.csv", index=False, float_format="%.6g")
    inst.to_csv(out / "instances.csv", index=False, float_format="%.6g")
    metrics = [c for c in per.columns if c.startswith(("gap", "excess", "hit", "regions", "global_region"))]
    summ = per.groupby(["dataset", "model", "method", "budget"])[metrics].mean().reset_index()
    summ.to_csv(out / "summary.csv", index=False, float_format="%.4g")
    print(f"{len(per)} rows -> {out}")


if __name__ == "__main__":
    main()
