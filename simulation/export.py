"""Export the simulation for Vitor's panel: data with the train/test split of every seed, the trained
models, their predictions (on the data and on a grid, to draw the boundaries without Python), the
counterfactuals of every method, the global optimum of every explained point, and the metrics.

    .venv/bin/python simulation/export.py --dest ../cfqd_vitor/simulacoes --jobs 16

Run after scripts/run_batch.py (simulation/experiment.yaml), simulation/oracle.py and
scripts/aggregate_results.py results/simulation. The README of the export (in Portuguese, for the
team) is simulation/LEIAME_export.md.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cfqd import datasets as D, models as M  # noqa: E402
from cfqd.evaluation import DiceLoss  # noqa: E402
from cfqd.experiment import load_experiment, out_dir, selection_rules  # noqa: E402

FAMILY = {"dice_genetic": "DiCE", "dice_genetic_full": "DiCE", "dice_genetic_fixed": "DiCE",
          "dice_genetic_fixed_early": "DiCE", "dice_archive": "controle", "dice_noselect": "controle",
          "random": "controle", "dice_map_elites": "QD", "dice_ns": "QD", "dice_nslc": "QD",
          "dice_surprise": "QD", "dice_novelty_surprise": "QD"}
# These return every valid candidate they evaluated (thousands per point): only their 10 picked
# by each rule are exported. Every other method: its whole set at the main budget.
BIG = {"dice_archive", "dice_noselect", "random"}
MAIN_BUDGET = 10_000
GRID_2D = 200
GRID_CYL = (240, 300)      # theta x height on the springs' cylinder (R = 1)


def grid_for(ds) -> pd.DataFrame:
    spec = ds.spec
    if spec.d == 3:          # the springs: the cylinder's surface, as in Vitor's figures 11-12
        th = np.linspace(-np.pi, np.pi, GRID_CYL[0], endpoint=False)
        f3 = spec.features[2]
        z = np.linspace(f3.low, f3.high, GRID_CYL[1])
        T, Z = np.meshgrid(th, z, indexing="ij")
        return pd.DataFrame({"theta": T.ravel(), "x1": np.cos(T.ravel()), "x2": np.sin(T.ravel()),
                             "x3": Z.ravel()})
    axes = []
    for f in spec.features:
        m = 0.1 * (f.high - f.low)
        axes.append(np.linspace(f.low - m, f.high + m, GRID_2D))
    A, B = np.meshgrid(*axes, indexing="ij")
    return pd.DataFrame({"x1": A.ravel(), "x2": B.ravel()})


def one(task):
    exp, name, seed, dest = task
    ds = D.load_dataset(name, seed=seed)
    spec = ds.spec
    grid = grid_for(ds)
    dice_loss = DiceLoss(ds.X_train, spec)
    preds, gpreds, cfs = [], [], []
    for kind in exp["models"]:
        model = M.get_model(ds, kind, exp["model_params"].get(kind))
        p = model.predict_proba(ds.X)[:, 1]
        preds.append(pd.DataFrame({"linha": np.arange(len(p)), "seed": seed, "modelo": kind,
                                   "prob_favoravel": p.astype("float32"), "pred": (p >= .5).astype("int8")}))
        gp = model.predict_proba(grid[spec.names].to_numpy())[:, 1]
        gpreds.append(pd.DataFrame({"ponto": np.arange(len(gp)), "seed": seed, "modelo": kind,
                                    "prob_favoravel": gp.astype("float32")}))
        src = M.MODELS_DIR / name / f"seed{seed}"
        tgt = dest / "modelos" / name / f"seed{seed}"
        tgt.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.name in (M.FILES[kind], "params.json", "metrics.json", f"tuning_{kind}.json"):
                shutil.copy2(f, tgt / f.name)
        for method in exp["methods"]:
            path = out_dir(exp) / "runs" / f"{name}__{kind}__{method}__seed{seed}.csv"
            if not path.exists():
                continue
            r = pd.read_csv(path, float_precision="round_trip")   # exact: sparsity (rule C) counts any difference
            if r.empty:
                continue
            C = r[spec.names].to_numpy(float)
            r["valido"] = (model.predict_proba(C)[:, 1] >= .5).astype("int8")
            for lab in "ABC":
                r[f"sel_{lab}"] = np.int8(0)
            for (iid, b), g in r.groupby(["instance_id", "budget"]):
                gv = g[g["valido"] == 1]
                if gv.empty:
                    continue
                V = gv[spec.names].to_numpy(float)
                x = ds.X[int(iid)]
                for sfx, idx in selection_rules(V, x, spec, 10, dice_loss(x, V)).items():
                    lab = {"": "A", "_near": "B", "_loss": "C"}[sfx]
                    r.loc[gv.index[np.asarray(idx, dtype=int)], f"sel_{lab}"] = 1
            keep = r[["sel_A", "sel_B", "sel_C"]].any(axis=1)
            if method not in BIG:
                keep |= r["budget"] == MAIN_BUDGET
            r = r[keep].drop(columns=["dataset"])
            r.insert(2, "familia", FAMILY.get(method, "?"))
            cfs.append(r)
    return (name, pd.concat(preds), pd.concat(gpreds), grid,
            pd.concat(cfs, ignore_index=True) if cfs else pd.DataFrame())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "simulation" / "experiment.yaml"))
    ap.add_argument("--dest", default=str(REPO.parent / "cfqd_vitor" / "simulacoes"))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    exp = load_experiment(a.config)
    dest = Path(a.dest)
    for sub in ("bases", "modelos", "grades", "contrafactuais", "resultados", "codigo"):
        (dest / sub).mkdir(parents=True, exist_ok=True)

    # data, YAML, meta and the 70/30 split of every seed
    for name in exp["datasets"]:
        ds = D.load_dataset(name, seed=0)
        cls = ds.meta["classes"]
        df = pd.DataFrame(ds.X, columns=ds.spec.names)
        df.insert(0, "linha", np.arange(len(df)))
        df["classe"] = np.where(ds.y == 1, cls["1"], cls["0"])
        df["y"] = ds.y
        df.to_csv(dest / "bases" / f"{name}.csv", index=False)
        shutil.copy2(D.config_path(name), dest / "bases" / f"{name}.yaml")
        (dest / "bases" / f"{name}_meta.json").write_text(json.dumps(ds.meta, indent=2), encoding="utf-8")
        sp = pd.DataFrame({"linha": np.arange(len(df))})
        for s in exp["seeds"]:
            tr, _ = D.split_indices(ds.y, s)
            col = np.full(len(df), "teste", dtype=object)
            col[tr] = "treino"
            sp[f"seed{s}"] = col
        sp.to_csv(dest / "bases" / f"{name}_splits.csv", index=False)

    tasks = [(exp, n, s, dest) for n in exp["datasets"] for s in exp["seeds"]]
    with ProcessPoolExecutor(a.jobs) as pool:
        res = list(pool.map(one, tasks))
    for name in exp["datasets"]:
        mine = [r for r in res if r[0] == name]
        pd.concat([r[1] for r in mine]).to_parquet(dest / "modelos" / f"predicoes_{name}.parquet", index=False)
        grid = mine[0][3].copy()
        grid.insert(0, "ponto", np.arange(len(grid)))
        grid.to_parquet(dest / "grades" / f"grade_{name}.parquet", index=False)
        pd.concat([r[2] for r in mine]).to_parquet(dest / "grades" / f"predicoes_grade_{name}.parquet",
                                                   index=False)
        cf = pd.concat([r[4] for r in mine], ignore_index=True)
        cf.to_parquet(dest / "contrafactuais" / f"{name}.parquet", index=False)
        print(f"{name}: {len(cf):,} counterfactuals")

    # metrics: the same aggregated tables as the main run, plus the oracle's
    o = out_dir(exp)
    for f in (o / "aggregate" / "by_seed.csv", o / "aggregate" / "table.csv",
              o / "oracle" / "summary.csv", o / "oracle" / "per_instance.csv", o / "oracle" / "instances.csv"):
        main_by_seed = REPO / "results" / "main" / "aggregate" / "by_seed.csv"
        if f.name == "by_seed.csv" and f.parent.name == "aggregate" and main_by_seed.exists():
            # the same columns in the same order as the main run's table, so one reader serves both
            cols = list(pd.read_csv(main_by_seed, nrows=0).columns)
            t = pd.read_csv(f, float_precision="round_trip")
            assert set(cols) == set(t.columns), "simulation and main run report different metrics"
            t[cols].to_csv(dest / "resultados" / f.name, index=False)
        elif f.exists():
            shutil.copy2(f, dest / "resultados" / (f"oracle_{f.name}" if f.parent.name == "oracle" else f.name))
        else:
            print(f"missing {f}")
    # figures (simulation/plot_cfs.py, simulation/plot_budget.py and the like)
    figs = sorted((o / "figures").glob("*.png"))
    if figs:
        (dest / "figuras").mkdir(exist_ok=True)
        for f in figs:
            shutil.copy2(f, dest / "figuras" / f.name)
    else:
        print(f"no figures in {o / 'figures'}: run simulation/plot_cfs.py and plot_budget.py first")
    # code to open the models (the cfqd package + prever.py) and the README
    shutil.copytree(REPO / "cfqd", dest / "codigo" / "cfqd", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(REPO / "requirements.txt", dest / "codigo" / "requirements.txt")
    shutil.copy2(REPO / "simulation" / "prever.py", dest / "codigo" / "prever.py")
    shutil.copy2(REPO / "simulation" / "LEIAME_export.md", dest / "README.md")
    print(f"export -> {dest}")


if __name__ == "__main__":
    main()
