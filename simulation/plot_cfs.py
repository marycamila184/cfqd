"""Figure: the model's favorable region on each simulated geometry, one explained point, its global
optimum, and the 10 counterfactuals (rule A) of a few methods, side by side.

    .venv/bin/python simulation/plot_cfs.py --model nn_tuned --seed 0
    -> results/simulation/figures/boundary_<model>_seed<k>.png

Rows: the five geometries. Columns: the methods. One explained point per geometry (the same in every
column): the one with the median distance to its global optimum among that seed's points, so the
counterfactual is neither on the boundary nor unusually far. The springs (3D) are drawn on the
cylinder's surface, unrolled: angle x height, as in Vitor's figure 12; counterfactuals off the
surface are projected onto it (their angle and height are kept).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cfqd import datasets as D, models as M  # noqa: E402
from cfqd.evaluation import DiceLoss  # noqa: E402
from cfqd.experiment import load_experiment, out_dir, selection_rules  # noqa: E402

METHODS = {"dice_genetic": "DiCE original", "dice_genetic_fixed": "DiCE corrigido",
           "dice_map_elites": "MAP-Elites", "dice_nslc": "NSLC", "dice_ns": "NS",
           "dice_surprise": "surprise", "dice_novelty_surprise": "novelty+surprise",
           "random": "busca aleatória"}
TITLES = {"sim_gauss_vale": "1. gaussianas com vale", "sim_gauss_acima": "2. gaussianas com B acima",
          "sim_senoides": "3. senoides", "sim_espirais": "4. espirais", "sim_molas": "5. molas (cilindro aberto)"}
FAV, DATA, CF, OPT, INK = "#d6e6f8", "#bdbdbd", "#257de0", "#f47230", "#191919"


def distinct(P, spec, tol=0.01):
    """Points more than `tol` apart in the paper's distance (Guidotti, MAD), counted greedily."""
    mad = np.array([f.mad or 1.0 for f in spec.features])
    kept = []
    for p in P:
        if all(np.abs(p - q).dot(1 / mad) / spec.d > tol for q in kept):
            kept.append(p)
    return len(kept)


def plane(ds, n=300):
    """(u, v) axes of the drawing, the points to predict, and a function mapping points to (u, v)."""
    spec = ds.spec
    if spec.d == 3:
        th = np.linspace(-np.pi, np.pi, n)
        z = np.linspace(spec.features[2].low, spec.features[2].high, n)
        T, Z = np.meshgrid(th, z, indexing="ij")
        G = np.column_stack([np.cos(T.ravel()), np.sin(T.ravel()), Z.ravel()])
        return T, Z, G, lambda P: (np.arctan2(P[:, 1], P[:, 0]), P[:, 2]), ("ângulo θ", "x3 (altura)")
    a = [np.linspace(f.low, f.high, n) for f in spec.features]
    A, B = np.meshgrid(*a, indexing="ij")
    return A, B, np.column_stack([A.ravel(), B.ravel()]), lambda P: (P[:, 0], P[:, 1]), ("x1", "x2")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "simulation" / "experiment.yaml"))
    ap.add_argument("--model", default="nn_tuned")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=10_000)
    a = ap.parse_args(argv)
    exp = load_experiment(a.config)
    o = out_dir(exp)
    inst = pd.read_csv(o / "oracle" / "instances.csv")
    names = exp["datasets"]
    fig, axes = plt.subplots(len(names), len(METHODS), figsize=(3.2 * len(METHODS), 3.0 * len(names)),
                             constrained_layout=True)
    for r, name in enumerate(names):
        ds = D.load_dataset(name, seed=a.seed)
        spec = ds.spec
        model = M.get_model(ds, a.model, exp["model_params"].get(a.model))
        U, V, G, proj, labels = plane(ds)
        fav = (model.predict_proba(G)[:, 1] >= 0.5).reshape(U.shape)
        dl = DiceLoss(ds.X_train, spec)
        ii = inst[(inst.dataset == name) & (inst.model == a.model) & (inst.seed == a.seed)]
        row = ii.sort_values("d_global").iloc[len(ii) // 2]
        iid = int(row.instance_id)
        x = ds.X[iid]
        opt = row[[f"opt_{n}" for n in spec.names]].to_numpy(float)
        tr = ds.X_train if spec.d == 2 else ds.X_train[np.abs(np.hypot(ds.X_train[:, 0], ds.X_train[:, 1]) - 1) < 0.1]
        for c, (method, label) in enumerate(METHODS.items()):
            ax = axes[r, c]
            ax.contourf(U, V, fav, levels=[0.5, 1.5], colors=[FAV])
            ax.contour(U, V, fav.astype(float), levels=[0.5], colors=["#7aa7d9"], linewidths=0.8)
            tu, tv = proj(tr)
            ax.scatter(tu, tv, s=1, c=DATA, lw=0, rasterized=True)
            run = pd.read_csv(o / "runs" / f"{name}__{a.model}__{method}__seed{a.seed}.csv",
                              float_precision="round_trip")
            g = run[(run.instance_id == iid) & (run.budget == a.budget)]
            C = g[spec.names].to_numpy(float)
            C = C[model.predict_proba(C)[:, 1] >= 0.5] if len(C) else C
            if len(C):
                idx = np.asarray(selection_rules(C, x, spec, 10, dl(x, C))[""], dtype=int)
                cu, cv = proj(C[idx])
                ax.scatter(cu, cv, s=36, c=CF, edgecolors="white", linewidths=1.2, zorder=6,
                           label="10 contrafactuais")
                n_dist = distinct(C[idx], spec)
                note = f"{n_dist} ponto{'s' if n_dist > 1 else ''} distinto{'s' if n_dist > 1 else ''}"
            else:
                note = "nenhum válido"
            ax.set_xlabel(note if r < len(names) - 1 else f"{note}\n{labels[0]}", fontsize=9,
                          color="#444444")
            ou, ov = proj(opt[None])
            ax.scatter(ou, ov, s=140, marker="*", c=OPT, edgecolors="white", linewidths=1.0, zorder=4,
                       label="ótimo global")
            xu, xv = proj(x[None])
            ax.scatter(xu, xv, s=60, marker="X", c=INK, edgecolors="white", linewidths=1.0, zorder=5,
                       label="ponto explicado")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#cccccc")
            if r == 0:
                ax.set_title(label, fontsize=12, color=INK)
            if c == 0:
                ax.set_ylabel(f"{TITLES.get(name, name)}\n{labels[1]}", fontsize=10, color=INK)
    h, l = axes[0, -1].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, fc=FAV, ec="#7aa7d9"))
    l.append("região favorável do modelo")
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.025), fontsize=10)
    fig.suptitle(f"Fronteira do modelo {a.model} (seed {a.seed}) e os 10 contrafactuais de cada método "
                 f"(regra A, orçamento {a.budget:_})".replace(f"{a.budget:_}", f"{a.budget:_}".replace("_", ".")),
                 fontsize=13, color=INK)
    out = o / "figures"
    out.mkdir(exist_ok=True)
    path = out / f"boundary_{a.model}_seed{a.seed}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
