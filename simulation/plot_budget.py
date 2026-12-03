"""Figure: per method, the share of points whose global optimum was found (oracle) and the diversity of
the 10 picked by rule A, against the query budget; mean over the five geometries, 10 seeds, 20 points.

    .venv/bin/python simulation/plot_budget.py      -> results/simulation/figures/budget.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from plot_cfs import METHODS  # noqa: E402

O = REPO / "results" / "simulation"
# the reference categorical palette, fixed order (dataviz skill, references/palette.md)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"rf": "Random Forest", "nn_tuned": "MLP ajustada (nn_tuned)"}


def main():
    orc = pd.read_csv(O / "oracle" / "summary.csv")
    t = pd.read_csv(O / "aggregate" / "table.csv")
    t = t[(t.metric == "diversity") & (t.rule == "A") & (t.k == 10)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    for r, (model, mlabel) in enumerate(MODELS.items()):
        hit = orc[orc.model == model].groupby(["method", "budget"]).hit_global.mean() * 100
        div = t[t.model == model].groupby(["method", "budget"])["mean"].mean()
        for c, (s, ylabel) in enumerate(((hit, "acha o ótimo global (% dos pontos)"),
                                         (div, "diversidade dos 10 (regra A)"))):
            ax = axes[r, c]
            for (m, label), color in zip(METHODS.items(), COLORS):
                y = s.loc[m]
                ax.plot(y.index, y.values, color=color, lw=2, marker="o", ms=5, label=label)
            ax.set_xscale("log")
            ax.set_xticks([500, 1000, 2000, 5000, 10000], ["500", "1.000", "2.000", "5.000", "10.000"])
            ax.minorticks_off()
            ax.grid(axis="y", color=GRID, lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#bbbbbb")
            ax.tick_params(colors=MUTED, labelsize=9)
            ax.set_title(f"{mlabel}: {ylabel}", fontsize=11, color=INK, loc="left")
            if r == 1:
                ax.set_xlabel("orçamento de consultas ao modelo", fontsize=10, color=MUTED)
            if c == 0:
                ax.set_ylim(0, 102)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.045), fontsize=10)
    fig.suptitle("Simulações: média das 5 geometrias, 10 seeds e 20 pontos por seed", fontsize=13, color=INK)
    path = O / "figures" / "budget.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
