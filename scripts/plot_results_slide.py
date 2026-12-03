"""Figures for the presentation's results slides (real data, main run).

    .venv/bin/python scripts/plot_results_slide.py

reports/figures/resultados_boxplot.png
    Six panels (diversity, proximity, sparsity, DiCE loss, implausibility, time), eight methods (the original DiCE, with its bugs, drawn hatched next to the fixed one).
    One point = one (dataset, model) cell: the mean over 10 seeds (each seed the mean over 20
    people), as in results/main/aggregate/table.csv. 4 datasets x 3 models = 12 points per box.
reports/figures/comparacao_scatter.png
    Diversity against distance and against DiCE loss: one point per method (mean of the 12 cells).
reports/figures/apendice_heatmap.png
    All 12 methods x 4 datasets (mean over the 3 models), diversity and DiCE loss.

Setting: budget 10,000 queries, rule C (the 10 of lowest DiCE loss), k = 10, after cleanup
(revert_unneeded), COMPAS excluded (appendix). Validity is 1.0 for every method shown but the original DiCE (0.99, in the caption), so it
gets no panel.

Color follows the method's ROLE (control gray, reference orange, QD blue; the pair is validated
with the dataviz skill's validator); the dataset is encoded by marker shape, since four
categorical hues cannot be told apart all-pairs.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
BUDGET, RULE, K = 10000, "C", 10

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ROLE_COLOR = {"controle": "#8a8985", "referência": "#eb6834", "QD": "#2a78d6"}

MAIN = {  # method -> (label, role), in plotting order
    "random": ("Aleatória", "controle"),
    "dice_genetic": ("DiCE\noriginal", "referência"),
    "dice_genetic_fixed": ("DiCE\ncorrigido", "referência"),
    "dice_map_elites": ("MAP-Elites", "QD"),
    "dice_ns": ("NS", "QD"),
    "dice_nslc": ("NSLC", "QD"),
    "dice_surprise": ("Surprise", "QD"),
    "dice_novelty_surprise": ("Novelty\n+ Surprise", "QD"),
}
HOLLOW = {"dice_genetic"}  # drawn hatched/hollow in its role's color: the same GA, before our fixes
ORIGINAL_LABEL = "DiCE original (com bugs)"
ALL = {  # heatmap rows, grouped by role
    "dice_genetic": "DiCE original (com bugs)",
    "dice_genetic_full": "DiCE com bugs, sem parada",
    "dice_genetic_fixed_early": "DiCE corrigido, com parada",
    "dice_genetic_fixed": "Genético do DiCE (corrigido)",
    "random": "Busca aleatória",
    "dice_archive": "DiCE + arquivo",
    "dice_noselect": "DiCE sem seleção",
    "dice_map_elites": "MAP-Elites",
    "dice_ns": "Novelty search (NS)",
    "dice_nslc": "NSLC",
    "dice_surprise": "Surprise",
    "dice_novelty_surprise": "Novelty + Surprise",
}
GROUPS = [("Ablação", 3), ("Referência", 1), ("Controles", 3), ("QD", 5)]
DATASETS = {"adult": ("Adult", "o"), "german_credit": ("German Credit", "s"),
            "heloc": ("HELOC", "^"), "gmc": ("Give Me Some Credit", "D")}
MODELS = ["lr", "rf", "nn"]
PANELS = [  # metric, rule-dependent?, title
    ("diversity_clean", True, "Diversidade ↑"),
    ("dist_mean_clean", True, "Proximidade (distância) ↓"),
    ("l0_mean_clean", True, "Esparsidade (atributos mudados) ↓"),
    ("dice_loss_mean_clean", True, "Perda do DiCE ↓"),
    ("implausibility_mean_clean", True, "Implausibilidade ↓"),
    ("seconds", False, "Tempo por pessoa (s) ↓"),
]


def load() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "results" / "main" / "aggregate" / "table.csv")
    return t[(t.budget == BUDGET) & t.dataset.isin(DATASETS)]


def metric(t: pd.DataFrame, name: str, by_rule: bool) -> pd.DataFrame:
    sel = (t.metric == name) & ((t.rule == RULE) & (t.k == K) if by_rule else t.rule.isna())
    out = t[sel][["dataset", "model", "method", "mean"]]
    dup = out.duplicated(["dataset", "model", "method"])
    assert not dup.any(), f"{name}: more than one row per cell"
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def boxplot(t: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4), facecolor=SURFACE)
    rng = np.random.default_rng(0)
    methods = list(MAIN)
    for ax, (name, by_rule, title) in zip(axes.flat, PANELS):
        style(ax)
        d = metric(t, name, by_rule)
        d = d[d.method.isin(methods)]
        for i, m in enumerate(methods):
            v = d[d.method == m]
            assert len(v) == len(DATASETS) * len(MODELS), (name, m, len(v))
            color = ROLE_COLOR[MAIN[m][1]]
            hollow = m in HOLLOW
            ax.boxplot(v["mean"], positions=[i], widths=0.62, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=SURFACE if hollow else color + "33", edgecolor=color,
                                     linewidth=1.2, hatch="////" if hollow else None),
                       medianprops=dict(color=INK, linewidth=2),
                       whiskerprops=dict(color=color, linewidth=1.2),
                       capprops=dict(color=color, linewidth=1.2))
            for ds, (_, marker) in DATASETS.items():
                y = v[v.dataset == ds]["mean"].to_numpy()
                x = i + rng.uniform(-0.2, 0.2, len(y))
                ax.scatter(x, y, s=30, marker=marker, facecolor=SURFACE if hollow else color,
                           edgecolor=color if hollow else SURFACE, linewidth=1.2 if hollow else 0.8,
                           alpha=0.9, zorder=3)
        ax.set_xticks(range(len(methods)), [MAIN[m][0] for m in methods], fontsize=8.2, color=INK_2)
        ax.set_title(title, fontsize=12, color=INK, pad=8)
        ax.set_xlim(-0.6, len(methods) - 0.4)
    handles = [Line2D([], [], marker=mk, linestyle="", markerfacecolor=INK_2, markeredgecolor=SURFACE,
                      markersize=7, label=lab) for lab, mk in DATASETS.values()]
    handles += [Line2D([], [], marker="s", linestyle="", markerfacecolor=c + "33", markeredgecolor=c,
                       markersize=11, label={"controle": "Controle", "referência": "Referência", "QD": "QD"}[role])
                for role, c in ROLE_COLOR.items()]
    handles.insert(6, Patch(facecolor=SURFACE, edgecolor=ROLE_COLOR["referência"], hatch="////",
                            label=ORIGINAL_LABEL))
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=9.5,
               labelcolor=INK_2, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.045,
             "Cada ponto: uma base × modelo (média de 10 sementes, cada uma com 20 pessoas). "
             "10.000 perguntas, os 10 de menor perda do DiCE, depois da limpeza. "
             "Validade = 1,0 em todos, menos o DiCE original (0,99).",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=2.2, w_pad=2.0)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "resultados_boxplot.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def ramp(hexes):
    return LinearSegmentedColormap.from_list("r", hexes)


BLUE = ramp(["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORANGE = ramp(["#fde3d3", "#f9b48c", "#f47230", "#c4521b", "#8a3510"])


def heatmap(t: pd.DataFrame) -> Path:
    rows, cols = list(ALL), list(DATASETS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.4), facecolor=SURFACE)
    specs = [("diversity_clean", "Diversidade ↑", BLUE, False),
             ("dice_loss_mean_clean", "Perda do DiCE ↓", ORANGE, True)]
    for n_ax, (ax, (name, title, cmap, lower_better)) in enumerate(zip(axes, specs)):
        d = metric(t, name, True)
        g = d.groupby(["method", "dataset"])["mean"].mean().unstack().reindex(index=rows, columns=cols)
        assert not g.isna().any().any(), f"{name}: missing cells"
        g["média"] = g.mean(axis=1)
        # Color: the value's position within its column (bases have different scales), so each
        # column reads on its own; the number printed is the value itself.
        norm = (g - g.min()) / (g.max() - g.min())
        ax.imshow(norm.to_numpy(), cmap=cmap, aspect="auto", vmin=0, vmax=1)
        for i in range(len(rows)):
            for j in range(g.shape[1]):
                val = g.iat[i, j]
                dark = norm.iat[i, j] > 0.55
                ax.text(j, i, f"{val:.3f}".replace(".", ","), ha="center", va="center", fontsize=9,
                        color="white" if dark else INK,
                        fontweight="bold" if g.columns[j] == "média" else "normal")
        ax.set_xticks(range(g.shape[1]), [DATASETS[c][0].replace("Me Some", "Me\nSome") for c in cols]
                      + ["Média"], fontsize=9.5,
                      color=INK_2)
        ax.set_yticks(range(len(rows)), [ALL[r] for r in rows] if n_ax == 0 else [], fontsize=9.5,
                      color=INK_2)
        ax.tick_params(length=0)
        ax.xaxis.tick_top()
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, g.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        ax.axvline(len(cols) - 0.5, color=SURFACE, linewidth=6)
        edge = -0.5
        for label, n in GROUPS:
            if edge > -0.5:
                ax.axhline(edge, color=INK_2, linewidth=1.2)
            edge += n
        ax.set_title(title, fontsize=12.5, color=INK, pad=28)
    # group labels on the left of the first panel
    edge = -0.5
    for label, n in GROUPS:
        axes[0].text(-0.56, (edge + edge + n) / 2, label, transform=axes[0].get_yaxis_transform(),
                     rotation=90, ha="center", va="center", fontsize=9.5, color=INK, fontweight="bold")
        edge += n
    fig.text(0.5, 0.02,
             "Média dos 3 modelos e das 10 sementes. 10.000 perguntas, os 10 de menor perda do DiCE, "
             "depois da limpeza. Cor: posição dentro da coluna (mais escuro = maior valor); "
             "o número é o valor.",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0.07, 0.04, 0.995, 1), w_pad=2)
    path = OUT / "apendice_heatmap.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


LABEL_OFFSET = {  # points of offset for each method's direct label (x, y), per panel
    "random": [(8, -4), (8, -4)],
    "dice_genetic": [(8, -4), (-8, 4)],
    "dice_genetic_fixed": [(8, -4), (8, -4)],
    "dice_map_elites": [(8, -4), (8, -4)],
    "dice_ns": [(-8, -4), (-8, -4)],
    "dice_nslc": [(8, 4), (8, -4)],
    "dice_surprise": [(8, 4), (8, 4)],
    "dice_novelty_surprise": [(-8, 4), (8, -8)],
}


def scatter(t: pd.DataFrame) -> Path:
    """Diversity against a cost (distance, DiCE loss): one point per method, the mean of the
    12 cells. Up-left is better (more diverse, cheaper)."""
    methods = list(MAIN)
    div = metric(t, "diversity_clean", True).groupby("method")["mean"].mean()
    costs = [("dist_mean_clean", "Distância até a pessoa (proximidade) ↓"),
             ("dice_loss_mean_clean", "Perda do DiCE ↓")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=SURFACE, sharey=True)
    for n_ax, (ax, (name, xlabel)) in enumerate(zip(axes, costs)):
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        cost = metric(t, name, True).groupby("method")["mean"].mean()
        for m in methods:
            label, role = MAIN[m]
            c = ROLE_COLOR[role]
            if m in HOLLOW:
                ax.scatter(cost[m], div[m], s=95, facecolor=SURFACE, edgecolor=c, linewidth=2.2,
                           zorder=3)
            else:
                ax.scatter(cost[m], div[m], s=110, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
            dx, dy = LABEL_OFFSET[m][n_ax]
            ax.annotate(label.replace("\n", " "), (cost[m], div[m]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=10, color=INK,
                        ha="left" if dx >= 0 else "right", va="center")
        lo, hi = cost[methods].min(), cost[methods].max()
        pad = (hi - lo) * 0.25
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel(xlabel, fontsize=11, color=INK_2, labelpad=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.text(0.02, 0.97, "melhor: mais diverso e mais barato ↖", transform=ax.transAxes,
                fontsize=9, color=INK_2, va="top")
    axes[0].set_ylabel("Diversidade ↑", fontsize=11, color=INK_2, labelpad=8)
    axes[0].set_ylim(0, max(div[methods]) * 1.18)
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=c, markeredgecolor=SURFACE,
                      markersize=10, label={"controle": "Controle", "referência": "Referência",
                                            "QD": "QD"}[role])
               for role, c in ROLE_COLOR.items()]
    handles.insert(2, Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE,
                             markeredgecolor=ROLE_COLOR["referência"], markeredgewidth=2,
                             markersize=9, label=ORIGINAL_LABEL))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10,
               labelcolor=INK_2, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.075,
             "Cada ponto: um método, média das 12 bases × modelos (10 sementes cada). "
             "10.000 perguntas, os 10 de menor perda do DiCE, depois da limpeza.",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=3)
    path = OUT / "comparacao_scatter.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


if __name__ == "__main__":
    t = load()
    v = metric(t, "validity", False)
    v = v[v.method.isin(MAIN)]
    # The original DiCE returns a few invalid counterfactuals (its stalled search): 0.99 on average,
    # said in the boxplot's caption. Every other method shown must be 1.0.
    assert np.allclose(v[~v.method.isin(HOLLOW)]["mean"], 1.0), "validity is not 1.0: give it a panel"
    orig = v[v.method.isin(HOLLOW)]["mean"].mean()
    assert 0.985 <= orig < 1.0, f"original DiCE validity {orig:.3f}: update the caption"
    print(boxplot(t))
    print(heatmap(t))
    print(scatter(t))
