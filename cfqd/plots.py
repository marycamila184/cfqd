"""Small plotting helpers for the notebooks (budget curves).

Color follows the METHOD, never its rank: every figure uses the same fixed
slot per method (validated categorical palette, light mode).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Color follows the SELECTION (validated categorical slots), line style the BASE method:
# DiCE solid, MOC dashed. So dice_ns and moc_ns share a hue and differ by line.
SELECTION_COLORS = {"genetic": "#eb6834", "map_elites": "#2a78d6", "ns": "#008300"}
BASE_STYLES = {"dice": "-", "moc": "--"}
METHOD_SELECTION = {
    "dice_genetic": ("dice", "genetic"), "dice_map_elites": ("dice", "map_elites"), "dice_ns": ("dice", "ns"),
    "moc": ("moc", "genetic"), "moc_map_elites": ("moc", "map_elites"), "moc_ns": ("moc", "ns"),
}
# Reference lines (no selection), not compared methods: neutral gray, no categorical slot.
REFERENCE_STYLES = {"dice_noselect": dict(color=INK_2, linestyle="-"),
                    "random": dict(color=INK_2, linestyle=":")}


def method_style(m: str) -> dict:
    """Color (selection) and line style (base method); unknown methods raise instead of vanishing."""
    if m in REFERENCE_STYLES:
        return dict(REFERENCE_STYLES[m])
    if m not in METHOD_SELECTION:
        raise KeyError(f"no fixed style for method {m!r}: add it to METHOD_SELECTION")
    base, sel = METHOD_SELECTION[m]
    return dict(color=SELECTION_COLORS[sel], linestyle=BASE_STYLES[base])


MODEL_NAMES = {"lr": "Logistic regression", "rf": "Random forest", "nn": "Neural network"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def budget_curves(summary: pd.DataFrame, metric: str, title: str, ylabel: str,
                  facet: str = "model", ylim=None):
    """One panel per model; one 2px line per method, metric averaged over instances/seeds."""
    g = summary.groupby([facet, "method", "budget"])[metric].mean().reset_index()
    facets = [f for f in ["lr", "rf", "nn"] if f in set(g[facet])] or sorted(set(g[facet]))
    fig, axes = plt.subplots(1, len(facets), figsize=(4.2 * len(facets), 3.4), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    for ax, f in zip(axes[0], facets):
        _style(ax)
        sub = g[g[facet] == f]
        order = list(METHOD_SELECTION) + list(REFERENCE_STYLES)
        present = set(sub["method"])
        for m in [k for k in order if k in present] + sorted(present - set(order)):
            s = sub[sub["method"] == m].sort_values("budget")
            ax.plot(s["budget"], s[metric], **method_style(m), linewidth=2,
                    marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, label=m)
        ax.set_xscale("log")
        ax.set_title(MODEL_NAMES.get(f, f), color=INK, fontsize=10, loc="left")
        ax.set_xlabel("budget (model queries)", color=INK_2, fontsize=9)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0][0].set_ylabel(ylabel, color=INK_2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 6), frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=9, labelcolor=INK)
    fig.suptitle(title, x=0.01, y=1.10, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    return fig
