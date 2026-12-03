"""Aggregation of the per-instance summaries (results/<experiment>/summary/) into two small
tables that are versioned, while the summaries themselves are not:

    by_seed.csv  one row per (dataset, model, method, seed, budget): the mean over the
                 explained instances of every metric. The paired statistics work on these
                 rows (seeds averaged within each (dataset, model) block).
    table.csv    long format, one row per (dataset, model, method, budget, metric, rule, k):
                 mean and standard deviation over the seeds of the by_seed rows.

Column names carry the selection rule and the k of the set metrics (experiment.py):
``<metric>_at_<k>`` is rule A, ``_near`` rule B, ``_loss`` rule C; columns without a
suffix are computed on every valid counterfactual (rule "").

Diversity of a single counterfactual: decided on 2026-11-29 to count as 0, not as a missing
value that drops out of the mean (it favored methods that often return one counterfactual,
such as MAP-Elites on COMPAS). With no valid counterfactual it stays missing, and at k = 1
it is undefined.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["dataset", "model", "method", "budget"]
NOT_METRICS = set(KEYS) | {"seed", "instance_id", "n_instances"}
RULES = {"": "A", "_near": "B", "_loss": "C"}
_AT = re.compile(r"^(?P<metric>.+)_at_(?P<k>\d+)(?P<rule>_near|_loss)?$")
_DIVERSITY = re.compile(r"^(count_)?diversity(_clean)?(_at_(?P<k>\d+)(_near|_loss)?)?$")


def parse_metric(col: str) -> tuple[str, str, int | None]:
    """(metric, rule, k) of a summary column: rule A/B/C and k for the set metrics,
    rule "" and k None for the metrics computed on every valid counterfactual."""
    m = _AT.match(col)
    if not m:
        return col, "", None
    return m["metric"], RULES[m["rule"] or ""], int(m["k"])


def _single_cf_diversity_is_zero(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    one = df["n_valid"] == 1
    for col in df.columns:
        m = _DIVERSITY.match(col)
        if m and m["k"] != "1":
            df.loc[one & df[col].isna(), col] = 0.0
    return df


def by_seed(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean over the explained instances, per (dataset, model, method, seed, budget)."""
    df = _single_cf_diversity_is_zero(summary)
    metrics = [c for c in df.columns if c not in NOT_METRICS and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(KEYS[:3] + ["seed", "budget"], sort=True)
    out = g[metrics].mean(numeric_only=False).astype(float)
    out.insert(0, "n_instances", g.size())
    return out.reset_index()


def table(seeds: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds, one row per metric, rule and k."""
    metrics = [c for c in seeds.columns if c not in NOT_METRICS]
    long = seeds.melt(id_vars=KEYS + ["seed"], value_vars=metrics, var_name="column")
    g = long.groupby(KEYS + ["column"], sort=True)["value"]
    out = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=1), "n_seeds": g.count()}).reset_index()
    parsed = out["column"].map(parse_metric)
    out.insert(4, "metric", [p[0] for p in parsed])
    out.insert(5, "rule", [p[1] for p in parsed])
    out.insert(6, "k", pd.array([p[2] for p in parsed], dtype="Int64"))
    return out[out["n_seeds"] > 0].drop(columns="column").reset_index(drop=True)


def read_summaries(run_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(run_dir, "summary").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no summary files in {run_dir}/summary")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def write(run_dir: str | Path) -> dict[str, Path]:
    """Write <run_dir>/aggregate/by_seed.csv and table.csv; return their paths."""
    out = Path(run_dir, "aggregate")
    out.mkdir(parents=True, exist_ok=True)
    seeds = by_seed(read_summaries(run_dir))
    paths = {"by_seed": out / "by_seed.csv", "table": out / "table.csv"}
    seeds.to_csv(paths["by_seed"], index=False, float_format="%.6g")
    table(seeds).to_csv(paths["table"], index=False, float_format="%.6g")
    return paths
