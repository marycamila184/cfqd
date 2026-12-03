"""Aggregation of the per-instance summaries into the small tables that are versioned."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfqd.aggregate import by_seed, parse_metric, table


def _rows(**cols):
    base = dict(dataset="d", model="lr", method="m", seed=0, instance_id=[1, 2], budget=500)
    base.update(cols)
    return pd.DataFrame(base)


def test_by_seed_averages_the_instances_of_each_seed_and_budget():
    df = pd.concat([_rows(n_valid=[3, 5], dist_mean_at_10=[1.0, 3.0]),
                    _rows(seed=1, n_valid=[4, 4], dist_mean_at_10=[2.0, 2.0])])
    out = by_seed(df)
    assert list(out["seed"]) == [0, 1]
    assert list(out["dist_mean_at_10"]) == [2.0, 2.0]
    assert list(out["n_instances"]) == [2, 2]


def test_a_single_counterfactual_counts_as_zero_diversity_but_none_stays_missing():
    """Decision of 2026-11-29: a method that returns one counterfactual has diversity 0,
    not a missing value that would drop out of the mean. With no valid one it stays missing."""
    df = _rows(instance_id=[1, 2, 3], n_valid=[1, 0, 2],
               diversity_at_10=[np.nan, np.nan, 0.5], count_diversity_at_10_loss=[np.nan, np.nan, 0.25],
               diversity_at_1=[np.nan, np.nan, np.nan], diversity_clean_at_10_near=[np.nan, np.nan, 0.5])
    out = by_seed(df)
    assert out["diversity_at_10"].iloc[0] == pytest.approx(0.25)          # (0 + 0.5) / 2
    assert out["diversity_clean_at_10_near"].iloc[0] == pytest.approx(0.25)   # after cleanup too
    assert out["count_diversity_at_10_loss"].iloc[0] == pytest.approx(0.125)
    assert np.isnan(out["diversity_at_1"].iloc[0])                       # one pick: undefined


@pytest.mark.parametrize("col, expected", [
    ("dist_mean_at_10", ("dist_mean", "A", 10)),
    ("dist_mean_at_10_near", ("dist_mean", "B", 10)),
    ("count_diversity_at_5_loss", ("count_diversity", "C", 5)),
    ("diversity_clean_at_10_loss", ("diversity_clean", "C", 10)),
    ("validity", ("validity", "", None)),
])
def test_parse_metric_splits_the_rule_and_k_out_of_a_column_name(col, expected):
    assert parse_metric(col) == expected


def test_table_gives_the_mean_and_spread_over_seeds_in_long_format():
    seeds = pd.DataFrame(dict(dataset="d", model="lr", method="m", seed=[0, 1, 2], budget=500,
                              n_instances=20, validity=[0.8, 0.9, 1.0],
                              dist_mean_at_10_loss=[1.0, 2.0, 3.0]))
    out = table(seeds).set_index("metric")
    assert out.loc["dist_mean", "rule"] == "C" and out.loc["dist_mean", "k"] == 10
    assert out.loc["dist_mean", "mean"] == pytest.approx(2.0)
    assert out.loc["dist_mean", "std"] == pytest.approx(1.0)
    assert out.loc["validity", "n_seeds"] == 3
    assert "n_instances" not in out.index


def test_table_leaves_out_metrics_that_are_undefined_in_every_seed():
    seeds = pd.DataFrame(dict(dataset="d", model="lr", method="m", seed=[0, 1], budget=500,
                              n_instances=20, validity=[0.8, 0.9], diversity_at_1=[np.nan, np.nan]))
    assert list(table(seeds)["metric"]) == ["validity"]
