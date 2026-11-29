"""Counterfactual methods: DiCE's and MOC's genetic search, their QD replacements
(the GA's selection swapped for MAP-Elites or novelty search), and random search as
the sanity floor."""
from .base import CFResult, CounterfactualMethod
from .random_search import RandomSearch

BASELINES = ("random",)  # no selection at all: the sanity floor

__all__ = ["BASELINES", "CFResult", "CounterfactualMethod", "RandomSearch"]
