"""Counterfactual methods: DiCE's and MOC's genetic search, their QD replacements
(the GA's selection swapped for MAP-Elites or novelty search), and random search as
the sanity floor."""
from .base import CFResult, CounterfactualMethod
from .dice import SELECTIONS as DICE_SELECTIONS
from .dice import Dice
from .random_search import RandomSearch

DICE_METHODS = tuple(f"dice_{s}" for s in DICE_SELECTIONS)
BASELINES = ("random",)  # no selection at all: the sanity floor

__all__ = ["BASELINES", "CFResult", "CounterfactualMethod", "DICE_METHODS", "DICE_SELECTIONS", "Dice",
           "RandomSearch"]
