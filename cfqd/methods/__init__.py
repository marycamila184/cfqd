"""Methods of the controlled comparison: GA family vs QD family, on one shared pipeline
(methods/_qd.py: same initialization, operators, fitness, validity rule and budget)."""
from .base import CFResult, CounterfactualMethod
from .genetic import GeneticSearch, GeneticSharing
from .map_elites import MapElites
from .moc import MocShared
from .novelty import NSLC, NoveltySearch
from .surprise import SurpriseSearch

GA_FAMILY = ("ga", "ga_sharing", "moc_shared")
QD_FAMILY = ("map_elites", "ns", "nslc", "surprise", "novelty_surprise")

__all__ = ["CFResult", "CounterfactualMethod", "GA_FAMILY", "GeneticSearch", "GeneticSharing", "MapElites",
           "MocShared", "NSLC", "NoveltySearch", "QD_FAMILY", "SurpriseSearch"]
