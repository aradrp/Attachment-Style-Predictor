"""ECR-RS: nine items per relationship (Fraley, Heffernan, Vicary & Brumbaugh, 2011).

Scoring: https://labs.psychology.illinois.edu/~rcfraley/measures/relstructures.htm
There is no local reference sample, so scores come without styles, cut-offs or percentiles.
"""
import json
from pathlib import Path

ITEMS = tuple(f"RS{i}" for i in range(1, 10))
AVOIDANCE, ANXIETY = ITEMS[:6], ITEMS[6:]
REVERSED = frozenset(ITEMS[:4])
TARGETS = ("mother", "father", "partner", "friend")
DATA = Path(__file__).parent / "data"


def dimension(item):
    return "avoidance" if item in AVOIDANCE else "anxiety"


def load_bank(language):
    name = "ecr_rs.fa.json" if language == "fa" else "ecr_rs.json"
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def score(answers, categories=5):
    """(anxiety, avoidance) for one relationship from raw answers."""
    missing = [item for item in ITEMS if answers.get(item) is None]
    if missing:
        raise ValueError(f"Missing answers: {', '.join(missing)}")
    keyed = {item: categories + 1 - answers[item] if item in REVERSED else answers[item] for item in ITEMS}
    return tuple(sum(keyed[item] for item in items) / len(items) for items in (ANXIETY, AVOIDANCE))
