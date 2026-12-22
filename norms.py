"""Percentiles of the two ECR scores within the online development sample, by age band.

These describe people who chose to take this questionnaire online. They are not population norms.
Run `python norms.py` to rebuild models/norms.json without retraining the models.
"""
import json
from pathlib import Path

import numpy as np

PATH = Path(__file__).parent / "models/norms.json"
AGE_BANDS = ((13, 17), (18, 24), (25, 34), (35, 49), (50, 80))
N_ITEMS = 18
# A complete subscale mean is an integer sum from 18 to 90 divided by 18.
GRID = np.arange(N_ITEMS, 5 * N_ITEMS + 1) / N_ITEMS


def band_for(age):
    for lo, hi in AGE_BANDS:
        if age is not None and lo <= age <= hi:
            return f"{lo}-{hi}"
    return "all"


def _mid_ranks(scores):
    counts = np.bincount(np.rint(scores * N_ITEMS).astype(int) - N_ITEMS, minlength=len(GRID))
    return ((counts.cumsum() - counts / 2) / counts.sum()).round(5).tolist()


def build(age, anxiety, avoidance):
    """Aggregate mid-rank distributions. No individual record is stored."""
    age, anxiety, avoidance = map(np.asarray, (age, anxiety, avoidance))
    groups = {"all": np.ones(len(age), dtype=bool)}
    groups.update({f"{lo}-{hi}": (age >= lo) & (age <= hi) for lo, hi in AGE_BANDS})
    return {name: {"n": int(mask.sum()), "anxiety": _mid_ranks(anxiety[mask]),
                   "avoidance": _mid_ranks(avoidance[mask])}
            for name, mask in groups.items() if mask.any()}


def group_for(norms, age=None):
    band = band_for(age)
    return band if band in norms else "all"


def percentile(norms, dim, score, age=None):
    """Percent of the reference group below this score, from 1 to 99."""
    rank = np.interp(score, GRID, norms[group_for(norms, age)][dim])
    return int(np.clip(np.rint(100 * rank), 1, 99))


def save(norms, path=PATH):
    Path(path).write_text(json.dumps(norms) + "\n", encoding="utf-8")


def load(path=PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    import train
    from model import ITEMS, recode, subscale_scores

    frame = train.load()
    save(build(frame.age, *subscale_scores(recode(frame[ITEMS]))))
    print(f"Saved {PATH}")
