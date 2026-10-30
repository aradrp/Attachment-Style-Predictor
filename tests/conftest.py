import numpy as np
import pandas as pd
import pytest

from model import ANXIETY, AVOID, ITEMS, REVERSED, subscale_scores


@pytest.fixture(scope="session")
def synthetic():
    """Synthetic questionnaire: 2 independent latent traits -> 36 Likert items (1-5)."""
    rng = np.random.default_rng(0)
    n = 6000
    za, zv = rng.normal(size=n), rng.normal(size=n)
    recoded = np.empty((n, 36))
    for j, q in enumerate(ITEMS):
        z = za if q in ANXIETY else zv
        recoded[:, j] = 3 + 0.9 * z + rng.normal(scale=0.8, size=n)
    recoded = np.clip(np.rint(recoded), 1, 5)
    raw = recoded.copy()
    for j, q in enumerate(ITEMS):
        if q in REVERSED:
            raw[:, j] = 6 - raw[:, j]
    Xr = pd.DataFrame(recoded, columns=ITEMS)
    a, v = subscale_scores(Xr)
    return {"raw": raw, "recoded": Xr, "anx": a, "avo": v,
            "med_a": float(np.median(a)), "med_v": float(np.median(v))}
