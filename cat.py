"""Computerized adaptive test (CAT) for ECR attachment style.

Idea
----
Anxiety and avoidance scores are *linear* functions of the 36 (recoded) items:
score = mean of that subscale's 18 items. If the item vector is modelled as
multivariate Gaussian (mean mu, covariance S estimated from the training data),
then after observing some items the score has an exact Gaussian posterior
(mean, variance) that is updated with cheap rank-1 formulas.

Policy
------
* Ask about the dimension (anxiety / avoidance) whose side of the cut-off is
  currently the most uncertain.
* Within that dimension ask the unanswered item that shrinks the posterior
  variance of the score the most.
* Stop as soon as both dimensions are on a known side of their cut-off with
  probability >= `confidence` (or `max_items` is reached).

A second goal, `max_sd`, targets the scores instead of the style: ask about the
score with the wider range and stop when both standard deviations are at most
`max_sd`. Use `confidence=None` for this goal alone, or set both to need both.
In this Gaussian model the ranges do not depend on the answers, so the score
goal alone gives everybody the same questions. In `irt.py` they do depend on them.

People far from a cut-off finish after few questions; borderline people get
more questions -- which is exactly where extra questions help.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from model import ANXIETY, AVOID, CLASSES, ITEMS, REVERSED, class_proba

_IDX = {q: i for i, q in enumerate(ITEMS)}
A_IDX = np.array([_IDX[q] for q in ANXIETY])
V_IDX = np.array([_IDX[q] for q in AVOID])


def fit_params(X_recoded: np.ndarray, med_a: float, med_v: float) -> dict:
    """Estimate the Gaussian item model from recoded answers (n x 36)."""
    return {
        "mu": X_recoded.mean(axis=0),
        "cov": np.cov(X_recoded, rowvar=False),
        "med_a": float(med_a),
        "med_v": float(med_v),
    }


class AdaptiveTest:
    """Stateful adaptive test for one respondent.

    Usage:
        t = AdaptiveTest(params, confidence=0.9)
        while not t.done:
            q = t.next_item()          # e.g. "Q8"
            t.answer(q, raw_likert)    # raw 1-5 answer (not recoded)
        t.result()
    """

    def __init__(self, params: dict, confidence: float | None = 0.9, max_items: int = 36,
                 min_items: int = 4, reversed_items=None, available_items=None,
                 max_sd: float | None = None):
        if confidence is None and max_sd is None:
            raise ValueError("Set confidence or max_sd, or both.")
        self.reversed = set(REVERSED if reversed_items is None else reversed_items)
        self.mu = np.asarray(params["mu"], float).copy()
        self.S = np.asarray(params["cov"], float).copy()
        self.cut = {"a": params["med_a"], "v": params["med_v"]}
        self.available = set(ITEMS if available_items is None else available_items)
        self.confidence, self.min_items, self.max_sd = confidence, min_items, max_sd
        self.max_items = min(max_items, len(self.available))
        self.asked: list[str] = []
        self.answers: dict[str, int] = {}
        self._w = {"a": np.zeros(36), "v": np.zeros(36)}
        self._w["a"][A_IDX] = 1 / len(A_IDX)
        self._w["v"][V_IDX] = 1 / len(V_IDX)
        self._idx = {"a": A_IDX, "v": V_IDX}

    # ---- posterior of the two scores -------------------------------------
    def posterior(self):
        """{dim: (mean, sd)} for the anxiety ('a') and avoidance ('v') scores."""
        out = {}
        for d in "av":
            m = float(self._w[d] @ self.mu)
            var = float(self._w[d] @ self.S @ self._w[d])
            out[d] = (m, float(np.sqrt(max(var, 1e-12))))
        return out

    def _p_correct_side(self, d):
        m, sd = self.posterior()[d]
        return float(norm.cdf(abs(m - self.cut[d]) / sd))

    def certainty(self) -> float:
        """The smaller of the two marginal probabilities of being on the predicted side."""
        return min(self._p_correct_side("a"), self._p_correct_side("v"))

    def deviations(self) -> tuple[float, float]:
        """Standard deviations of the anxiety and avoidance estimates."""
        post = self.posterior()
        return post["a"][1], post["v"][1]

    def _style_open(self):
        return self.confidence is not None and self.certainty() < self.confidence

    def _scores_open(self):
        return self.max_sd is not None and max(self.deviations()) > self.max_sd

    @property
    def done(self) -> bool:
        n = len(self.asked)
        if n >= self.max_items:
            return True
        if n < self.min_items:
            return False
        return not self._style_open() and not self._scores_open()

    # ---- policy ----------------------------------------------------------
    def next_item(self) -> str | None:
        if len(self.asked) >= 36:
            return None
        if self._scores_open() and not self._style_open():
            sa, sv = self.deviations()
            d = "a" if sa >= sv else "v"
        else:
            pa, pv = self._p_correct_side("a"), self._p_correct_side("v")
            d = "a" if pa <= pv else "v"
        # if that dimension is exhausted, fall back to the other one
        cand = [i for i in self._idx[d] if ITEMS[i] in self.available and ITEMS[i] not in self.asked]
        if not cand:
            d = "v" if d == "a" else "a"
            cand = [i for i in self._idx[d] if ITEMS[i] in self.available and ITEMS[i] not in self.asked]
            if not cand:
                return None
        w = self._w[d]
        Sw = self.S @ w
        gain = np.array([Sw[i] ** 2 / max(self.S[i, i], 1e-9) for i in cand])
        return ITEMS[cand[int(gain.argmax())]]

    def answer(self, item: str, raw_value: int) -> None:
        """Register a raw 1-5 Likert answer for `item` (reverse-keying is handled here)."""
        x = 6 - raw_value if item in self.reversed else raw_value
        j = _IDX[item]
        s = self.S[:, j].copy()
        sjj = max(self.S[j, j], 1e-9)
        self.mu = self.mu + s / sjj * (x - self.mu[j])
        self.S = self.S - np.outer(s, s) / sjj
        self.mu[j] = x
        self.asked.append(item)
        self.answers[item] = int(raw_value)

    # ---- output ----------------------------------------------------------
    def class_proba(self) -> np.ndarray:
        post = self.posterior()
        return class_proba(post["a"][0], post["v"][0], post["a"][1], post["v"][1],
                           self.cut["a"], self.cut["v"])[0]

    def result(self) -> dict:
        post = self.posterior()
        p = self.class_proba()
        return {
            "anxiety": post["a"], "avoidance": post["v"],
            "proba": p, "label": CLASSES[int(p.argmax())],
            "n_items": len(self.asked), "asked": list(self.asked),
        }


def simulate(params: dict, raw_answers: np.ndarray, confidence: float,
             max_items: int = 36, min_items: int = 4):
    """Run the CAT on full response vectors (n x 36, raw 1-5).

    Returns (predicted class (n,), number of items used (n,), class proba (n, 4)).
    """
    preds, used, probas = [], [], []
    for row in raw_answers:
        t = AdaptiveTest(params, confidence, max_items, min_items)
        while not t.done:
            q = t.next_item()
            if q is None:
                break
            t.answer(q, int(row[_IDX[q]]))
        p = t.class_proba()
        preds.append(int(p.argmax())); used.append(len(t.asked)); probas.append(p)
    return np.array(preds), np.array(used), np.array(probas)
