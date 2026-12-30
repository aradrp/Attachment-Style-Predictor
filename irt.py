"""Graded-response item response theory (IRT) for the original ECR items.

Fit one logistic graded-response model per dimension by marginal maximum
likelihood. In the CAT, predict the complete questionnaire's raw-score mean
and side of the cut-off, so both CAT engines use the same reference outcome.
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, ndtr

from model import ANXIETY, AVOID, CLASSES, ITEMS, REVERSED

DIMENSIONS = (ANXIETY, AVOID)
ITEM_INDEX = {item: index for index, item in enumerate(ITEMS)}
ITEM_DIMENSION = {item: dim for dim, items in enumerate(DIMENSIONS) for item in items}
GRID, WEIGHTS = hermgauss(31)
GRID *= np.sqrt(2)
WEIGHTS /= np.sqrt(np.pi)


def category_probabilities(slopes, intercepts):
    """P(Y=k | trait), with shape (item, quadrature node, category)."""
    above = expit(slopes[:, None, None] * GRID[None, :, None] - intercepts[:, None, :])
    prob = np.concatenate((1 - above[..., :1], -np.diff(above, axis=-1), above[..., -1:]), axis=-1)
    return prob, above


def _fit_dimension(values, categories):
    # One-hot responses allow likelihoods and expected counts to be computed in batches.
    patterns, frequency = np.unique(values, axis=0, return_counts=True)
    design = np.eye(categories)[patterns - 1].reshape(len(patterns), -1)
    counts = (design.T @ frequency).reshape(-1, categories) + 0.5
    cuts = -np.log(1 / (counts.cumsum(1)[:, :-1] / counts.sum(1, keepdims=True)) - 1)
    start = np.column_stack((np.ones(len(cuts)), cuts[:, 0], np.log(np.diff(cuts, axis=1))))
    bounds = [(0.15, 5), (-15, 15), *([(-5, 3)] * (categories - 2))]

    def unpack(flat):
        z = flat.reshape(-1, categories)
        gaps = np.exp(z[:, 2:])
        intercepts = z[:, 1, None] + np.column_stack((np.zeros(len(z)), gaps.cumsum(axis=1)))
        return z[:, 0], intercepts, gaps

    def loss(flat):
        slopes, intercepts, gaps = unpack(flat)
        prob, above = category_probabilities(slopes, intercepts)
        safe_prob = np.maximum(prob, 1e-14)
        log_prob = np.log(safe_prob).transpose(0, 2, 1).reshape(-1, len(GRID))
        joint = design @ log_prob + np.log(WEIGHTS)
        log_likelihood = logsumexp(joint, axis=1, keepdims=True)
        posterior = np.exp(joint - log_likelihood) * (frequency / len(values))[:, None]
        expected = (design.T @ posterior).reshape(-1, categories, len(GRID)).transpose(0, 2, 1)
        ratio = np.where(prob >= 1e-14, expected / safe_prob, 0)
        derivative = above * (1 - above) * np.diff(ratio, axis=2)
        slope_grad = -np.einsum("igc,g->i", derivative, GRID)
        cut_grad = derivative.sum(axis=1)
        gap_grad = np.cumsum(cut_grad[:, :0:-1], axis=1)[:, ::-1] * gaps
        gradient = np.column_stack((slope_grad, cut_grad.sum(axis=1), gap_grad))
        return -float(frequency @ log_likelihood[:, 0] / len(values)), gradient.ravel()

    result = minimize(loss, start.ravel(), jac=True, method="L-BFGS-B",
                      bounds=bounds * len(cuts), options={"maxiter": 200, "ftol": 1e-9})
    if not result.success:
        raise RuntimeError(f"Graded-response calibration failed: {result.message}")
    slopes, intercepts, _ = unpack(result.x)
    return slopes, intercepts


def fit(recoded, cuts, categories=5):
    """Fit a JSON-serializable model from complete, reverse-keyed responses."""
    values = recoded[ITEMS].to_numpy()
    if not len(values) or not np.isin(values, np.arange(1, categories + 1)).all():
        raise ValueError(f"IRT requires complete integer responses from 1 to {categories}.")
    counts = np.stack([(values == value).sum(axis=0) for value in range(1, categories + 1)])
    if (counts == 0).any():
        raise ValueError("Every response category must be observed for every item in calibration.")
    slopes = np.empty(len(ITEMS))
    intercepts = np.empty((len(ITEMS), categories - 1))
    for items in DIMENSIONS:
        indices = [ITEM_INDEX[item] for item in items]
        slopes[indices], intercepts[indices] = _fit_dimension(values[:, indices].astype(int), categories)
    return {"categories": categories, "cuts": list(map(float, cuts)), "slopes": slopes.tolist(),
            "intercepts": intercepts.tolist()}


class ItemBank:
    def __init__(self, parameters):
        self.categories = int(parameters["categories"])
        self.cuts = tuple(parameters["cuts"])
        self.values = np.arange(1, self.categories + 1)
        self.prob, _ = category_probabilities(np.asarray(parameters["slopes"]),
                                              np.asarray(parameters["intercepts"]))
        self.mean = self.prob @ self.values
        self.variance = np.maximum(self.prob @ (self.values ** 2) - self.mean ** 2, 0)
        self.indices = [np.array([ITEM_INDEX[item] for item in dim]) for dim in DIMENSIONS]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class AdaptiveTest:
    def __init__(self, bank, confidence=0.9, max_items=36, min_items=4, available_items=None, max_sd=None):
        if confidence is None and max_sd is None:
            raise ValueError("Set confidence or max_sd, or both.")
        self.bank = bank
        self.confidence, self.max_sd = confidence, max_sd
        available = set(ITEMS if available_items is None else available_items)
        self.available = np.array([item in available for item in ITEMS])
        self.max_items = min(max_items, int(self.available.sum()))
        self.min_items = min_items
        self.asked = []
        self.answers = {}
        self.weights = np.tile(WEIGHTS, (2, 1))
        self.observed = np.zeros(2, dtype=int)
        self.answered = np.zeros(len(ITEMS), dtype=bool)
        self.mean = np.array([bank.mean[indices].sum(axis=0) for indices in bank.indices])
        self.variance = np.array([bank.variance[indices].sum(axis=0) for indices in bank.indices])

    def answer(self, item, raw_value):
        if raw_value not in self.bank.values:
            raise ValueError("Answer must be a response category in the item bank.")
        index, dim = ITEM_INDEX[item], ITEM_DIMENSION[item]
        if self.answered[index]:
            raise ValueError(f"{item} has already been answered.")
        raw_value = int(raw_value)
        score = self.bank.categories + 1 - raw_value if item in REVERSED else raw_value
        self.weights[dim] *= np.maximum(self.bank.prob[index, :, score - 1], 1e-14)
        self.weights[dim] /= self.weights[dim].sum()
        self.mean[dim] += score - self.bank.mean[index]
        self.variance[dim] -= self.bank.variance[index]
        self.observed[dim] += score
        self.answered[index] = True
        self.asked.append(item)
        self.answers[item] = raw_value

    def _remaining(self, dim):
        indices = self.bank.indices[dim]
        return indices[~self.answered[indices]]

    def _side_probability(self, dim):
        n = len(DIMENSIONS[dim])
        threshold = int(np.floor(self.bank.cuts[dim] * n + 1e-9)) - self.observed[dim]
        remaining = self._remaining(dim)
        count = len(remaining)
        if threshold < count:
            return 1.0
        if threshold >= count * self.bank.categories:
            return 0.0
        # Exact near the end. Use a continuity-corrected conditional sum for longer tests.
        if count == 1:
            above = self.bank.prob[remaining[0], :, self.bank.values > threshold].sum(axis=0)
        elif count == 2:
            mask = self.bank.values[:, None] + self.bank.values > threshold
            above = np.einsum("gi,ij,gj->g", self.bank.prob[remaining[0]], mask,
                              self.bank.prob[remaining[1]])
        else:
            variance = np.maximum(self.variance[dim], 1e-12)
            above = ndtr((self.mean[dim] - self.observed[dim] - threshold - 0.5) / np.sqrt(variance))
        return float(np.clip(self.weights[dim] @ above, 0, 1))

    def certainty(self):
        sides = [self._side_probability(dim) for dim in range(2)]
        return min(max(p, 1 - p) for p in sides)

    def estimates(self):
        """(mean, standard deviation) of the two full-form scores."""
        means = (self.weights * self.mean).sum(axis=1)
        variances = (self.weights * (np.maximum(self.variance, 0) + (self.mean - means[:, None]) ** 2)).sum(1)
        return [(mean / len(items), np.sqrt(variance) / len(items))
                for mean, variance, items in zip(means, variances, DIMENSIONS)]

    def deviations(self):
        return tuple(sd for _, sd in self.estimates())

    def _style_open(self):
        return self.confidence is not None and self.certainty() < self.confidence

    def _scores_open(self):
        return self.max_sd is not None and max(self.deviations()) > self.max_sd

    @property
    def done(self):
        n = len(self.asked)
        return n >= self.max_items or (n >= self.min_items and not self._style_open() and not self._scores_open())

    def next_item(self):
        if self._scores_open() and not self._style_open():
            order = np.argsort([-sd for sd in self.deviations()], kind="stable")
        else:
            order = np.argsort([abs(self._side_probability(dim) - 0.5) for dim in range(2)])
        for dim in order:
            items = self._remaining(dim)
            items = items[self.available[items]]
            if not len(items):
                continue
            # Expected reduction in the variance of the complete subscale score.
            joint = self.bank.prob[items] * self.weights[dim, :, None]
            chance = joint.sum(axis=1)
            unobserved = self.mean[dim] - self.bank.mean[items]
            conditional_mean = (joint * unobserved[..., None]).sum(axis=1) / np.maximum(chance, 1e-14)
            conditional_mean += self.bank.values
            delta = conditional_mean - self.weights[dim] @ self.mean[dim]
            gain = (chance * delta ** 2).sum(axis=1)
            return ITEMS[items[gain.argmax()]]
        return None

    def result(self):
        estimates = self.estimates()
        pa, pv = (self._side_probability(dim) for dim in range(2))
        probabilities = np.array([(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv])
        return {"anxiety": estimates[0], "avoidance": estimates[1], "proba": probabilities,
                "label": CLASSES[probabilities.argmax()], "n_items": len(self.asked),
                "asked": list(self.asked), "certainty": min(max(pa, 1 - pa), max(pv, 1 - pv))}
