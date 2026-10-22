"""Shared pieces: ECR scoring rules, labels and the model class."""
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Ridge

ITEMS = [f"Q{i}" for i in range(1, 37)]
AVOID = [f"Q{i}" for i in range(1, 37, 2)]   # odd items  -> attachment avoidance
ANXIETY = [f"Q{i}" for i in range(2, 37, 2)]  # even items -> attachment anxiety
REVERSED = {f"Q{i}" for i in (3, 15, 19, 22, 25, 27, 29, 31, 33, 35)}
CLASSES = ["secure", "anxious", "avoidant", "fearful-avoidant"]


def recode(X):
    """Likert 1-5 -> 'higher = more insecure' (reverse-keyed items flipped)."""
    X = X.copy()
    for c in X.columns:
        if c in REVERSED:
            X[c] = 6 - X[c]
    return X


def to_label(anx, avo, med_a, med_v):
    hi_a, hi_v = np.asarray(anx) > med_a, np.asarray(avo) > med_v
    return np.select([~hi_a & ~hi_v, hi_a & ~hi_v, ~hi_a & hi_v], [0, 1, 2], default=3)


class ThresholdModel:
    """Two ridge regressions (anxiety score, avoidance score) -> class probabilities.

    Class probabilities assume Gaussian residuals around each predicted score and
    use the same median cut-offs that define the labels.
    """

    def __init__(self, med_a, med_v):
        self.med_a, self.med_v = med_a, med_v

    def fit(self, X, anx, avo):
        self.ra, self.rv = Ridge(1.0).fit(X, anx), Ridge(1.0).fit(X, avo)
        self.sa = np.std(anx - self.ra.predict(X))
        self.sv = np.std(avo - self.rv.predict(X))
        return self

    def scores(self, X):
        return self.ra.predict(X), self.rv.predict(X)

    def predict_proba(self, X):
        a, v = self.scores(X)
        pa = norm.cdf((a - self.med_a) / self.sa)
        pv = norm.cdf((v - self.med_v) / self.sv)
        return np.c_[(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv]

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
