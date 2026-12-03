"""Shared pieces: ECR scoring rules, labels and the fixed-length model."""
import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Ridge

ITEMS = [f"Q{i}" for i in range(1, 37)]
AVOID = [f"Q{i}" for i in range(1, 37, 2)]   # odd items  -> attachment avoidance
ANXIETY = [f"Q{i}" for i in range(2, 37, 2)]  # even items -> attachment anxiety
REVERSED = {f"Q{i}" for i in (3, 15, 19, 22, 25, 27, 29, 31, 33, 35)}
CLASSES = ["secure", "anxious", "avoidant", "fearful-avoidant"]


def recode(X, categories=5):
    """Orient raw ECR responses so a higher score means greater insecurity."""
    X = X.copy()
    for c in X.columns:
        if c in REVERSED:
            X[c] = categories + 1 - X[c]
    return X


def subscale_scores(X_recoded):
    """Full-scale anxiety and avoidance scores (mean of the 18 items each)."""
    return X_recoded[ANXIETY].mean(axis=1).values, X_recoded[AVOID].mean(axis=1).values


def to_label(anx, avo, med_a, med_v):
    hi_a, hi_v = np.asarray(anx) > med_a, np.asarray(avo) > med_v
    return np.select([~hi_a & ~hi_v, hi_a & ~hi_v, ~hi_a & hi_v], [0, 1, 2], default=3)


def class_proba(a, v, sa, sv, med_a, med_v):
    """P(quadrant) when anxiety ~ N(a, sa), avoidance ~ N(v, sv), independent
    (the two scores are almost uncorrelated, r ~ -0.05, in the data)."""
    pa = norm.cdf((np.asarray(a) - med_a) / sa)
    pv = norm.cdf((np.asarray(v) - med_v) / sv)
    return np.c_[(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv]


class ThresholdModel:
    """Two ridge regressions (anxiety score, avoidance score) -> class probabilities.

    Class probabilities assume Gaussian residuals around each predicted score and
    use the same median cut-offs that define the labels.  After `fit` the model is
    plain numpy (no scikit-learn needed to predict) and serialises to a dict/JSON,
    so no pickle is required.
    """

    def __init__(self, med_a, med_v):
        self.med_a, self.med_v = med_a, med_v

    def fit(self, X, anx, avo):
        ra, rv = Ridge(1.0).fit(X, anx), Ridge(1.0).fit(X, avo)
        self.coef_a, self.b_a = ra.coef_.astype(float), float(ra.intercept_)
        self.coef_v, self.b_v = rv.coef_.astype(float), float(rv.intercept_)
        self.sa = float(np.std(anx - ra.predict(X)))
        self.sv = float(np.std(avo - rv.predict(X)))
        return self

    def scores(self, X):
        X = np.asarray(X, float)
        return X @ self.coef_a + self.b_a, X @ self.coef_v + self.b_v

    def predict_proba(self, X):
        a, v = self.scores(X)
        return class_proba(a, v, self.sa, self.sv, self.med_a, self.med_v)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def to_dict(self):
        return {"med_a": self.med_a, "med_v": self.med_v, "sa": self.sa, "sv": self.sv,
                "coef_a": self.coef_a.tolist(), "b_a": self.b_a,
                "coef_v": self.coef_v.tolist(), "b_v": self.b_v}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["med_a"], d["med_v"])
        m.sa, m.sv, m.b_a, m.b_v = d["sa"], d["sv"], d["b_a"], d["b_v"]
        m.coef_a, m.coef_v = np.array(d["coef_a"]), np.array(d["coef_v"])
        return m
