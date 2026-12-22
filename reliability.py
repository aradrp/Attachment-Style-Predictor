"""How stable is the result itself? Writes reports/reliability.json in under a minute.

The 94% headline is agreement with the full 36-item form. This script asks a different question:
would the full form give the same person the same style twice?
"""
import json

import numpy as np
from scipy.special import expit

import quality
from evaluate import IRT_PATH, write_json
from irt import DIMENSIONS, ITEM_INDEX
from model import ANXIETY, AVOID, ITEMS, REVERSED, ThresholdModel, to_label
from train import SEED, load, select_items, split


def simulated_repeat(parameters, correlation, n=100_000):
    """Two full administrations per simulated person, from the shipped item response model.

    The person is unchanged between them and items are independent given the trait.
    """
    rng = np.random.default_rng(SEED)
    traits = rng.multivariate_normal((0, 0), ((1, correlation), (correlation, 1)), n)
    slopes, intercepts = np.asarray(parameters["slopes"]), np.asarray(parameters["intercepts"])
    cuts = np.asarray(parameters["cuts"])

    def administer():
        scores = np.zeros((n, 2))
        for dim, items in enumerate(DIMENSIONS):
            for item in items:
                i = ITEM_INDEX[item]
                above = expit(slopes[i] * traits[:, dim, None] - intercepts[i])
                scores[:, dim] += 1 + (rng.random((n, 1)) < above).sum(axis=1)
        return scores / len(ANXIETY)

    first, second = administer(), administer()
    same = to_label(*first.T, *cuts) == to_label(*second.T, *cuts)
    distance = np.abs(first - cuts).min(axis=1)
    return {"n_simulated": n, "same_style": float(same.mean()),
            "score_r": [float(np.corrcoef(first[:, d], second[:, d])[0, 1]) for d in range(2)],
            "same_style_by_distance_from_nearest_cutoff": [
                {"range": [lo, hi], "share": float(m.mean()), "same_style": float(same[m].mean())}
                for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 5))
                for m in [(distance >= lo) & (distance < hi)]]}


def split_half(X, splits=100):
    """Agreement between random halves of real answers, then projected to the full length.

    Projection: Spearman-Brown reliability, then the chance that two equally reliable, normally
    distributed scores fall on the same side of the median, 1/2 + asin(r)/pi per dimension.
    """
    rng = np.random.default_rng(SEED)
    values = {dim: X[items].to_numpy(float) for dim, items in (("anxiety", ANXIETY), ("avoidance", AVOID))}
    same, reliabilities = [], []
    for _ in range(splits):
        halves, row = ([], []), []
        for matrix in values.values():
            order = rng.permutation(matrix.shape[1])
            a, b = matrix[:, order[:9]].mean(axis=1), matrix[:, order[9:]].mean(axis=1)
            r = np.corrcoef(a, b)[0, 1]
            row.append(2 * r / (1 + r))
            halves[0].append(a); halves[1].append(b)
        labels = [to_label(*half, *map(np.median, half)) for half in halves]
        same.append((labels[0] == labels[1]).mean())
        reliabilities.append(row)
    reliability = np.mean(reliabilities, axis=0)
    return {"n": len(X), "splits": splits, "same_style_between_18_item_halves": float(np.mean(same)),
            "spearman_brown_reliability": dict(zip(values, reliability.tolist())),
            "projected_same_style_full_form": float(np.prod(0.5 + np.arcsin(reliability) / np.pi))}


def careless_sensitivity(raw, X, anx, avo, y, tr, te, med_a, med_v, k=12):
    """Fixed-form accuracy when flagged training records are kept or dropped."""
    def dimension(item):
        return "anxiety" if item in ANXIETY else "avoidance"

    flagged = np.array([quality.is_careless(list(zip(ITEMS, row)), REVERSED, dimension)
                        for row in raw.to_numpy()])
    report = {"rule": f"{quality.THRESHOLD}+ identical answers in a row across opposite meanings",
              "flagged_train": float(flagged[tr].mean()), "flagged_test": float(flagged[te].mean())}
    for name, rows in (("trained_on_all", tr), ("trained_without_flagged", tr[~flagged[tr]])):
        items = select_items(X.iloc[rows], anx[rows], avo[rows], k)
        model = ThresholdModel(med_a, med_v).fit(X.iloc[rows][items], anx[rows], avo[rows])
        correct = model.predict(X.iloc[te][items]) == y[te]
        report[name] = {"accuracy_all_test": float(correct.mean()),
                        "accuracy_unflagged_test": float(correct[~flagged[te]].mean())}
    return report


def main():
    frame = load()
    X, anx, avo, y, tr, te, med_a, med_v = split(frame)
    parameters = json.loads(IRT_PATH.read_text(encoding="utf-8"))
    report = {"simulated_repeat": simulated_repeat(parameters, float(np.corrcoef(anx, avo)[0, 1])),
              "split_half": split_half(X),
              "careless_answers": careless_sensitivity(frame[ITEMS], X, anx, avo, y, tr, te, med_a, med_v)}
    write_json("reports/reliability.json", report)
    print("Wrote reports/reliability.json")


if __name__ == "__main__":
    main()
