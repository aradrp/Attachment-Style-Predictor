"""How stable is the result itself? Writes reports/reliability.json in under a minute.

The 94% headline is agreement with the full 36-item form. This script asks a different question:
would the full form give the same person the same style twice?
"""
import json

import numpy as np
import pandas as pd
from scipy.special import expit

import cat
import quality
import report_card
from evaluate import IRT_PATH, MODEL_PATH, write_json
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


def change_rule(parameters, correlation, bundle, n=2000, shifts=(0.0, 0.5, 1.0)):
    """How often report_card.compare says "larger than normal noise" for simulated people.

    `shifts` move both traits by that many standard deviations between the two tests. At 0 nobody
    changed, so every flag is a false alarm. The rule aims at 5% per score.
    """
    rng = np.random.default_rng(SEED)
    slopes, intercepts = np.asarray(parameters["slopes"]), np.asarray(parameters["intercepts"])
    fixed = ThresholdModel.from_dict(bundle["model"])
    dims = np.array([0 if item in ANXIETY else 1 for item in ITEMS])
    index = [ITEM_INDEX[item] for item in ITEMS]
    reverse = np.array([item in REVERSED for item in ITEMS])

    def administer(traits):
        above = expit(slopes[index][None, :, None] * traits[:, dims, None] - intercepts[index][None])
        return 1 + (rng.random((len(traits), len(ITEMS), 1)) < above).sum(axis=2)

    def adaptive(keyed, max_sd):
        scores = []
        for row in np.where(reverse, 6 - keyed, keyed):
            test = cat.AdaptiveTest(bundle["cat"], 0.9, max_sd=max_sd)
            while not test.done:
                item = test.next_item()
                test.answer(item, int(row[ITEMS.index(item)]))
            post = test.posterior()
            scores.append((post["a"], post["v"]))
        return np.array(scores)

    def fixed_form(keyed):
        means = fixed.scores(pd.DataFrame(keyed, columns=ITEMS)[bundle["items"]])
        return np.stack([np.column_stack((mean, np.full(n, sd)))
                         for mean, sd in zip(means, (fixed.sa, fixed.sv))], axis=1)

    forms = {"precise": lambda k: adaptive(k, 0.3), "quick": lambda k: adaptive(k, None), "fixed": fixed_form}
    traits = rng.multivariate_normal((0, 0), ((1, correlation), (correlation, 1)), n)
    before = administer(traits)
    first = {name: form(before) for name, form in forms.items()}
    report = {"n_simulated": n, "flagged_by_trait_shift": {}}
    for shift in shifts:
        after = administer(traits + shift)
        report["flagged_by_trait_shift"][str(shift)] = {
            name: dict(zip(report_card.DIMENSIONS, _flagged(first[name], form(after)).mean(axis=0).tolist()))
            for name, form in forms.items()}
    return report


def _flagged(before, after):
    def card(scores):
        return {"instrument": "ecr", "language": "en", "scores": {"general": dict(zip(report_card.DIMENSIONS, scores))}}
    return np.array([[row["beyond_noise"] for row in report_card.compare(card(b), card(a))]
                     for b, a in zip(before, after)])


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
    spread = np.array([matrix.mean(axis=1).std() for matrix in values.values()])
    error = spread * np.sqrt(1 - reliability)
    return {"n": len(X), "splits": splits, "same_style_between_18_item_halves": float(np.mean(same)),
            "spearman_brown_reliability": dict(zip(values, reliability.tolist())),
            "standard_error_of_measurement": dict(zip(values, error.tolist())),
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
    correlation = float(np.corrcoef(anx, avo)[0, 1])
    bundle = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    report = {"simulated_repeat": simulated_repeat(parameters, correlation),
              "change_rule": change_rule(parameters, correlation, bundle),
              "split_half": split_half(X),
              "careless_answers": careless_sensitivity(frame[ITEMS], X, anx, avo, y, tr, te, med_a, med_v)}
    write_json("reports/reliability.json", report)
    print("Wrote reports/reliability.json")


if __name__ == "__main__":
    main()
