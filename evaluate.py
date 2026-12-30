"""Compare ECR-S, fixed ECR-Lite, and both adaptive engines against the full ECR."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import cat
import irt
from model import ANXIETY, AVOID, CLASSES, ITEMS, ThresholdModel, recode, subscale_scores, to_label
from train import MODEL_PATH, SEED, load, select_items, split

# Wei et al. (2007), Table 2 note. The project keeps the same original item IDs.
ECR_S = tuple(f"Q{i}" for i in (33, 18, 11, 26, 35, 16, 17, 22, 27, 32, 13, 6))
CONFIDENCES = (0.8, 0.9, 0.95)
IRT_PATH = MODEL_PATH.with_name("ecr_irt.json")


def read_responses(path, categories):
    """Load complete raw answers and track exclusions without reading other columns."""
    frame = pd.read_csv(path, usecols=ITEMS)[ITEMS].apply(pd.to_numeric, errors="coerce")
    valid = frame.isin(range(1, categories + 1)).all(axis=1)
    if not valid.any():
        raise ValueError(f"{path} has no complete rows with raw 1–{categories} responses.")
    return frame.loc[valid].astype(int).reset_index(drop=True), int((~valid).sum())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(truth, true_scores, predictions, scores, used, probabilities=None):
    accuracy = float((truth == predictions).mean())
    n = len(truth)
    z = 1.959964
    denominator = 1 + z ** 2 / n
    center = (accuracy + z ** 2 / (2 * n)) / denominator
    radius = z * np.sqrt((accuracy * (1 - accuracy) + z ** 2 / (4 * n)) / n) / denominator
    error = np.abs(true_scores - scores).mean(axis=0)
    report = {"accuracy": accuracy, "accuracy_ci95": [max(0., center - radius), min(1., center + radius)],
              "macro_f1": float(f1_score(truth, predictions, labels=range(len(CLASSES)),
                                        average="macro", zero_division=0)),
              "mean_items": float(np.mean(used)), "median_items": float(np.median(used)),
              "p90_items": float(np.quantile(used, 0.9)),
              "anxiety_mae": float(error[0]), "avoidance_mae": float(error[1])}
    if probabilities is not None:
        certainty = probabilities.max(axis=1)
        bins = np.minimum(((certainty - 0.25) / 0.075).astype(int), 9)
        gap = np.bincount(bins, weights=(truth == predictions) - certainty, minlength=10)
        report["ece"] = float(np.abs(gap).sum() / n)
    return report


def adaptive_predictions(factory, raw):
    index = {item: i for i, item in enumerate(raw.columns)}
    scores, used, probabilities = [], [], []
    for row in raw.to_numpy():
        test = factory()
        while not test.done:
            item = test.next_item()
            test.answer(item, row[index[item]])
        result = test.result()
        scores.append((result["anxiety"][0], result["avoidance"][0]))
        used.append(result["n_items"])
        probabilities.append(result["proba"])
    return np.asarray(scores), np.asarray(used), np.asarray(probabilities)


def evaluate_adaptive(factory, raw, truth, true_scores):
    scores, used, probabilities = adaptive_predictions(factory, raw)
    return summarize(truth, true_scores, probabilities.argmax(axis=1), scores, used, probabilities)


def compare(raw, true_scores, cuts, fixed, short, gaussian, ordinal, confidence_levels=CONFIDENCES):
    keyed = recode(raw)
    truth = to_label(*true_scores.T, *cuts)
    direct_scores = np.column_stack([keyed[[item for item in ECR_S if item in dimension]].mean(axis=1)
                                     for dimension in (ANXIETY, AVOID)])
    report = {"ecr_s_scored": summarize(truth, true_scores, to_label(*direct_scores.T, *cuts),
                                        direct_scores, [12] * len(raw))}
    for name, (items, model) in (("ecr_s_ridge", short), ("fixed_ridge", fixed)):
        values = keyed[list(items)]
        prob = model.predict_proba(values)
        report[name] = summarize(truth, true_scores, prob.argmax(axis=1),
                                 np.column_stack(model.scores(values)), [len(items)] * len(raw), prob)
    for name, make_test in (("gaussian_cat", lambda c: cat.AdaptiveTest(gaussian, confidence=c)),
                            ("irt_cat", lambda c: irt.AdaptiveTest(ordinal, confidence=c))):
        report[name] = {}
        for conf in confidence_levels:
            print(f"Evaluating {name} at {conf:.0%}", flush=True)
            report[name][str(conf)] = evaluate_adaptive(lambda: make_test(conf), raw, truth, true_scores)
    return report


def fit_fixed(keyed, scores, cuts, items):
    return items, ThresholdModel(*cuts).fit(keyed[list(items)], *scores.T)


def holdout(df, output):
    keyed, anx, avo, _, train, test, a, v = split(df)
    scores = np.column_stack((anx, avo))
    training = keyed.iloc[train]
    cuts = (a, v)
    items = select_items(training, *scores[train].T, 12)
    print("Calibrating graded-response model on the training split", flush=True)
    ordinal = irt.ItemBank(irt.fit(training, cuts))
    results = compare(df.iloc[test][ITEMS], scores[test], cuts,
                      fit_fixed(training, scores[train], cuts, items),
                      fit_fixed(training, scores[train], cuts, ECR_S),
                      cat.fit_params(training.to_numpy(), *cuts), ordinal)
    write_json(output, {"sample": "OpenPsychometrics ECR held-out split", "split_seed": SEED,
                        "n_train": len(train), "n_test": len(test), "cuts": cuts,
                        "ecr_s_items": ECR_S, "fixed_items": items, "results": results})


def _evaluate_goal(parameters, confidence, max_sd, raw, truth, scores):
    return evaluate_adaptive(lambda: cat.AdaptiveTest(parameters, confidence, max_sd=max_sd), raw, truth, scores)


def goals(df, output, max_sd=0.3):
    """Quick goal (style only) against the precise goal (style and score ranges), Gaussian engine."""
    keyed, anx, avo, truth, train, test, a, v = split(df)
    scores = np.column_stack((anx, avo))[test]
    parameters = cat.fit_params(keyed.iloc[train].to_numpy(), a, v)
    limits = {"quick": None, "precise": max_sd}
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {(name, confidence): pool.submit(_evaluate_goal, parameters, confidence, limit,
                                                df.iloc[test][ITEMS], truth[test], scores)
                for name, limit in limits.items() for confidence in CONFIDENCES}
        report = {name: {str(c): jobs[name, c].result() for c in CONFIDENCES} for name in limits}
    write_json(output, {"n_test": len(test), "max_sd_for_precise": max_sd, "results": report})


def external(df, path, source, categories, output):
    raw, excluded = read_responses(path, categories)
    if categories == 5:
        known_vectors = pd.MultiIndex.from_frame(df[ITEMS])
        matches = int(pd.MultiIndex.from_frame(raw).isin(known_vectors).sum())
        if matches > len(raw) / 2:
            raise ValueError("More than half of the responses exactly match the development dataset.")
    else:
        matches = None
    # Keep continuous 7-point reference scores before mapping the models' inputs to integers.
    scores = np.column_stack(subscale_scores(recode(raw, categories)))
    scores = 1 + (scores - 1) * 4 / (categories - 1)
    model_input = np.floor(1.5 + (raw - 1) * 4 / (categories - 1)).astype(int)
    bundle = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    model = ThresholdModel.from_dict(bundle["model"])
    ordinal = irt.ItemBank.load(IRT_PATH)
    cuts = (model.med_a, model.med_v)
    if ordinal.cuts != cuts:
        raise ValueError("Re-export the IRT model after changing the deployed cut-offs.")
    training = recode(df[ITEMS])
    training_scores = np.column_stack(subscale_scores(training))
    results = compare(model_input, scores, cuts, (bundle["items"], model),
                      fit_fixed(training, training_scores, cuts, ECR_S), bundle["cat"], ordinal)
    write_json(output, {"sample": source, "n_test": len(raw), "excluded": excluded,
                        "categories": categories, "exact_response_matches_to_development": matches,
                        "cuts_on_five_point_scale": cuts, "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    internal = commands.add_parser("holdout")
    internal.add_argument("--output", type=Path, default=Path("reports/short_forms.json"))
    stopping = commands.add_parser("goals")
    stopping.add_argument("--output", type=Path, default=Path("reports/stopping_goals.json"))
    export = commands.add_parser("export-irt")
    export.add_argument("--output", type=Path, default=IRT_PATH)
    independent = commands.add_parser("external")
    independent.add_argument("--csv", type=Path, required=True)
    independent.add_argument("--source", required=True, help="Independent cohort name or citation")
    independent.add_argument("--categories", type=int, choices=(5, 7), required=True)
    independent.add_argument("--output", type=Path, default=Path("reports/external.local.json"))
    args = parser.parse_args()
    df = load()
    if args.command == "holdout":
        holdout(df, args.output)
    elif args.command == "goals":
        goals(df, args.output)
    elif args.command == "external":
        external(df, args.csv, args.source, args.categories, args.output)
    else:
        keyed = recode(df[ITEMS])
        cuts = tuple(np.median(scores) for scores in subscale_scores(keyed))
        write_json(args.output, irt.fit(keyed, cuts))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
