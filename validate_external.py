"""Relate attachment scores to outcomes measured outside the ECR, in three public datasets.

    python -m pip install pyreadstat xlrd openpyxl
    python validate_external.py

Put the source files in data/local/ under the names in SOURCES. That folder is ignored by git.
Only aggregate results are written, to reports/external_validation.json.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

import ecr_rs
from evaluate import ECR_S, write_json
from model import ANXIETY, REVERSED
from study_fa import alpha
from train import SEED

SOURCES = {
    "joeng": ("joeng.xls", "https://doi.org/10.1016/j.dib.2017.06.006 (mmc2.xls)"),
    "shiota": ("shiota.sav", "https://zenodo.org/records/23890112 (CopingCOVID_Study2_completedataset)"),
    "bath": ("scores.xlsx", "https://researchdata.bath.ac.uk/938 (Total cleaned scores)"),
}
# Same wording and order as ECR_S in evaluate.py.
SHIOTA_ITEMS = ("REL_time_of_need", "REL_reassurance", "REL_pulling_back", "REL_get_close", "REL_reassurance2",
                "REL_scares_people_away", "REL_avoid_too_close", "REL_worry_abandoned", "REL_discuss_problems",
                "REL_frustrated", "REL_nervous_too_close", "REL_worry_care_as_much")
LONELINESS_REVERSED = (1, 5, 6, 9, 10, 15, 16, 19, 20)


def _mean(values):
    return values.mean(axis=1, skipna=False)


def score_joeng(frame):
    """Published scale means. Item answers are not in the archive."""
    return pd.DataFrame({"anxiety": frame["anxious_attachment"], "avoidance": frame["avoidant_attachment"],
                         "depression": frame["depression"], "trait_anxiety": frame["anxiety"],
                         "self_compassion": frame["self_compassion"]}).astype(float)


def shiota_items(frame):
    keyed = frame[list(SHIOTA_ITEMS)].set_axis(list(ECR_S), axis=1).astype(float)
    for item in REVERSED.intersection(ECR_S):
        keyed[item] = 8 - keyed[item]
    return {"anxiety": keyed[[item for item in ECR_S if item in ANXIETY]],
            "avoidance": keyed[[item for item in ECR_S if item not in ANXIETY]]}


def score_shiota(frame):
    """ECR-S means with DASS-21 distress and UCLA loneliness from the first weekly survey."""
    loneliness = frame[[f"lone{i}_w1" for i in range(1, 21)]].astype(float)
    for i in LONELINESS_REVERSED:
        loneliness[f"lone{i}_w1"] = 5 - loneliness[f"lone{i}_w1"]
    return pd.DataFrame({**{dim: _mean(values) for dim, values in shiota_items(frame).items()},
                         "distress": _mean(frame[[f"dass{i}_w1" for i in range(1, 22)]].astype(float)),
                         "loneliness": _mean(loneliness)})


def bath_items(frame):
    keyed = frame[[f"Q10_{i}" for i in range(1, 10)]].set_axis(list(ecr_rs.ITEMS), axis=1).astype(float)
    for item in ecr_rs.REVERSED:
        keyed[item] = 8 - keyed[item]
    return {"anxiety": keyed[list(ecr_rs.ANXIETY)], "avoidance": keyed[list(ecr_rs.AVOIDANCE)]}


def score_bath(frame):
    """ECR-RS for a romantic partner, scored from the raw answers.

    The archived 'Avoidance' and 'Anxiety' columns are sums of the disorganised-attachment
    answers (Q41), so they are not used. Q41_1 to Q41_4 are stored already reversed.
    """
    disorganised = frame[[f"Q41_{i}" for i in range(1, 10)]].astype(float)
    for i in range(1, 5):
        disorganised[f"Q41_{i}"] = 8 - disorganised[f"Q41_{i}"]
    return pd.DataFrame({**{dim: _mean(values) for dim, values in bath_items(frame).items()},
                         "disorganised": _mean(disorganised),
                         "aggression": frame["Total Agression"].astype(float) / 29})  # archive spelling


def _design(x, cuts=None):
    if cuts is None:
        return np.column_stack((np.ones(len(x)), x))
    high = x > cuts
    return np.column_stack((np.ones(len(x)), high, high.all(axis=1)))


def cross_validated_r2(x, y, repeats=20):
    """Out-of-fold variance explained by the two scores and by the four styles.

    Style cut-offs are the medians of each training fold.
    """
    predicted = {"scores": np.empty((repeats, len(y))), "styles": np.empty((repeats, len(y)))}
    folds = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=SEED).split(x)
    for i, (train, test) in enumerate(folds):
        for name, cuts in (("scores", None), ("styles", np.median(x[train], axis=0))):
            beta = np.linalg.lstsq(_design(x[train], cuts), y[train], rcond=None)[0]
            predicted[name][i // 5, test] = _design(x[test], cuts) @ beta
    total = ((y - y.mean()) ** 2).sum()
    return {name: float(1 - ((y - p) ** 2).sum(axis=1).mean() / total) for name, p in predicted.items()}


def _fit_r2(x, y, cuts=None):
    design = _design(x, cuts)
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return 1 - residual @ residual / ((y - y.mean()) ** 2).sum()


def relate(scored, outcome, draws=2000):
    data = scored[["anxiety", "avoidance", outcome]].dropna().to_numpy()
    x, y = data[:, :2], data[:, 2]
    rng = np.random.default_rng(SEED)
    correlations, gains = [], []
    for sample in rng.integers(len(data), size=(draws, len(data))):
        bx, by = x[sample], y[sample]
        correlations.append(np.corrcoef(np.column_stack((bx, by)), rowvar=False)[2, :2])
        gains.append(_fit_r2(bx, by) - _fit_r2(bx, by, np.median(bx, axis=0)))
    point = np.corrcoef(data, rowvar=False)[2, :2]
    interval = np.quantile(correlations, (0.025, 0.975), axis=0)
    return {"n": len(data),
            "correlation": {dim: {"r": float(point[i]), "bootstrap_ci95": interval[:, i].tolist()}
                            for i, dim in enumerate(("anxiety", "avoidance"))},
            "cross_validated_r2": cross_validated_r2(x, y),
            "in_sample_r2_gain_of_scores_over_styles_ci95": np.quantile(gains, (0.025, 0.975)).tolist()}


def summarize(scored, instrument, items=None):
    report = {"instrument": instrument, "n_records": len(scored),
              "anxiety_avoidance_r": float(scored.anxiety.corr(scored.avoidance)),
              "outcomes": {name: relate(scored, name) for name in scored.columns[2:]}}
    if items:
        report["cronbach_alpha"] = {dim: float(alpha(v.dropna().to_numpy())) for dim, v in items.items()}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/local"))
    parser.add_argument("--output", type=Path, default=Path("reports/external_validation.json"))
    args = parser.parse_args(argv)
    paths = {name: args.data / name / filename for name, (filename, _) in SOURCES.items()}
    missing = [f"  {paths[name]} from {source}" for name, (_, source) in SOURCES.items()
               if not paths[name].exists()]
    if missing:
        raise SystemExit("Missing source files, so no report was written:\n" + "\n".join(missing))
    joeng = pd.read_excel(paths["joeng"])
    shiota = pd.read_spss(paths["shiota"], convert_categoricals=False)
    bath = pd.read_excel(paths["bath"]).iloc[1:].reset_index(drop=True)  # row 1 repeats the question text
    report = {
        "note": "Associations in convenience samples. They do not support predicting health for one person.",
        "sources": {name: source for name, (_, source) in SOURCES.items()},
        "datasets": {
            "joeng": summarize(score_joeng(joeng), "ECR-R scale means, Korean students"),
            "shiota": summarize(score_shiota(shiota), "ECR-S, 7-point, US adults", shiota_items(shiota)),
            "bath": summarize(score_bath(bath), "ECR-RS for a romantic partner, 7-point, UK adults",
                              bath_items(bath)),
        }}
    write_json(args.output, report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
