"""Independent cross-form check on the Pittsburgh ECR-R intake data (optional pyreadstat)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import cat
import irt
from evaluate import IRT_PATH, adaptive_predictions, write_json
from model import ANXIETY, AVOID, ITEMS
from train import MODEL_PATH, SEED

SOURCE = "https://d-scholarship.pitt.edu/id/eprint/35398"
# Only unchanged or trivially reworded items in both intake codebooks. Other shared
# numbers refer to different statements and are reserved for the external criterion.
SHARED = tuple(f"Q{i}" for i in (1, 3, 4, 6, 7, 9, 10, 13, 15, 16, 19, 21, 22, 23, 25, 26, 27, 29, 33))
PITT_REVERSED = [f"Q{i}" for i in (2, 3, 5, 11, 15, 17, 19, 22, 25, 27, 29, 31, 33, 35)]


def cohort(path):
    columns = {f"LA{10210 + i}": item for i, item in enumerate(ITEMS)}
    raw = pd.read_spss(path, usecols=list(columns), convert_categoricals=False).rename(columns=columns)
    valid = raw.isin(range(1, 8)).all(axis=1)
    keyed = raw.loc[valid, ITEMS].copy()
    if len(keyed) < 3:
        raise ValueError(f"{path} has too few complete intake responses.")
    answers = np.floor(1.5 + (keyed[list(SHARED)] - 1) * 4 / 6).astype(int)
    keyed[PITT_REVERSED] = 8 - keyed[PITT_REVERSED]
    references = {
        "full_revised_subscale": np.column_stack([keyed[items].mean(axis=1) for items in (ANXIETY, AVOID)]),
        "nonoverlapping_revised_items": np.column_stack([
            keyed[[item for item in items if item not in SHARED]].mean(axis=1) for items in (ANXIETY, AVOID)]),
    }
    return answers, references, int((~valid).sum())


def correlation(left, right, samples):
    rho = float(spearmanr(left, right).statistic)
    a = rankdata(left[samples], axis=1)
    b = rankdata(right[samples], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    draws = (a[denominator > 0] * b[denominator > 0]).sum(axis=1) / denominator[denominator > 0]
    return {"spearman_rho": rho, "bootstrap_ci95": np.quantile(draws, (0.025, 0.975)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emotion", type=Path, required=True)
    parser.add_argument("--interpersonal", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/pitt_cross_form.json"))
    args = parser.parse_args()
    bundle = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    ordinal = irt.ItemBank.load(IRT_PATH)
    factories = {"gaussian_cat": lambda: cat.AdaptiveTest(bundle["cat"], available_items=SHARED),
                 "irt_cat": lambda: irt.AdaptiveTest(ordinal, available_items=SHARED)}
    report = {"source": SOURCE, "assessment": "Convergent sensitivity check using ECR-R, not ECR accuracy",
              "intake_only": True, "stopping_certainty": 0.9, "shared_items": SHARED, "cohorts": {}}
    rng = np.random.default_rng(SEED)
    for name, path in (("emotion_and_interpersonal_functioning", args.emotion),
                       ("interpersonal_functioning", args.interpersonal)):
        raw, references, excluded = cohort(path)
        boot = rng.integers(len(raw), size=(1000, len(raw)))
        results = {}
        for mode, factory in factories.items():
            scores, used, _ = adaptive_predictions(factory, raw)
            results[mode] = {"mean_items": float(used.mean()), "correlations": {
                reference: {dim: correlation(scores[:, i], values[:, i], boot)
                            for i, dim in enumerate(("anxiety", "avoidance"))}
                for reference, values in references.items()}}
        report["cohorts"][name] = {"n": len(raw), "excluded": excluded, "results": results}
    write_json(args.output, report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
