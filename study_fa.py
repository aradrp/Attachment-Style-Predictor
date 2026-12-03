"""Analyze real, independently collected Persian pilot and confirmation responses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

import irt
from evaluate import evaluate_adaptive, fit_fixed, read_responses, summarize, write_json
from model import ANXIETY, AVOID, ITEMS, recode, subscale_scores, to_label
from train import SEED, select_items

SUBSCALES = {"anxiety": ANXIETY, "avoidance": AVOID}


def alpha(values):
    n = values.shape[-1]
    item_variance = values.var(axis=-2, ddof=1).sum(axis=-1)
    total_variance = values.sum(axis=-1).var(axis=-1, ddof=1)
    ratio = np.full_like(total_variance, np.nan, dtype=float)
    np.divide(item_variance, total_variance, out=ratio, where=total_variance > 0)
    return n / (n - 1) * (1 - ratio)


def reliability(frame):
    rng = np.random.default_rng(SEED)
    n = len(frame)
    resamples = rng.integers(n, size=(500, n))
    report = {}
    for dim, items in SUBSCALES.items():
        values = frame[items].to_numpy(dtype=float)
        item_rest = {item: frame[item].corr(frame[items].sum(axis=1) - frame[item])
                     for item in items if frame[item].nunique() > 1}
        draws = alpha(values[resamples])
        draws = draws[np.isfinite(draws)]
        point = float(alpha(values))
        report[dim] = {"cronbach_alpha": point if np.isfinite(point) else None,
                       "bootstrap_ci95": np.quantile(draws, (0.025, 0.975)).tolist() if len(draws) else None,
                       "item_rest_r": {item: float(value) if np.isfinite(value) else None
                                       for item, value in item_rest.items()}}
    return report


def factor_structure(frame):
    """Exploratory two-factor loadings from standardized ranks and parallel analysis."""
    rank = frame.rank().to_numpy()
    spread = rank.std(axis=0)
    if len(frame) <= len(ITEMS) or np.any(spread == 0):
        return {"status": "unavailable: needs more complete cases than items and variation in every item"}
    rank = (rank - rank.mean(axis=0)) / spread
    observed = np.linalg.eigvalsh(np.corrcoef(rank, rowvar=False))[::-1]
    rng = np.random.default_rng(SEED)
    null = [np.linalg.eigvalsh(np.corrcoef(rng.permuted(rank, axis=0), rowvar=False))[::-1]
            for _ in range(200)]
    thresholds = np.quantile(null, 0.95, axis=0)
    flags = observed > thresholds
    leading = int(np.cumprod(flags).sum())
    fitted = FactorAnalysis(n_components=2, rotation="varimax", svd_method="lapack").fit(rank)
    return {"method": "Exploratory factor analysis on rank-standardized responses, Varimax",
            "parallel_analysis_leading_factors": leading, "observed_eigenvalues": observed.tolist(),
            "parallel_analysis_95th_percentile": thresholds.tolist(),
            "two_factor_loadings": dict(zip(ITEMS, fitted.components_.T.tolist())),
            "factor_fit_converged": bool(fitted.n_iter_ < fitted.max_iter)}


def validate(calibration_path, evaluation_path, categories, output):
    calibration, excluded = read_responses(calibration_path, categories)
    if len(calibration) < 3:
        raise ValueError("Reliability estimation needs at least three complete records.")
    keyed = recode(calibration, categories)
    report = {"language": "fa", "categories": categories, "n_calibration": len(keyed),
              "calibration_excluded": excluded, "reliability": reliability(keyed),
              "factor_structure": factor_structure(keyed), "status": "exploratory pilot"}
    if evaluation_path is not None:
        evaluation, excluded = read_responses(evaluation_path, categories)
        matches = pd.MultiIndex.from_frame(evaluation).isin(pd.MultiIndex.from_frame(calibration))
        if matches.any():
            raise ValueError("Calibration and evaluation contain matching response rows. Check cohort overlap.")
        local_scores = np.column_stack(subscale_scores(keyed))
        cuts = tuple(np.median(local_scores, axis=0))
        items = select_items(keyed, *local_scores.T, 12)
        _, fixed = fit_fixed(keyed, local_scores, cuts, items)
        eval_keyed = recode(evaluation, categories)
        scores = np.column_stack(subscale_scores(eval_keyed))
        labels = to_label(*scores.T, *cuts)
        values = eval_keyed[items]
        proba = fixed.predict_proba(values)
        bank = irt.ItemBank(irt.fit(keyed, cuts, categories))
        report["evaluation"] = {"n": len(evaluation), "excluded": excluded,
                                "reliability": reliability(eval_keyed) if len(evaluation) >= 3 else None,
                                "fixed_items": items, "sample_median_cuts": cuts,
                                "fixed": summarize(labels, scores, proba.argmax(axis=1),
                                                   np.column_stack(fixed.scores(values)),
                                                   np.full(len(values), len(items)), proba),
                                "irt_90": evaluate_adaptive(lambda: irt.AdaptiveTest(bank),
                                                            evaluation, labels, scores)}
    write_json(output, report)
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, help="A separate cohort with the same Persian wording")
    parser.add_argument("--categories", type=int, choices=(5, 7), default=5)
    parser.add_argument("--output", type=Path, default=Path("reports/fa_study.local.json"))
    args = parser.parse_args()
    validate(args.calibration, args.evaluation, args.categories, args.output)
