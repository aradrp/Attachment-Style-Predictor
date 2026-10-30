# ECR-Lite: Short & Adaptive Attachment-Style Questionnaire (ML)

Given a person's answers to a **short** questionnaire, this project predicts whether they are
**secure, anxious, avoidant or fearful-avoidant** in close relationships, with class probabilities.
It answers one question: **how few of the 36 ECR items are enough to reproduce the full test's verdict?**

- **Data:** ~51k anonymous respondents of the *Experiences in Close Relationships* (ECR) questionnaire,
  from [openpsychometrics.org](https://openpsychometrics.org/_rawdata/) (mirror: `haghish/openpsychometrics`).
  After removing missing/invalid rows: **46,409** respondents.
- **Fixed 12-item test:** 83.6% hold-out accuracy (5-fold CV: 83.4% +- 0.4) on 4 balanced classes (chance = 25%).
- **Adaptive test (new):** the next question depends on previous answers; the test stops when the result is clear.
  **94.1% accuracy with 11.4 questions on average** (vs. 82.6% for a fixed test of the same length),
  or 89.7% with 8.8 questions.

![adaptive vs fixed](reports/cat_vs_fixed.png)

## How the labels work
ECR measures two continuous dimensions: **anxiety** (even items) and **avoidance** (odd items),
after reverse-coding the positively worded items. A style is a quadrant:

| | low avoidance | high avoidance |
|---|---|---|
| **low anxiety** | secure | avoidant |
| **high anxiety** | anxious | fearful-avoidant |

Cut-offs are sample medians (anxiety 3.11, avoidance 2.44 on a 1-5 scale), so classes are balanced.
For evaluation the cut-offs are computed on the **training split only** (no leakage from test respondents).

## What exactly is predicted? (important)
The label is computed from all 36 items, so feeding all 36 items to a model only re-learns the scoring formula
(logistic regression reaches 100% - a trivial ceiling, not a result). The real question is
**how few questions reproduce the full test's verdict?** Items are chosen by forward selection on the
training data only (half anxiety, half avoidance items).

| Items used | Accuracy (5-fold CV) | Macro-F1 ridge | Macro-F1 logreg | Macro-F1 grad. boosting |
|---|---|---|---|---|
| Demographics only (age, gender, country) | 0.313 (hold-out) | 0.292 | - | - |
| 4 | 0.705 +- 0.004 | 0.702 | 0.703 | 0.702 |
| 6 | 0.740 +- 0.002 | 0.739 | 0.744 | 0.740 |
| 8 | 0.782 +- 0.005 | 0.782 | 0.785 | 0.782 |
| 10 | 0.810 +- 0.005 | 0.814 | 0.815 | 0.810 |
| **12 (deployed fixed test)** | **0.834 +- 0.004** | **0.836** | 0.838 | 0.833 |
| 18 | 0.879 +- 0.002 | 0.881 | 0.881 | 0.875 |

Fancy models give no gain over a simple linear model, so the deployed model is the interpretable one
(two ridge regressions for the anxiety/avoidance scores -> Gaussian-residual class probabilities).

## Adaptive test (CAT)
Anxiety and avoidance scores are linear functions of the items. Modelling the 36 items as multivariate Gaussian
(mean/covariance from the training data) gives an exact Gaussian posterior for both scores after every answer
(`cat.py`, cheap rank-1 updates). The policy:

1. ask about the dimension whose side of the cut-off is currently the most uncertain;
2. within it, ask the item that shrinks the score's posterior variance the most;
3. stop when both scores are on a known side of their cut-off with probability >= the chosen *precision*.

Hold-out results (9,282 respondents, simulated on their real answers; accuracy is vs. the full 36-item verdict):

| Precision | Mean questions | Median | 90th pct | Accuracy | Fixed test, same mean length |
|---|---|---|---|---|---|
| 80% | 6.0 | 5 | 10 | 0.828 | 0.740 |
| 85% | 7.2 | 5 | 13 | 0.862 | 0.766 |
| 90% | 8.8 | 6 | 17 | 0.897 | 0.793 |
| 95% | 11.4 | 9 | 21 | 0.941 | 0.826 |
| 98% | 14.0 | 12 | 25 | 0.970 | 0.849 |

The gain comes from *who* gets the extra questions: people far from a cut-off finish in 4-6 questions, borderline
people keep answering (at 90% precision, 1.7% need 30+ questions). Caveat: this is a simulation on complete
questionnaires; order/context effects of a truly adaptive administration are not captured.

## Further findings
- **Choosing items matters, but modestly.** 300 random 6+6 item sets reach 80.2% (5th-95th pct: 78.3-81.8%) vs 83.4% for
  the selected set; most of the accuracy comes from the *number* of items. Nine of the 12 selected items were chosen in every CV fold,
  the other three in 20-80% of folds (stable core, interchangeable tail).
- **Continuous scores are recovered well** by the 12 items: anxiety R^2 = 0.91 (MAE 0.19), avoidance R^2 = 0.93 (MAE 0.17).
- **Errors sit next to the cut-offs.** Accuracy is 53% when the true score is within 0.1 of a cut-off, 74% within 0.1-0.25,
  90% within 0.25-0.5, 98.6% at 0.5-1 and 100% beyond; 82% of all errors are within 0.25 of a cut-off
  (`reports/error_by_distance.png`). The labels, not the model, are the limiting factor.
- **Probabilities are well calibrated:** expected calibration error 0.010 (fixed 12) and 0.025 (adaptive 90%);
  see `reports/calibration.png`.
- **Subgroups:** accuracy of the fixed test is 83.2% (women) / 84.2% (men), 83.1-84.1% across age bands, 81.5-85.2% across
  the five largest countries (`reports/analysis.json`). This checks accuracy only, not measurement invariance.

## Run it
```bash
pip install -r requirements.txt
python train.py --k 12        # downloads data if missing, trains, evaluates, writes models/ecr_lite.json
python analysis.py            # CV, baselines, calibration, adaptive-test evaluation (~5 min)
streamlit run app.py          # interactive demo (adaptive and fixed mode)
pytest -q                     # tests
```
Change `--k` to trade accuracy for brevity in the fixed test. The model artifact is plain JSON (no pickle).

## Structure
```
model.py      scoring rules, labels, fixed-length ThresholdModel (JSON-serialisable)
cat.py        adaptive test (Gaussian posterior, item selection, stopping rule, simulator)
train.py      cleaning, item selection, model comparison, plots, export
analysis.py   CV, random baseline, calibration, error analysis, subgroups, adaptive evaluation
app.py        Streamlit demo
tests/        pytest suite (scoring, model, adaptive test, app smoke test); CI in .github/workflows
data/         ecr.csv, questions.json
models/       ecr_lite.json (fixed model + adaptive-test parameters)
reports/      metrics (results.json, analysis.json) and figures
```

## Limitations
- Self-selected online volunteers (mostly US/UK, mostly women); not representative of the population.
- Labels are median splits of continuous scores: people near a cut-off are inherently ambiguous (see error analysis).
- The model reproduces the *questionnaire's* verdict, not a clinical assessment. **Not a diagnostic tool.**
- Items are treated as continuous (Gaussian) rather than ordinal; an IRT model could be more precise.
- Attachment styles are not fixed and can change over time and across relationships.

## Next steps
- Persian translation of the items **with psychometric validation** (back-translation, reliability, factor structure on a Persian sample);
  the English-trained cut-offs and item choices must not be assumed to transfer.
- Compare against the published 12-item ECR-S (requires verifying the item mapping to this dataset's numbering).
- Validation on an independent sample, and an ordinal/IRT version of the adaptive test.
