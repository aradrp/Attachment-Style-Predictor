# ECR-Lite: Predicting Adult Attachment Style with Machine Learning

Given a person's answers to a **short** questionnaire, this project predicts whether they are
**secure, anxious, avoidant or fearful-avoidant** in close relationships, with class probabilities.

- **Data:** ~51k anonymous respondents of the *Experiences in Close Relationships* (ECR) questionnaire,
  from [openpsychometrics.org](https://openpsychometrics.org/_rawdata/) (mirror: `haghish/openpsychometrics`).
  After removing missing/invalid rows: **46,409** respondents.
- **Result:** with **12 of the 36 items**, hold-out accuracy is **83.6%** (macro-F1 0.836) on 4 balanced classes (chance = 25%).

## How the labels work
ECR measures two continuous dimensions: **anxiety** (even items) and **avoidance** (odd items),
after reverse-coding the positively worded items. A style is a quadrant:

| | low avoidance | high avoidance |
|---|---|---|
| **low anxiety** | secure | avoidant |
| **high anxiety** | anxious | fearful-avoidant |

Cut-offs are the sample medians (anxiety 3.11, avoidance 2.44 on a 1-5 scale), so classes are balanced.

## What exactly is predicted? (important)
The label is computed from all 36 items, so feeding all 36 items to a model only re-learns the scoring formula
(logistic regression reaches 100% - a trivial ceiling, not a result). The real question here is:
**how few questions are enough to reproduce the full test's verdict?**
Items are chosen by forward selection on the training split only (6 anxiety + 6 avoidance items).

| Items used | Accuracy | Macro-F1 (ridge) | Macro-F1 (logreg) | Macro-F1 (grad. boosting) |
|---|---|---|---|---|
| Demographics only (age, gender, country) | 0.311 | 0.289 | - | - |
| 4 | 0.704 | 0.705 | 0.706 | 0.702 |
| 6 | 0.742 | 0.742 | 0.742 | 0.742 |
| 8 | 0.788 | 0.788 | 0.789 | 0.784 |
| 10 | 0.814 | 0.814 | 0.815 | 0.811 |
| **12 (deployed)** | **0.836** | **0.836** | 0.835 | 0.832 |
| 18 | 0.879 | 0.879 | 0.882 | 0.875 |

Findings: demographics carry almost no signal; accuracy rises steadily with items; fancy models give no gain
over a simple linear model, so the deployed model is the interpretable one (two ridge regressions for the
anxiety/avoidance scores -> Gaussian-residual class probabilities).
Plots: `reports/f1_vs_items.png`, `reports/confusion_matrix.png`.

## Run it
```bash
pip install -r requirements.txt
python train.py --k 12        # downloads data if missing, trains, evaluates, saves models/ecr_lite.joblib
streamlit run app.py          # interactive demo
```
Change `--k` to trade accuracy for brevity.

## Structure
```
model.py     scoring rules, labels, ThresholdModel
train.py     cleaning, item selection, model comparison, plots, export
app.py       Streamlit demo
data/        ecr.csv, questions.json
reports/     metrics and figures
```

## Limitations
- Self-selected online volunteers (mostly US/UK, mostly women); not representative of the population.
- Labels are median splits of continuous scores: people near a cut-off are inherently ambiguous.
- The model reproduces the *questionnaire's* verdict, not a clinical assessment. **Not a diagnostic tool.**
- Attachment styles are not fixed and can change over time and across relationships.

## Ideas to extend
Computerized adaptive testing (pick the next question from previous answers), Persian translation of the items,
calibration analysis, SHAP on gradient boosting, validation on an independent ECR-R sample.
