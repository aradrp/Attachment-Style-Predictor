# ECR-Lite: Short & Adaptive Attachment-Style Questionnaire (ML)

Given a person's answers to a **short** questionnaire, this project estimates their **attachment anxiety**
and **avoidance** in close relationships, with uncertainty, and summarises them as a style
(secure, anxious, avoidant or fearful-avoidant). It started from one question: **how few of the 36 ECR items are enough to reproduce the full test's verdict?**

- **Data:** ~51k anonymous respondents of the *Experiences in Close Relationships* (ECR) questionnaire,
  from [openpsychometrics.org](https://openpsychometrics.org/_rawdata/) (mirror: `haghish/openpsychometrics`).
  After removing missing/invalid rows: **46,409** respondents.
- **Fixed 12-item test:** 83.6% hold-out accuracy (5-fold CV: 83.4% +- 0.4) on 4 balanced classes (chance = 25%).
- **Adaptive test:** each answer helps choose the next question. The **precise** goal (default) narrows both scores
  and takes about 13 questions. The **quick** goal stops once the style is clear, after about 9.
  At a 95% threshold, quick reaches **94.1% accuracy with 11.4 questions on average** (vs. 82.6% for a fixed test of the
  same length).
- **What 94% means:** agreement with the full 36-item form, not certainty about a person. The full form itself
  would give the same person the same style only about **77-79%** of the time ([details](#how-stable-is-a-style)).
- **Relationship map (ECR-RS):** nine questions each about mother, father, partner and best friend.

<img src="docs/app-result.png" alt="Result page: two scores with likely ranges, percentiles, and the style summary" width="640">

## What the result shows
1. **Two scores** from 1 to 5, each with a likely range (one standard deviation).
2. **Percentiles** among people who took this questionnaire online, optionally within the same age group
   (`models/norms.json`, English only). These are not population norms.
3. **A style as a short summary.** If either score has less than 80% certainty about its side of the cut-off, the app
   says "borderline" and names the two closest styles.
4. **A gentle note** after 8 or more identical answers in a row that include statements with opposite meanings.

5. **A result file to keep.** The person can download their scores and upload the file after a later test to see what
   changed. It holds no answers, and the app keeps no copy ([how changes are judged](#has-a-score-really-changed)).

The **ECR-RS** mode ([Fraley et al., 2011](https://labs.psychology.illinois.edu/~rcfraley/measures/relstructures.htm))
places each chosen relationship on one map. It gives no style or percentile, because this project has no reference
sample for it. The Persian wording is a draft translation that has not been validated.

## ECR-Lite update

The app now offers **Gaussian adaptive**, **ordinal IRT adaptive (experimental)**, and **fixed** tests.
Choose **فارسی** for a right-to-left pilot with all 36 translated items and optional CSV export. The
Persian short forms are research previews using the English calibration. The full-form Persian pilot
reports the two raw-scale scores without a style label.

On the same 9,282 OpenPsychometrics test records, the published ECR-S items achieved **80.5%** agreement
with the full form using subscale means. The project’s fixed test achieved **83.6%**. At a 95% stopping
threshold, Gaussian CAT achieved **94.1%** with **11.4** items, while IRT CAT achieved **91.6%** with
**11.9**. Gaussian CAT remains the default. See the [validation guide](VALIDATION.md) for the full
benchmark, the independent Pittsburgh ECR-R comparison, and the Persian study workflow.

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

![adaptive vs fixed](reports/cat_vs_fixed.png)

The gain comes from *who* gets the extra questions: people far from a cut-off finish in 4-6 questions, borderline
people keep answering (at 90% precision, 1.7% need 30+ questions). Caveat: this is a simulation on complete
questionnaires; order/context effects of a truly adaptive administration are not captured.

### Quick or precise?
The table above is the quick goal. It can stop early for people far from a cut-off, which leaves their scores rough.
The precise goal also requires a standard deviation of at most 0.3 on both scores
(`python evaluate.py goals`, same 9,282 respondents):

| Goal | Certainty | Mean questions | 90th pct | Mean score error | Style agreement |
|---|---|---:|---:|---:|---:|
| Quick | 90% | 8.8 | 17 | 0.280 | 89.8% |
| Quick | 95% | 11.4 | 21 | 0.242 | 94.2% |
| **Precise (app default)** | **90%** | **12.8** | **20** | **0.185** | **93.9%** |
| Precise | 95% | 14.4 | 23 | 0.172 | 96.6% |

Precise at 90% asks 1.4 more questions than quick at 95%. It gives the same style agreement and about 23% less score error. (Quick figures differ from older reports by two or three
people out of 9,282. Those were made before the library versions were pinned.)

## How stable is a style?
`python reliability.py` asks whether the full 36-item form would give the same person the same style twice.

| Estimate | Same style |
|---|---:|
| Two simulated full administrations, person unchanged (item response model) | 79.1% |
| Projected from random halves of real answers (n = 46,409) | 77.2% |
| Observed between two 18-item halves of real answers | 71.0% |

In the simulation, agreement is 59% for people within 0.25 points of a cut-off and 97% for those more than 0.5 away.
That is why the app leads with scores and has a "borderline" result. Both full-form figures are model-based
estimates. This project has no real repeat measurements.

### Has a score really changed?
The comparison calls a change larger than normal noise when it exceeds 1.96 standard errors of a difference. That
counts the measurement error of the full form (0.23 anxiety, 0.21 avoidance) and the uncertainty of each short test.
Simulated on 2,000 people who take the test twice:

| Between the two tests | Precise | Quick | Fixed 12 |
|---|---:|---:|---:|
| Nothing changed (false alarms) | 5% | 5% | 5% |
| Both traits rose by half a standard deviation | 12% | 7% | 14% |
| Both traits rose by one standard deviation | 32% | 16% | 37% |

False alarms are rare, but most real changes are missed, so "can be noise" never means "nothing changed". The app gives
no such verdict for the Persian wording or ECR-RS, because this project has no error estimate for them.

## Does it relate to anything outside the questionnaire?
`python validate_external.py` uses three public datasets. The last two columns show how much of the variation in each
outcome is explained out of sample.

| Dataset | Outcome | n | r with anxiety | r with avoidance | Two scores | Four styles |
|---|---|---:|---:|---:|---:|---:|
| [Korean students](https://doi.org/10.1016/j.dib.2017.06.006), ECR-R | Depression | 473 | .40 | .50 | 29.5% | 17.8% |
| | Trait anxiety | 473 | .41 | .50 | 30.0% | 17.5% |
| | Self-compassion | 473 | -.42 | -.49 | 30.0% | 20.6% |
| [US adults](https://zenodo.org/records/23890112), ECR-S | Distress (DASS-21) | 311 | .52 | .25 | 27.0% | 21.5% |
| | Loneliness | 310 | .46 | .51 | 36.5% | 22.5% |
| [UK adults](https://researchdata.bath.ac.uk/938), ECR-RS partner | Disorganised attachment | 149 | .61 | .45 | 40.6% | 32.5% |
| | Aggression | 149 | .42 | .14 | 12.9% | 15.2% |

The two scores explain more than the four styles for six of the seven outcomes. The advantage is clear for loneliness
and the three Korean outcomes. For distress, disorganised attachment and aggression its 95% interval includes zero,
and for aggression the styles did slightly better. These are group-level associations in
convenience samples. **They cannot tell one person whether they are depressed or lonely, and the app does not try.**

## Further findings
- **Careless answers barely matter for the model.** The rule flags 1.6% of training records. Dropping them leaves
  hold-out accuracy unchanged at 83.6%, so the shipped models keep them.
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

From the repository folder on Windows (PowerShell, Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the localhost URL printed by Streamlit. Both model files ship with the project. On macOS or Linux,
create the environment with `python3 -m venv .venv` and use `.venv/bin/python` in place of the Windows path.

After activating the environment, use these commands to run the checks or reproduce the analysis.

```bash
python -m pytest -q
python evaluate.py holdout
python evaluate.py goals
python evaluate.py export-irt
python train.py --k 12
python analysis.py
python reliability.py
python norms.py
```

`train.py` rebuilds the Gaussian and fixed models. `evaluate.py export-irt` rebuilds the IRT item bank.
Change `--k` to trade accuracy for brevity in the fixed test. Both model files use plain JSON.

Try the Gaussian and IRT engines in Adaptive mode, switch to Fixed, then switch to Persian. The
Persian pilot should show 36 right-to-left questions. Answering every item with the neutral option
should produce 3.00 for both scores and a one-row CSV with headers `Q1` through `Q36`.

## Structure
```
model.py      scoring rules, labels, fixed-length ThresholdModel (JSON-serialisable)
cat.py        adaptive test (Gaussian posterior, item selection, stopping rule, simulator)
norms.py      percentiles by age band
quality.py    careless-answer rule
report_card.py  downloadable result file and comparison with an earlier one
ecr_rs.py     ECR-RS items and scoring
irt.py        logistic graded-response calibration and ordinal adaptive engine
train.py      cleaning, item selection, model comparison, plots, export
analysis.py   CV, random baseline, calibration, error analysis, subgroups, adaptive evaluation
evaluate.py   ECR-S benchmark, quick vs precise goals, IRT export, compatible independent ECR evaluation
reliability.py    stability of the full-form style, change rule, effect of careless answers
validate_external.py  link to depression, loneliness and other outcomes in three public datasets
evaluate_pitt.py  independent, cross-form Pittsburgh ECR-R evaluation
study_fa.py   reliability, factor analysis, and cohort-based Persian calibration
app.py        bilingual Streamlit demo, ECR-RS map and Persian pilot
tests/        pytest suite (scoring, model, adaptive test, app smoke test); CI in .github/workflows
data/         development data and English/Persian question banks
models/       fixed/Gaussian model and ordinal IRT calibration
reports/      aggregate benchmark results and figures
```

## Limitations
- Self-selected online volunteers (mostly US/UK, mostly women); not representative of the population.
- Labels are median splits of continuous scores: people near a cut-off are inherently ambiguous (see error analysis).
- The model reproduces the *questionnaire's* verdict, not a clinical assessment. **Not a diagnostic tool.**
- The Gaussian engine treats items as continuous. The experimental IRT engine models ordered categories
  and has lower agreement at the tested thresholds on the current hold-out sample.
- Attachment styles are not fixed and can change over time and across relationships.

## Validation status

The ECR-S comparison and the independent cross-form Pittsburgh comparison have run. Exact external
agreement requires an independent dataset with the same original 36 ECR items. Evaluating order effects
requires prospective adaptive administration. Persian validation requires independent translation
review and item-level responses in Persian. The [validation guide](VALIDATION.md) has the data formats,
commands, and interpretation for each study.

## License
The code and documentation are under the [MIT License](LICENSE). It does not cover third-party material in `data/`:

- **Responses** (`ecr.csv`): published by [openpsychometrics.org](https://openpsychometrics.org/_rawdata/).
- **Questionnaire items**, including the draft Persian translations: the ECR (Brennan, Clark & Shaver, 1998) and the
  [ECR-RS](https://labs.psychology.illinois.edu/~rcfraley/measures/relstructures.htm) (Fraley et al., 2011) belong to
  their authors.

Check the original sources before reusing either.
