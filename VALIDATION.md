# Validation and reproduction

The benchmark outcome is agreement with the four quadrants of the original 36-item ECR. The
cut-offs are the development medians of the two continuous scores. Results are for a research
questionnaire estimator. Neither the cut-offs nor the categories establish clinical status.

## Held-out English benchmark

The original OpenPsychometrics split uses 37,127 records for training and 9,282 for test (`seed=42`).
Item selection, score cut-offs, fixed-form regression and adaptive calibration use only training
records. The app ships with models refitted on all 46,409 eligible development responses.

| Method | Stopping threshold | Agreement | Mean items |
|---|---:|---:|---:|
| ECR-S subscale means | — | 80.5% | 12 |
| ECR-S items with ridge | — | 80.7% | 12 |
| ECR-Lite fixed ridge | — | 83.6% | 12 |
| Gaussian CAT | 80% | 82.8% | 6.00 |
| Ordinal IRT CAT | 80% | 80.5% | 6.28 |
| Gaussian CAT | 90% | 89.7% | 8.79 |
| Ordinal IRT CAT | 90% | 86.9% | 8.96 |
| Gaussian CAT | 95% | 94.1% | 11.38 |
| Ordinal IRT CAT | 95% | 91.6% | 11.91 |

The ECR-S item order is `Q33 Q18 Q11 Q26 Q35 Q16 Q17 Q22 Q27 Q32 Q13 Q6`, with four
reverse-keyed items (`Q33 Q35 Q22 Q27`). Verify the list in the note to Table 2 of
[Wei et al. (2007)](https://www.researchgate.net/publication/6391926_The_Experiences_in_Close_Relationship_Scale_ECR-Short_Form_Reliability_Validity_and_Factor_Structure)
and the [development question bank](data/questions.json). The direct baseline averages six items
per dimension and applies the full-form training cut-offs. The ridge baseline controls for the
estimation method while changing the item set. These are retrospective 5-point comparisons of
the ECR-S items, originally studied on a 7-point response scale.

The ordinal engine implements a logistic graded-response model per dimension, calibrated by
marginal maximum likelihood with 31 normal quadrature nodes. Its probabilities integrate over
the latent trait. Unanswered items contribute posterior-predictive score moments. A
continuity-corrected approximation estimates the probability of crossing each full-score cut-off
when more than two items remain on the dimension. The engine asks the question with the largest
expected variance reduction on the less certain dimension. Its stopping threshold applies to
each marginal side separately and its quadrant probabilities use independence between the two
dimensions. See [Samejima's graded-response model](https://doi.org/10.1002/j.2333-8504.1968.tb00153.x).

Reproduce the benchmark with `python evaluate.py holdout`. The [aggregate report](reports/short_forms.json)
includes Wilson intervals, macro-F1, calibration error, score MAE and test-length quantiles. The
adaptive runs replay answers from complete questionnaires and cannot measure order effects.

## Stopping goals and the change rule

`python evaluate.py goals` compares stopping on style certainty alone (quick) with also requiring a standard deviation
of at most 0.3 on both scores (precise). It uses the Gaussian engine on the same held-out split and writes the
[aggregate report](reports/stopping_goals.json). In the Gaussian engine the ranges do not depend on the answers, so only
the style condition makes the length differ between people.

`python reliability.py` also checks the rule that compares two saved results. It simulates 2,000 people from the shipped
item response model, gives them the test twice and counts flags with and without a true shift
(`change_rule` in the [report](reports/reliability.json)). The simulation assumes independent answers given the trait.
Memory of earlier answers and real test-retest intervals need prospective data.

## Independent Pittsburgh comparison

Two intake cohorts from [Pilkonis (2018), University of Pittsburgh](https://d-scholarship.pitt.edu/id/eprint/35398)
used the revised 7-point ECR (ECR-R). The codebooks support matching 19 original items by wording
and polarity. Both frozen English CAT engines select from those items, with 7-point inputs mapped to
the nearest 5-point category. The reference is the rank of the ECR-R continuous scores. The main
comparison uses the 17 nonoverlapping revised items so the same answers do not appear in both the
prediction and the reference. The report also includes the full ECR-R subscale correlations.

| Cohort | Complete intake records | Engine | Mean items | Anxiety ρ | Avoidance ρ |
|---|---:|---|---:|---:|---:|
| Emotion and Interpersonal Functioning | 150 | Gaussian | 9.95 | .839 | .645 |
| Emotion and Interpersonal Functioning | 150 | IRT | 8.22 | .798 | .581 |
| Interpersonal Functioning | 118 | Gaussian | 10.56 | .747 | .727 |
| Interpersonal Functioning | 118 | IRT | 10.09 | .767 | .718 |

These are convergence estimates across instruments. Direct validation of four-quadrant agreement
still needs a compatible independent ECR cohort. Use the same original 36 statements and raw 1–5
or 1–7 values in columns `Q1` through `Q36`. The evaluator retains native-scale scoring for the
7-point reference, normalizes it to the 5-point scale and maps model inputs to integers. Report
the original wording, collection protocol, cohort and response scale alongside the results.

```bash
python evaluate.py external --csv data/local/independent.csv --source "Study or cohort citation" --categories 5
```

To reproduce the [Pittsburgh aggregate report](reports/pitt_cross_form.json), download the
`Emotion_and_Interpersonal_Functioning_ECR_final.sav` and `Interpersonal_Functioning_ECR_final.sav`
files from the repository record and place them in `data/local/` with the names used below.

```bash
python -m pip install pyreadstat
python evaluate_pitt.py --emotion data/local/pitt-emotion.sav --interpersonal data/local/pitt-interpersonal.sav
```

To estimate order effects prospectively, recruit a cohort with the same inclusion criteria across
conditions and randomize which administration comes first. Compare actual adaptive administration
and full-form administration against the retrospective replay. Record agreement, completion length,
dropout, administration order, and elapsed time. Predefine the primary endpoint and any repeat-test
interval before examining results.

## Association with outside outcomes

The [aggregate report](reports/external_validation.json) covers three datasets, all CC BY 4.0. Place the files here:

| File | Source |
|---|---|
| `data/local/joeng/joeng.xls` | `mmc2.xls` from [Joeng et al. (2017)](https://doi.org/10.1016/j.dib.2017.06.006) |
| `data/local/shiota/shiota.sav` | `CopingCOVID_Study2_completedataset_8.26.21 FINAL.sav` from [Zenodo](https://zenodo.org/records/23890112) |
| `data/local/bath/scores.xlsx` | `Total cleaned scores for each questionnaire.xlsx` from the [University of Bath](https://researchdata.bath.ac.uk/938) |

```bash
python -m pip install pyreadstat xlrd openpyxl
python validate_external.py
```

Correlations have percentile bootstrap intervals (2,000 draws). Explained variance is out of fold, 5 folds repeated
20 times. Style cut-offs are the medians of each training fold. The interval for the advantage of scores over styles
is an in-sample bootstrap, where the styles have one more parameter, so it leans slightly towards the styles.

**Scoring note for the Bath file.** The archived `Avoidance` and `Anxiety` columns are exact sums of `Q41_1`-`Q41_6`
and `Q41_7`-`Q41_9`. By their wording, the Q41 items are the disorganised-attachment scale, and the ECR-RS items are
`Q10_1`-`Q10_9`. The script therefore scores ECR-RS from the raw Q10 answers. It also treats `Q41_1`-`Q41_4` as already
reversed: this gives an alpha of .86, against -.40 for the values as stored.

## Persian field study

The first-pass Persian wording is in [questions.fa.json](data/questions.fa.json). The published
[Panaghi et al. study of ECR in Iran](https://fileserver-az.core.ac.uk/download/pdf/33096059.pdf)
reports data on a **7-point** full form. This app's draft uses **5** options. The published findings
do not establish the performance of this wording, response scale, or adaptive policy.

1. Use the `Q1`–`Q36` IDs to align the English and Persian banks. Have an independent bilingual reviewer
   back-translate the Persian wording without seeing the English source. Review semantic differences and
   reverse-keyed items with Persian-speaking participants before freezing the wording. See the
   [ITC adaptation guidelines](https://www.intestcom.org/page/14).
2. Use the 36-item Persian pilot with a consistent wording and response scale. Each download is an
   optional CSV with one participant's raw answers. Combine consenting participants' records into a
   calibration CSV and reserve a separate cohort for confirmation. Keep participant records in `data/local/`
   or outside the repository. The analyses need no names or contact information.
3. Run the study command. It reports Cronbach's alpha with bootstrap intervals, item–rest correlations,
   exploratory two-factor loadings from rank-transformed responses and parallel analysis. With a distinct
   evaluation cohort, it also compares a locally selected fixed form and IRT CAT with the full Persian form
   using cut-offs fit on the calibration cohort. Review factor structure and local sample coverage before
   interpreting those cut-offs. For formal confirmation, use a prespecified ordinal CFA model on a new sample.

```bash
python study_fa.py --calibration data/local/fa-calibration.csv --categories 5
python study_fa.py --calibration data/local/fa-calibration.csv --evaluation data/local/fa-confirmation.csv --categories 5
```

The checked-in release has no results from an independent review of the translation or a local Persian
response cohort. Therefore the full-form Persian pilot presents the two scores and does not assign a style.
