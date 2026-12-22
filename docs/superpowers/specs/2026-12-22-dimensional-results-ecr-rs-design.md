# Dimensional results, external validation and ECR-RS

Status: approved and implemented on 2026-12-22.

## Intent

Make ECR-Lite say something more accurate and more useful. Today the headline is one of four
styles, and the headline metric (94%) is agreement with the full 36-item form. The upgrade makes
the two continuous scores the main result, tests them against outcomes measured outside the ECR,
and adds a second questionnaire that covers mother, father, partner and best friend.

## Evidence behind it

Exploratory checks on 2026-12-22. The implementation must reproduce each number before it is published.

- Simulating two full 36-item administrations of the same person from the shipped IRT model gives
  the same style about 79% of the time. This is model-based and assumes the person has not changed.
- In 473 Korean students, the two scores explain about 29% of the variance in depression
  (cross-validated). The four styles explain about 16%.
- The share of people at or below an anxiety score of 3.0 rises from 36% at ages 13-17 to 62% at
  50-80, so one reference group for all ages is misleading.
- A quick neural network did not beat the Gaussian model (77.1% against 78.1% with 12 random items).

## Goals

1. **Result page (ECR).** Order: anxiety and avoidance with uncertainty, then percentile, then style
   as a short summary. If either score has less than 80% certainty about its side of the cut-off,
   the page says "borderline" and names the two closest styles instead of one.
2. **Percentiles.** Age is optional. With an age, compare within 13-17, 18-24, 25-34, 35-49 or 50-80.
   Without one, compare with everybody. Wording: "compared with people who took this test online",
   never "compared with the population". Persian mode shows no percentiles, because the reference
   sample answered in English.
3. **Reliability report.** Publish the repeat-administration estimate next to the 94% figure, with a
   split-half estimate from real answers as a second view. README explains both in plain words.
4. **External validation.** New `validate_external.py` and an aggregate JSON report:

   | Dataset | n | Attachment measure | Outcomes | Licence |
   |---|---:|---|---|---|
   | Joeng et al. 2017 (Korea) | 473 | ECR-R scale means | depression, anxiety, self-compassion | CC BY 4.0 |
   | Shiota & Vornlocher 2026 (US) | 313 | 12 ECR-S-style items | DASS-21, loneliness | CC BY 4.0 |
   | University of Bath 2021 (UK) | 149 | ECR-RS, 9 items | disorganised attachment, aggression | CC BY 4.0 |

   For each: correlations with bootstrap intervals, and cross-validated variance explained by two
   scores against four styles. Report results even if they are weak or contradict the Korean finding.
5. **ECR-RS mode.** Nine items for each chosen relationship, 1-5 scale. Avoidance is the mean of items
   1-6 with 1-4 reversed. Anxiety is the mean of items 7-9. The user picks which relationships to
   answer, so nobody has to answer about a parent they have lost or never knew. The result is one map
   with a point per relationship plus a table. No style, cut-off or percentile, since we have no
   reference sample for it.
6. **Careless answers.** Flag a run of 8 or more identical answers in a row when the run contains
   statements with opposite meanings on the same dimension. This flags 1.6% of training records; run
   length alone would flag 8.5%. The app shows a gentle note and still gives the result. A
   sensitivity analysis reports model accuracy with and without flagged training records.

## Non-goals

- No depression, anxiety or other health prediction for users. Outcomes are for validation only.
- No deep learning, no pooling of datasets with different scales, no change to the two adaptive engines.
- No multidimensional IRT, visual redesign or public deployment in this round.

## Anti-goals

- A result that sounds more certain than the data allows.
- Any participant-level external data in the repository. Only aggregate reports are committed.

## Approaches

- **A. Extend the current app with small modules (chosen).** Keeps the tests, engines and saved models.
  Streamlit limits the visual design.
- **B. Rebuild as a separate web front end and API.** Better design freedom, but most of the effort goes
  into a rewrite and none of the measurement problems are solved.
- **C. Train one new model on all datasets.** Sounds stronger, but the scales, wording and languages
  differ, and a more complex model showed no gain.

## Structure

- `norms.py`: age bands and percentile lookup. `train.py` writes `models/norms.json` as aggregate
  quantiles from all eligible records, matching how the shipped models are fitted.
- `quality.py`: the careless-answer rule, shared by the app and the analysis.
- `ecr_rs.py`: items, keying and scoring, no UI code. Text lives in `data/ecr_rs.json` and
  `data/ecr_rs.fa.json`.
- `validate_external.py`: reads files from `data/local/` (already ignored by git) and writes
  `reports/external_validation.json`.
- `reliability.py`: repeat-administration, split-half and careless-answer sensitivity results. Separate from
  `analysis.py`, which takes several minutes and would rewrite unrelated reports.
- `app.py`, `ui_text.py`: new mode and result page, English and Persian.

## Constraints

- Existing tests keep passing. New scoring, percentile and quality rules are written test-first.
- Downloads needed, each into `data/local/`:
  - `CopingCOVID_Study2_completedataset_8.26.21 FINAL.sav`, 793 kB, zenodo.org/records/23890112
  - `Total cleaned scores for each questionnaire.xlsx`, 69 kB, researchdata.bath.ac.uk/938
  - `ReadMe.docx`, 14 kB, and `Questionnaires Measures Used in This Study.docx`, 523 kB, same Bath page
- The Korean file is already on disk and is copied, not moved.
- Reading them needs `pyreadstat`, `xlrd` and `openpyxl`, listed as optional analysis dependencies.
- Work stays on `feat/dimensional-results-ecr-rs`. Pushing and opening a pull request need a separate yes.

## Calls made while writing, open to correction

- Shiota replaces Cassidy (2024). Cassidy is non-commercial, and its repository notes that 96% of
  respondents are unique on their demographics. Shiota is larger and includes depression and loneliness.
- The Persian ECR-RS wording is a draft translation and carries the same warning as the current pilot.
  Fraley's page invites translations. It gives no explicit licence for the items, so README cites the source.
- The parent questions follow Fraley's skip option, simplified to choosing relationships up front.

- The Bath archive's own avoidance and anxiety totals come from the wrong scale, so raw answers are scored instead.

## Done when

- All tests pass locally, old and new, and the app has been checked in a browser in both languages.
- Every number in README comes from a committed report that a script can regenerate.
