# Dimensional results and ECR-RS Implementation Plan

**Goal:** Make the two continuous scores the main result, validate them on outside data, and add ECR-RS.

**Architecture:** Three small UI-free modules (`norms.py`, `quality.py`, `ecr_rs.py`), two report
scripts (`reliability.py`, `validate_external.py`), then the Streamlit app on top.

**Tech stack:** Existing pins. Optional for reports only: pyreadstat, xlrd, openpyxl.

**Spec:** `docs/superpowers/specs/2026-12-22-dimensional-results-ecr-rs-design.md`

**Execution:** native, in one session, test-first. Changes stay uncommitted until the owner asks.

## Global constraints

- Existing tests keep passing. Only aggregate results are written outside `data/local/`.
- Percentiles are English-only. ECR-RS never shows a style, cut-off or percentile.
- "Borderline" means the lower side-of-cut-off certainty is under 0.8.

## Review focus

- Age outside 13-80 or empty: fall back to the all-ages group, never fail.
- Estimated scores outside 1-5: percentiles stay within 1-99.
- Same scores for two relationships: the table still separates them.
- Someone selects no relationship: a prompt, not an empty form.
- A missing external file: a named error, never a partial report over a complete one.

## Tasks

- [x] **1. `norms.py`**: `band_for(age) -> str`, `build(age, anxiety, avoidance) -> dict`,
  `percentile(norms, dim, score, age=None) -> int`. Mid-rank distribution over the 73 possible
  subscale means. `train.py` and `python norms.py` write `models/norms.json`. Tests: `tests/test_norms.py`.
- [x] **2. `quality.py`**: `contradictory_run(answers, reversed_items, dimension) -> int`,
  `is_careless(...) -> bool` at 8 or more. `answers` is an ordered list of `(item, raw value)`.
  Tests: `tests/test_quality.py`.
- [x] **3. `ecr_rs.py`**: `score(answers) -> (anxiety, avoidance)`, `ITEMS`, `REVERSED`, `TARGETS`,
  question banks in both languages. Tests: `tests/test_ecr_rs.py`.
- [x] **4. `reliability.py`** -> `reports/reliability.json`: simulated repeat administration, split-half
  estimate, sensitivity to careless records.
- [x] **5. `validate_external.py`** -> `reports/external_validation.json`. Tests cover scoring of each
  source and the missing-file error: `tests/test_external.py`.
- [x] **6. App**: result page order, borderline wording, percentiles, careless note, ECR-RS mode.
  Tests: `tests/test_app.py`.
- [x] **7. Docs and verification**: README, VALIDATION, full test run, browser check in both languages.
