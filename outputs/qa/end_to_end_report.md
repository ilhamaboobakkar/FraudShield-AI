# FraudShield AI end-to-end QA

**Phase 7, Step 1 · 25 November 2026**

The local Chrome demonstration passed. The audit used the existing Windows virtual environment and the fitted class-weighted Random Forest.

## Execution results

| Run | Result |
| --- | --- |
| `python -m pytest -v -x tests/test_end_to_end.py` | **12 passed**, 0 failed, 0 skipped |
| `python -m pytest -v` | **167 passed**, 0 failed, 0 skipped, 4 warnings |
| Chrome at `http://127.0.0.1:8508/` | Six pages, nine download controls, and 20 viewport checks passed |

The Chrome run visited Dashboard, Single Transaction Prediction, Batch CSV Analysis, Data Analytics, Model Performance, and About Project. It checked the EDA and performance charts, confirmed the displayed confusion-matrix counts against the saved evaluation, and compared the evaluation downloads with their source files. [Detailed QA evidence](test_results.json)

## Prediction and form checks

- **Single transaction.** Genuine, fraud, and near-cutoff each loaded all 30 values. The Chrome CSV files used the required feature order and matched `src/predict.py`. The near-cutoff example scored about **0.335235**, below the frozen **0.3386318023100041** cutoff, and was classified as Class 0.
- **Form state.** Switching samples discarded unsent edits and cleared the old result. Submitted edits survived a rerun. Blank or invalid fields showed readable errors.
- **Batch.** The unlabeled one-row upload exported one prediction and an empty flagged CSV. The labeled three-row upload exported three predictions and one flagged row. Extra columns were excluded, and the outputs agreed with the fitted model. Chrome rejected empty, malformed, incomplete, duplicate-header, nonnumeric, NaN, infinite, and oversized CSVs. AppTest also rejected invalid labels and 50,001 rows.
- **Downloads and layout.** Chrome verified actual downloaded files. There was no page-level horizontal overflow at 1440, 834, or 390 px, including both result views at 390 px.

## Model integrity

The checksum matched the model metadata and Phase 5. Class 1 remained the positive fraud class, and the pipeline used the recorded feature order and cutoff. Tests blocked fitting during startup and inference checks. All **23** protected model, metadata, and Phase 5 files had matching SHA-256 values before and after the audit.

## Defects and manual follow-up

**Critical bugs found and fixed** · 0 found, 0 fixed. Four existing EDA plotting deprecation warnings remain.

**Manual checks still required for the audited local Chrome workflow** · None. The layout checks used Chrome viewport emulation. Physical devices and other browsers were outside this run.
