# FraudShield AI performance benchmark

**Phase 7, Step 3 · 25 November 2026**

Both runs used the same Windows laptop environment, Python 3.13.1, Streamlit 1.67.0, and the saved class-weighted Random Forest. The benchmark repeated the genuine, fraud, and near-cutoff examples to create identical 100-row and 1,000-row uploads. The batch input hashes matched. The table shows median times from three cold runs and 21 warm repetitions.

## Measured timings

| Operation | Before, ms | After, ms |
| --- | ---: | ---: |
| Cold Dashboard first render | 6149.15 | 3805.82 |
| Cold model load | 24.81 | 10.06 |
| Warm model lookup | 3.10 | 0.38 |
| Single prediction | 33.31 | 18.05 |
| 100 rows, model inference | 31.10 | 19.10 |
| 1,000 rows, model inference | 44.61 | 18.58 |
| 100 rows, parse, score and prepare downloads | 55.13 | 27.05 |
| 1,000 rows, parse, score and prepare downloads | 152.41 | 60.62 |
| Warm static JSON and CSV report lookup | 1.48 | 0.69 |

Warm model lookups improved from **3.10 ms to 0.38 ms**. The regression test confirmed that a warm lookup reads neither the model binary nor the fitted pipeline again. Changes to either the model file or its metadata refresh the resource cache and trigger verification.

The cold first-render median was **6.15 s before** and **3.81 s after**. The fastest runs were both about **2.92 s**. The benchmark times the first Dashboard render in a fresh AppTest process. HTTP startup and browser paint are outside the timer. Inference also ran faster in the second benchmark despite the same model and scoring implementation, which limits how much of the overall timing difference can be attributed to the application changes.

## Memory

| Measurement | Before | After |
| --- | ---: | ---: |
| First Dashboard RSS, median | 210.57 MiB | 210.12 MiB |
| Workload process RSS after benchmark | 205.11 MiB | 202.82 MiB |
| Retained result for 100 rows | 126,057 bytes | 102,057 bytes |
| Retained result for 1,000 rows | 1,256,757 bytes | 1,016,757 bytes |

The 1,000-row result holds **240,000 fewer bytes** (19.1%). This count includes the retained result table and both CSV downloads, and excludes the uploader's original file and the parsed input stored separately in the same session. RSS is a process snapshot and includes library and allocator overhead.

## Changes and limits

- Use artifact path and filesystem revision, plus the metadata bytes, for the cached model. Verify SHA-256 before deserializing on every cache miss.
- Import view modules on navigation. The Dashboard uses small cached reports, and the existing report tabs load saved chart resources on demand.
- Use shallow copies when escaping CSV text fields. Keep review columns in the batch result instead of retaining a second copy of all 30 features.
- Preserve vectorized inference and the complete feature columns in prediction downloads. Keep transaction data in the user's session.

CSV validation and download serialization remain a substantial part of the batch workflow. The benchmark uses repeated demo rows in one local session. Upload transfer, browser rendering, concurrent users, and larger files can have different performance.

## Verification

All three single-example classifications and both batch class-decision hashes matched. The batch score hashes matched at 12 decimal places, and the three standalone scores agreed within `1e-14`. All **23 protected checksums** matched, including the model, metadata at cutoff `0.3386318023100041`, and Phase 5 evaluation artifacts.

`python -m pytest -v` finished with **178 passed**, 0 failed, 0 skipped, and 4 existing EDA plotting deprecation warnings. The tests cover cache reuse and invalidation, full feature order and values in downloads, and the reduced session result table.

From the project environment, run:

```powershell
python scripts/benchmark_app.py
```

The complete timings, ranges, and measured samples are in the [JSON report](performance_report.json).
