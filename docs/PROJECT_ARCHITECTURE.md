# FraudShield AI architecture

## Runtime flow

```mermaid
flowchart LR
    browser["Local browser"] --> app["Streamlit app.py"]
    app --> inputs["Single form or batch CSV"]
    inputs --> validation["Validate and order 30 features"]
    validation --> predict["src/predict.py"]
    artifacts["Trusted local pipeline and metadata"] --> predict
    predict --> review["Scores, flags, and CSV downloads"]
    app --> reports["Dashboard and reporting pages"]
    saved["Saved aggregate reports and charts"] --> reports
```

The Streamlit server binds to `127.0.0.1`. `app.py` defines page routes, and `ui/views/` loads page-specific modules on navigation. `ui/batch_data.py` validates CSV structure, byte and row limits, numeric values, and feature order. Batch scoring runs on the validated DataFrame in one vectorized call. The saved cutoff determines each prediction. [Application entry point](../app.py) · [Prediction module](../src/predict.py)

## Artifacts and caching

- `ui/data_loader.py` caches the trusted fitted pipeline with `st.cache_resource`. The cache key uses filesystem revision information and metadata bytes. A cache miss verifies the model checksum before loading the pipeline.
- Static JSON, CSV, and chart files use `st.cache_data`. Pages read the saved analysis outputs. The Dashboard can render from aggregates and does not need the raw transaction file.
- Upload bytes, parsed features, and transaction results belong to the local session. Prediction exports preserve all 30 features and escape formula-like identifier text. The result table retains the columns used for review and filtering.
- Reporting pages use saved Plotly figure data and PNGs. If the optional sampled amount-versus-time HTML is absent, Data Analytics displays the archived PNG.

## Offline ML workflow

```mermaid
flowchart TD
    csv["Kaggle CSV"] --> splits["Validate and make grouped stratified splits"]
    splits --> train["Training data: EDA and candidate fitting"]
    splits --> validation["Validation data: model and cutoff selection"]
    train --> selection["Verified fitted pipeline"]
    validation --> selection
    selection --> test["Frozen held-out test evaluation"]
    splits --> test
    selection --> serving["Local inference artifact and metadata"]
    test --> reports["Phase 5 reports and charts"]
```

`src/preprocessing.py` verifies the feature schema and binary labels, checks missing values and duplicate rows, and creates the 70/15/15 partitions. `src/feature_preprocessing.py` builds the train-fitted transforms. `src/train.py`, `src/tuning.py`, and `src/finalize.py` fit and package development candidates. `src/evaluate.py` scores the frozen pipelines on the holdout. [Reproduction commands](INSTALLATION.md#run-checks-and-reproduce-the-analysis)

## Repository and local storage

Source code, notebooks suitable for sharing, documentation, evaluation summaries, and actual screenshots belong in the reviewable source tree. The raw CSV, processed splits, binary models, row-level prediction caches, and bundled demo rows are local artifacts. Use the [installation guide](INSTALLATION.md#obtain-the-data-and-local-artifacts) to restore the corresponding artifacts for inference and reproducibility.
