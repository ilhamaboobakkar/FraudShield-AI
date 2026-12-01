# FraudShield AI

**Intelligent Credit Card Fraud Detection System**

FraudShield AI is an individual college machine learning project and a Streamlit application for flagging potentially fraudulent card transactions for review. The application scores compatible anonymized data and displays the results of a historical held-out evaluation.

[Installation](docs/INSTALLATION.md) · [User guide](docs/USER_GUIDE.md) · [Model card](docs/MODEL_CARD.md) · [Architecture](docs/PROJECT_ARCHITECTURE.md) · [Community Cloud deployment](STREAMLIT_DEPLOYMENT.md)

## Problem and proposed solution

Card fraud is rare, so a model can achieve high accuracy while missing most fraud cases. This project compares Logistic Regression and Random Forest variants using precision–recall metrics. It selects a pipeline and fraud-score cutoff on validation data, evaluates the frozen decisions on a separate test split, and exposes the fitted pipeline through single and batch scoring pages.

## Application features

- **Dashboard** shows historical class counts, model availability, and official held-out metrics.
- **Single Transaction Prediction** scores custom inputs and offers genuine, fraud, and near-cutoff examples when the matching local demo file is present.
- **Batch CSV Analysis** validates anonymized inputs, supports filters, and exports all predictions or the flagged rows.
- **Data Analytics** presents the training-only feature analysis and historical dataset totals.
- **Model Performance** displays the frozen model comparison, confusion matrix, and downloadable evaluation reports.
- **About Project** explains the methodology, limitations, and college demonstration sequence.

## Screenshots

![FraudShield AI Dashboard showing historical dataset counts and held-out model performance](screenshots/01_dashboard.png)

![FraudShield AI Model Performance showing the selected model, metrics, and confusion matrix](screenshots/06_model_performance.png)

[Single genuine result](screenshots/02_genuine_prediction.png) · [Single fraud result](screenshots/03_fraud_prediction.png) · [Batch results](screenshots/04_batch_csv_results.png) · [Data Analytics](screenshots/05_data_analytics.png) · [About Project](screenshots/07_about_project.png)

## Dataset and methodology

The public dataset records anonymized transactions from European cardholders over two days in September 2013. It contains **284,807 transactions**, including **492 labeled fraud** (0.1727%). The feature columns are `Time`, anonymized PCA components `V1`–`V28`, and `Amount`. The binary target `Class` uses 0 for genuine and 1 for fraud. [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The project validates the schema, checks missing and non-finite values, and uses a stratified 70/15/15 train, validation, and test split with seed 42. Identical transaction groups stay in one partition. Median imputation and standardization of `Time` and `Amount` fit on training data. The PCA feature scale is preserved.

Experiments cover standard and class-weighted Logistic Regression and Random Forest, training-only SMOTE with Logistic Regression, and a tuned Random Forest. Tuning uses grouped stratified cross-validation on training data. The **class-weighted Random Forest** was selected by validation average precision (0.7930). Its exact cutoff, **`0.3386318023100041`**, maximized validation F1 and was frozen before test evaluation. [Training summary](outputs/training/training_summary.md) · [Model metadata](models/model_metadata.json)

## Official held-out results

The test split has **42,722 transactions** and **74 fraud cases**. Metrics below come from the saved Phase 5 evaluation and use each candidate’s frozen validation cutoff for classifications.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Class-weighted Random Forest (selected)** | 0.9995 | 0.8312 | 0.8649 | 0.8477 | 0.9816 | 0.8785 |
| Logistic Regression | 0.9991 | 0.7571 | 0.7162 | 0.7361 | 0.9865 | 0.7815 |
| Random Forest | 0.9996 | 0.9365 | 0.7973 | 0.8613 | 0.9933 | 0.8737 |
| SMOTE Logistic Regression | 0.9993 | 0.7848 | 0.8378 | 0.8105 | 0.9922 | 0.7931 |
| Tuned Random Forest | 0.9996 | 0.9672 | 0.7973 | 0.8741 | 0.9964 | 0.8779 |
| Class-weighted Logistic Regression | 0.9994 | 0.8676 | 0.7973 | 0.8310 | 0.9952 | 0.7624 |

The selected model caught **64 of 74** fraud cases, missed **10**, and generated **13 false alerts**. Its trapezoidal PR-AUC was **0.8781**, distinct from its **0.8785** average precision. [Official comparison CSV](outputs/evaluation/model_comparison.csv) · [Evaluation report](outputs/evaluation/evaluation_report.md)

## Application architecture

```mermaid
flowchart LR
    browser["Local browser"] --> app["Streamlit UI"]
    app --> inputs["Single form and CSV validation"]
    inputs --> model["src/predict.py and frozen cutoff"]
    artifact["Trusted pipeline and metadata"] --> model
    model --> output["Scores, flags, and CSV downloads"]
    saved["Saved reports and charts"] --> app
```

**Stack** · Python, Streamlit, pandas, NumPy, scikit-learn, imbalanced-learn, joblib, Plotly, Matplotlib, Seaborn, Jupyter, and pytest.

```text
app.py                 Streamlit entry point
ui/                    Pages, artifact loaders, and CSV validation
src/                   Preprocessing, training, evaluation, and inference
assets/                Branding and matching training demo rows
data/                  Local CSV and processed split files
models/                Final inference pipeline and metadata
notebooks/             EDA source and evaluation notebook
outputs/               Saved reports, charts, and QA results
screenshots/           Actual application captures
scripts/               Performance benchmark
tests/                 Unit and application integration tests
docs/                  Setup, demo, model card, and architecture
```

## Windows setup and startup

The working environment uses **Python 3.13.1 on Windows**. Reuse the existing `.venv` for the demo. For a new environment, use a compatible security-patched Python 3.13 build and the recorded dependency versions.

```powershell
if (-not (Test-Path -LiteralPath '.venv')) {
    py -3.13 -m venv .venv
}
$projectPython = '.\.venv\Scripts\python.exe'
# Only when setting up a fresh environment
& $projectPython -m pip install -r requirements-lock.txt
& $projectPython -m pip check
```

Place a trusted `models/best_model.joblib` and its matching `models/model_metadata.json` in `models/`. Use the matching local `assets/demo_transactions.json` for demo buttons and the demo CSV. For dataset checks and reproduction, download `creditcard.csv` from Kaggle and put it in `data/`. The application loads its reports from `outputs/`. [Artifact sources, verification, and Git commands](docs/INSTALLATION.md)

```powershell
& $projectPython -m streamlit run app.py --server.address 127.0.0.1
```

Open the URL printed by Streamlit, normally `http://127.0.0.1:8501`. The prepared application runs locally with its saved artifacts.

Community Cloud uses root-level `app.py`, Python 3.13, and the runtime pins in `requirements.txt`. The deployed app uses the saved model, demo rows, reports, and charts. [Deployment instructions and artifact checklist](STREAMLIT_DEPLOYMENT.md)

## Demo, testing, and reproduction

Load **Genuine example** and **Fraud example** on Single Transaction Prediction. Analyze each and download a result. On Batch CSV Analysis, download and upload the training demo CSV, score it, and inspect the flagged rows. Finish on Model Performance to explain the official held-out confusion matrix. [Demo guide](docs/USER_GUIDE.md)

```powershell
& $projectPython -m pytest -v
& $projectPython scripts/benchmark_app.py
```

The full suite expects the matching local model, demo asset, and reports. Use a separate working copy for reproducing the splits, training candidates, and regenerating evaluation outputs. [Reproducibility commands](docs/INSTALLATION.md#run-checks-and-reproduce-the-analysis) · [Source-only EDA notebook](notebooks/eda_source.ipynb) · [Performance evidence](outputs/qa/performance_report.md)

## Limitations and future scope

This academic prototype uses a short historical sample and accepts inputs in the original anonymized feature space. Model scores are uncalibrated. Classifications are signals for review, and the app has no live banking connection.

Future work includes validation on more recent temporal splits, probability calibration, threshold review under explicit alert costs, and monitoring for data drift.

## References and acknowledgments

Thanks to Worldline and the Machine Learning Group at Université Libre de Bruxelles for making the anonymized dataset available, and to the maintainers of the open-source tools listed above. [Dataset publication](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The repository preparation assigns no software or dataset license. Check the publisher’s terms and applicable institutional permissions before redistributing data or training examples.
