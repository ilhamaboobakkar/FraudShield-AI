# FraudShield AI application summary

FraudShield AI is a local Streamlit prototype for flagging potentially fraudulent credit card transactions for review. The application uses a checksum-verified scikit-learn pipeline, anonymized numeric inputs, and saved project reports. Its historical results describe the Kaggle dataset and the project’s own held-out split.

## Application pages

| Page | Purpose |
| --- | --- |
| Dashboard | Historical dataset counts, model availability, selected-model test metrics, and the college demo guide |
| Single Transaction Prediction | Score one transaction or load genuine, fraud, and near-cutoff training examples. Export the result as CSV. |
| Batch CSV Analysis | Validate and preview files, score each batch in one model call, filter predictions, and export all or flagged rows |
| Data Analytics | Separate original dataset counts from training-only EDA, including correlations, PCA distributions, and outliers |
| Model Performance | Present official held-out metrics, diagnostic charts, training information, and downloadable reports |
| About Project | Explain the problem, methods, architecture, academic scope, limitations, and demo steps |

## Saved model and official results

The Phase 4 selection is the **class-weighted Random Forest**. It uses the frozen validation cutoff **`0.3386318023100041`**. The Phase 5 report contains **42,722** test transactions, including **74** fraud cases. The model detected **64** of those fraud cases, missed **10**, and produced **13** false alerts. Test precision was **83.12%**, recall was **86.49%**, average precision was **0.8785**, and trapezoidal PR-AUC was **0.8781**. [Official Phase 5 metrics](../evaluation/test_metrics.json)

The original dataset overview shows **284,807** transactions, including **492** labeled fraud. The bundled demonstration examples come from the training partition. Metrics for labeled CSV uploads describe only that upload. [Saved EDA statistics](../eda/eda_statistics.json)

## Running and presenting the application

Run the following from the project root with the existing virtual environment:

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app.py
```

Inputs use the model’s 30 features in the order `Time`, `V1`–`V28`, `Amount`. Upload processing stays on the local Streamlit server. The classification is a review signal, and the displayed score is an uncalibrated estimate. The prototype has no live banking connection.

See the [college demo guide](demo_guide.md) for the presentation sequence and screenshot instructions, and the [Phase 6 validation report](phase6_validation_report.json) for the test evidence.
