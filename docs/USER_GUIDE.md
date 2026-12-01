# FraudShield AI user guide

FraudShield AI is an academic prototype for scoring anonymized transactions and reviewing a historical fraud-detection experiment. Its output helps prioritize review. Scores are uncalibrated estimates.

## Start a local session

From the project root on Windows, start the app with the working virtual environment.

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app.py --server.address 127.0.0.1
```

Open the loopback URL printed in your terminal. The [installation guide](INSTALLATION.md) explains the required model and demo files.

## Navigate the application

| Page | Use it to |
| --- | --- |
| Dashboard | See the historical dataset totals, model status, and official held-out summary |
| Single Transaction Prediction | Load a demo example or enter the 30 model features and score one row |
| Batch CSV Analysis | Validate, preview, score, and export compatible transactions |
| Data Analytics | Explore historical class balance, training distributions, PCA features, and outliers |
| Model Performance | Inspect Phase 5 metrics, confusion matrix, curves, model comparisons, and downloadable reports |
| About Project | Review the problem, methodology, academic scope, and demonstration sequence |

## Single transaction

1. In **Single Transaction Prediction**, choose **Genuine example**, **Fraud example**, or **Near-cutoff example**. For a custom row, supply all 30 finite numbers in the form. **Advanced features** contains `V1`–`V28`.
2. Select **Analyze transaction**. The app displays the fraud score, the saved cutoff, and the classification. Scores at or above the cutoff are labeled **Potential Fraud**. The sample’s recorded class is shown separately for an unedited demo row.
3. Use **Download prediction CSV** to export the input values, model information, score, and decision.

The demo values come from the training split. The app expects the same anonymized PCA representation as the original dataset. Supply anonymized features and omit card details or banking credentials.

## Batch CSV analysis

1. Use **Download CSV template** for the exact feature headers or **Download training demo CSV** for three matching training examples.
2. Upload the UTF-8 CSV, review the preview, then select **Analyze CSV**. The server processes the file in the current session’s memory. The default limit is 50 MiB and 50,000 rows, with at most 256 columns. For a hosted demo, use the bundled training examples or other data authorized for cloud processing.
3. Use the predicted-class and minimum-score filters to inspect the table. The optional `Class` column accepts `0` or `1`. Metrics for that labeled upload are shown separately from official test results.
4. Use **Download all predictions** or **Download flagged transactions**. The downloads include the input features, score, cutoff, and decision. Supported source IDs are preserved. Other columns are excluded from the prediction workflow.

Required features are `Time`, `V1` through `V28`, and `Amount`. They may appear in a different column order in the upload. Headers must be unique. Missing numbers, NaN, infinities, and negative `Time` or `Amount` are rejected.

## College demonstration

Open the **College demo guide** on Dashboard or About Project. Score the genuine and fraud examples, then upload and score the three-row demo CSV. Finish on **Model Performance** and explain the held-out confusion matrix. The default cutoff is frozen from validation. The bundled examples illustrate the app, while the held-out reports summarize evaluation. [Detailed demo walkthrough](../outputs/application/demo_guide.md)

## Troubleshooting

| Message or symptom | What to check |
| --- | --- |
| Model unavailable or checksum mismatch | Restore the trusted matching `best_model.joblib` and `model_metadata.json` pair |
| Demo buttons or demo CSV are absent | Restore the matching `assets/demo_transactions.json` or supply compatible features manually |
| Missing, duplicate, or malformed CSV columns | Download the template again and match the header. Save the file as UTF-8 CSV |
| Missing statistics or chart | Restore the saved report directory listed in the installation guide. The amount-versus-time plot has a saved PNG fallback |
| The default port is already in use | Open the URL printed by Streamlit, or pass `--server.port 8502` to select another local port |
