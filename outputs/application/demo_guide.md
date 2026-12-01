# FraudShield AI college demo guide

## Start the app

From the project root in PowerShell, run:

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. The Dashboard and About Project include the **College demo guide**. Keep the model and its matching metadata in `models/`, and keep the supplied reports under `outputs/`.

## Walkthrough

1. **Dashboard.** Explain that the transaction totals describe the historical dataset. Point out the small fraud share and show the selected model’s held-out summary.
2. **Genuine example.** Open **Single Transaction Prediction**, click **Genuine example**, and click **Analyze transaction**. Identify the training source label, model prediction, score, and frozen cutoff. Click **Download prediction CSV**.
3. **Fraud example.** Click **Fraud example**, then **Analyze transaction**. Compare the predicted class and score with the genuine example. Optionally repeat with **Near-cutoff example** to show how the saved cutoff determines the classification.
4. **Batch scoring.** Open **Batch CSV Analysis**. Click **Download training demo CSV** and upload that file. After the three-row preview appears, click **Analyze CSV**. Review the flagged rows and export them with **Download flagged transactions**, or export the full result with **Download all predictions**.
5. **Historical EDA.** Open **Data Analytics** and choose **Correlations & PCA**. Explain that the feature analysis uses training rows and that PCA components are anonymized.
6. **Official results.** Open **Model Performance**. Show the **Test overview** and confusion matrix, then the **ROC & precision–recall** tab. The Phase 4 model selection and cutoff were locked before test evaluation. The examples used in the demo come from training and are separate from these official test results.
7. **Academic scope.** Finish on **About Project**. Explain that the prototype scores local inputs and produces review signals. Its historical test results and uncalibrated scores have limited applicability to current transactions.

## Recreate the seven screenshots manually on Windows

Open the app at desktop size. For each view below, wait for it to finish rendering, press **Windows+Shift+S**, and drag a rectangle around the app. Open the capture from the notification, select **Save as**, and save it in the project’s `screenshots/` directory with the listed name.

| File | Capture this view |
| --- | --- |
| `01_dashboard.png` | Dashboard with the historical counts and held-out overview |
| `02_genuine_prediction.png` | Prediction result after analyzing the genuine training example |
| `03_fraud_prediction.png` | Prediction result after analyzing the fraud training example |
| `04_batch_csv_results.png` | Batch results after uploading and scoring the downloaded training-demo CSV |
| `05_data_analytics.png` | Data Analytics **Overview** tab |
| `06_model_performance.png` | Model Performance **Test overview** with the selected model and confusion matrix |
| `07_about_project.png` | About Project with the academic scope and expanded walkthrough |
