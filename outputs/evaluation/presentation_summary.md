# Model evaluation presentation summary

## Slide 1 · Problem and dataset

- Flag potentially fraudulent credit card transactions for review using 30 numeric predictors, including 28 anonymized PCA features.
- Held-out test set had **42,722 transactions**, with **74 fraud cases (0.1732%)** and **42,648 genuine cases**.
- An always-genuine rule would achieve **99.8268% accuracy** and detect **zero fraud cases**. Precision and recall show how useful the alerts were. [Dataset and class balance](../eda/eda_statistics.json) · [Test metrics](test_metrics.json)

## Slide 2 · Method and frozen selection

- Phase 2 used a stratified 70/15/15 split. Training supplied preprocessing and model fits. Validation supplied selection and cutoffs. The saved test split supplied the final comparison.
- The Random Forest search sampled four configurations across three training-only stratified group folds. Best mean CV average precision was **0.8436**.
- **Class-weighted Random Forest** was selected on validation average precision of **0.7930**. Validation F1 determined the exact cutoff **`0.3386318023100041`**. [Phase 4 tuning and selection](../training/hyperparameter_results.json) · [Model metadata](../../models/model_metadata.json)

## Slide 3 · Held-out model comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Trapezoidal PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Class-weighted Random Forest (selected)** | 99.9462% | 83.12% | 86.49% | 0.8477 | 0.9816 | 0.8785 | 0.8781 |
| Standard Random Forest | 99.9555% | 93.65% | 79.73% | 0.8613 | 0.9933 | 0.8737 | 0.8735 |
| Tuned Random Forest | 99.9602% | 96.72% | 79.73% | 0.8741 | 0.9964 | 0.8779 | 0.8777 |
| Standard Logistic Regression | 99.9111% | 75.71% | 71.62% | 0.7361 | 0.9865 | 0.7815 | 0.7804 |
| Class-weighted Logistic Regression | 99.9438% | 86.76% | 79.73% | 0.8310 | 0.9952 | 0.7624 | 0.7899 |
| SMOTE Logistic Regression | 99.9321% | 78.48% | 83.78% | 0.8105 | 0.9922 | 0.7931 | 0.7919 |

The table uses frozen validation cutoffs for classification metrics. Test results describe the trade-offs for the six candidates, and the Phase 4 choice governs the final model. [Comparison chart](charts/03_model_comparison.png) · [Precision–recall curves](charts/05_precision_recall_curves.png)

## Slide 4 · What the selected model flagged

- **64 fraud cases detected**, **10 missed**, and **13 genuine transactions flagged**.
- **77 alerts**, of which **83.12%** corresponded to labelled fraud. Recall was **86.49%** and F1 was **0.8477**.
- Validation recall was **75.68%** and precision **93.33%** at the same cutoff. The held-out split yielded higher recall and lower precision. [Exact confusion matrix](charts/01_best_model_confusion_matrix.png) · [Fraud detection summary](charts/10_fraud_detection_summary.png)

## Slide 5 · Conclusion and scope

- The experiment demonstrates how a fitted model could prioritize historical transactions for review under severe class imbalance.
- The dataset is a two-day historical sample with anonymized features. Uncalibrated scores express model estimates for review.
- Operational use would require independent temporal validation, further calibration work, monitoring, and authorized integration with a financial institution. [Full evaluation report](evaluation_report.md)

## 60-second explanation for the evaluator

> My project evaluates how machine learning can flag credit card transactions for fraud review. The held-out test set had 42,722 transactions and only 74 fraud cases. Calling every transaction genuine would achieve 99.83% accuracy while missing all the fraud, so I focused on precision, recall, and average precision. I compared six fitted models and selected the class-weighted Random Forest using average precision on validation. I also chose its cutoff on validation and kept it fixed for testing. On the held-out split, the model detected 64 fraud cases, missed 10, and flagged 13 genuine transactions. That gave 86.49% recall, 83.12% precision, and 0.8785 average precision. The results show how the model could prioritize reviews on this historical sample. Operational use would require independent validation and authorized banking integration.
