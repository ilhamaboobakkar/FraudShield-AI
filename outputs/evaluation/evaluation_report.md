# Final model evaluation

**Credit Card Fraud Detection Using Machine Learning · Phase 5, Step 3**

## 1. Introduction and objectives

Fraud detection is a binary classification task with two competing objectives. The model should flag as many fraudulent transactions as possible while limiting alerts on genuine transactions. This evaluation measures both objectives on the held-out test partition and compares six previously fitted pipelines. The class-weighted Random Forest and its decision threshold were selected during Phase 4 using validation results. The test results describe how that decision performed on unseen rows from the same dataset. [Phase 4 selection](../training/hyperparameter_results.json) · [Held-out evaluation metadata](evaluation_metadata.json)

## 2. Dataset and class distribution

The Kaggle dataset contains 284,807 anonymized European card transactions collected over two days in September 2013. There are 30 numeric predictors and one target, `Class`. `V1` through `V28` are anonymized principal-component scores. `Time` records elapsed time, and `Amount` records the transaction amount. `Class=0` denotes genuine and `Class=1` denotes fraud. [Phase 3 dataset description](../eda/eda_findings.md) · [EDA statistics](../eda/eda_statistics.json)

| Partition | Transactions | Genuine | Fraud | Fraud prevalence |
| --- | ---: | ---: | ---: | ---: |
| Full source | 284,807 | 284,315 | 492 | 0.1727% |
| Training | 199,364 | 199,020 | 344 | 0.1725% |
| Validation | 42,721 | 42,647 | 74 | 0.1732% |
| Held-out test | 42,722 | 42,648 | 74 | 0.1732% |

An always-genuine rule would match 42,648 of 42,722 test labels, giving **99.8268% accuracy and zero fraud detections**. This arithmetic baseline shows why accuracy alone is misleading. Fraud precision, recall, F1, and precision–recall summaries reveal performance that overall agreement can obscure. [EDA class distribution](../eda/class_distribution.csv) · [Held-out test metrics](test_metrics.json)

## 3. Evaluation methodology and leakage prevention

Phase 2 created a reproducible stratified 70/15/15 split with seed 42. It retained duplicate records and assigned identical feature-and-label rows to the same partition. The held-out evaluation verified the source and split fingerprints, feature schema, row IDs, and class counts. The verified partitions had zero overlapping source row IDs and zero duplicate groups crossing their boundaries. [Phase 2 split report](../split_report.json) · [Evaluation fingerprints and cutoffs](evaluation_metadata.json)

The fitted pipelines use training medians for missing values. They standardize `Time` and `Amount` and preserve the observed PCA scores. During cross-validation, preprocessing fits within each training fold. The validation partition determined model selection and each candidate’s F1-maximizing cutoff. The held-out run used the existing fitted pipelines and frozen cutoffs solely for scoring and descriptive comparison. All six candidates had saved cutoffs. [Model preprocessing configuration](../../models/model_metadata.json) · [Phase 4 cross-validation audit](../training/hyperparameter_results.json) · [Held-out cutoff provenance](evaluation_metadata.json)

Fraud is the positive class for all reported metrics. A transaction is flagged when its Class 1 score meets or exceeds the candidate’s frozen cutoff. Confusion matrices use actual classes as rows and predicted classes as columns, ordered `[0, 1]`. ROC-AUC, average precision, and trapezoidal PR-AUC use the scores across cutoffs. The scores are uncalibrated model estimates for review. [Classification report](classification_report.csv) · [Confusion counts](confusion_matrix.csv) · [Score distributions](charts/09_prediction_score_distribution.png)

## 4. Evaluated models, imbalance handling, and tuning

| Experiment | Status and imbalance handling |
| --- | --- |
| Standard Logistic Regression | Completed. Original training class distribution and no class weighting. |
| Class-weighted Logistic Regression | Completed. `class_weight="balanced"` adjusts the contribution of each class to fitting. |
| SMOTE Logistic Regression | Completed. Training-only synthetic oversampling with an unweighted classifier. |
| Standard Random Forest | Completed. Original training class distribution and no class weighting. |
| Class-weighted Random Forest | Completed. `class_weight="balanced_subsample"` adjusts weights within each tree’s bootstrap sample. |
| Tuned Random Forest | Completed. The best sampled training configuration used an unweighted classifier. |
| SMOTE Random Forest | Not performed on the project dataset. |
| Isolation Forest | Not performed on the project dataset. |

The Logistic Regression SMOTE experiment used a minority-to-majority target ratio of 0.1 and five neighbors. It added 19,558 synthetic fraud rows, increasing the training fraud count from 344 to 19,902 while retaining 199,020 genuine training rows. The original validation and test partitions supplied the corresponding evaluation labels. [Training-only resampling record](../training/smote_results.json) · [SMOTE class balance chart](../training/class_balance_comparison.png) · [Completed model comparison](model_comparison.csv)

Phase 4 selected the forest family for tuning because its class-weighted candidate led the existing models in validation average precision. `RandomizedSearchCV` sampled four configurations with seed 42 and scored them using average precision across three stratified group folds of the training set. The fold audit found 539 repeated feature groups and zero group overlap in every fold. The highest mean CV average precision was **0.8436**, using **50 trees**, **maximum depth 16**, **minimum leaf size 1**, and **no class weighting**. The refitted candidate reached **0.7631 validation average precision**, compared with **0.7930** for the original class-weighted forest. The 0.8436 CV figure refers to training folds. [Per-fold search results](../training/cv_results.csv) · [Hyperparameters and split audit](../training/hyperparameter_results.json)

## 5. Complete held-out model comparison

### Classification metrics at the frozen cutoffs

| Model | Cutoff | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Class-weighted Random Forest (Phase 4 selection)** | 0.3386318023100041 | 99.9462% | 93.23% | 83.12% | 86.49% | 99.9695% | 0.8477 | 0.8579 |
| Standard Random Forest | 0.435395920111 | 99.9555% | 89.86% | 93.65% | 79.73% | 99.9906% | 0.8613 | 0.8217 |
| Tuned Random Forest | 0.498147755078 | 99.9602% | 89.86% | 96.72% | 79.73% | 99.9953% | 0.8741 | 0.8263 |
| Standard Logistic Regression | 0.200783320486 | 99.9111% | 85.79% | 75.71% | 71.62% | 99.9601% | 0.7361 | 0.7240 |
| Class-weighted Logistic Regression | 0.999999798585 | 99.9438% | 89.85% | 86.76% | 79.73% | 99.9789% | 0.8310 | 0.8104 |
| SMOTE Logistic Regression | 0.939408833425 | 99.9321% | 91.87% | 78.48% | 83.78% | 99.9601% | 0.8105 | 0.8267 |

### Ranking, correlation, and inference time

| Model | ROC-AUC | Average precision | Trapezoidal PR-AUC | Matthews correlation | Test inference (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Class-weighted Random Forest (Phase 4 selection)** | 0.9816 | 0.8785 | 0.8781 | 0.8476 | 0.234 |
| Standard Random Forest | 0.9933 | 0.8737 | 0.8735 | 0.8639 | 0.137 |
| Tuned Random Forest | 0.9964 | 0.8779 | 0.8777 | 0.8780 | 0.199 |
| Standard Logistic Regression | 0.9865 | 0.7815 | 0.7804 | 0.7360 | 0.054 |
| Class-weighted Logistic Regression | 0.9952 | 0.7624 | 0.7899 | 0.8315 | 0.060 |
| SMOTE Logistic Regression | 0.9922 | 0.7931 | 0.7919 | 0.8106 | 0.071 |

### Error counts and rates

| Model | TN | FP | FN | TP | False-positive rate | False-negative rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Class-weighted Random Forest (Phase 4 selection)** | 42,635 | 13 | 10 | 64 | 0.0305% | 13.51% |
| Standard Random Forest | 42,644 | 4 | 15 | 59 | 0.0094% | 20.27% |
| Tuned Random Forest | 42,646 | 2 | 15 | 59 | 0.0047% | 20.27% |
| Standard Logistic Regression | 42,631 | 17 | 21 | 53 | 0.0399% | 28.38% |
| Class-weighted Logistic Regression | 42,639 | 9 | 15 | 59 | 0.0211% | 20.27% |
| SMOTE Logistic Regression | 42,631 | 17 | 12 | 62 | 0.0399% | 16.22% |

Cutoffs and metrics are rounded for display where indicated by their decimal places. The inference time covers preprocessing, scoring, and applying the cutoff to the full 42,722-row test split on the local machine. [Full-precision model comparison](model_comparison.csv) · [Model comparison chart](charts/03_model_comparison.png) · [Precision, recall, and F1 chart](charts/06_precision_recall_f1_comparison.png) · [Error-count chart](charts/07_false_positive_false_negative_comparison.png)

## 6. Interpretation of held-out results

### Accuracy, precision, recall, and F1

Accuracy ranged from 99.9111% to 99.9602%, while recall ranged from 71.62% to 86.49%. The selected forest’s 83.12% precision means that 64 of its 77 alerts corresponded to labelled fraud. Its 86.49% recall represents 64 detections among 74 fraud cases. The tuned forest issued fewer false alerts and achieved F1 of 0.8741 at its saved cutoff, compared with 0.8477 for the selected forest. The selected forest detected five more fraud cases than the tuned forest. These figures describe different alert and detection trade-offs on the held-out split. [Precision, recall, and F1 comparison](charts/06_precision_recall_f1_comparison.png) · [Fraud detection summary](charts/10_fraud_detection_summary.png)

### ROC-AUC, average precision, and trapezoidal PR-AUC

ROC-AUC summarizes how well scores order positives ahead of negatives across cutoffs. The selected forest recorded 0.9816 ROC-AUC, and the tested range was 0.9816–0.9964. The ROC zoom shows the low false-positive region, where small changes in the genuine error rate matter because genuine transactions dominate the sample. [ROC curves and low-FPR zoom](charts/04_roc_curves.png)

Precision–recall analysis focuses on fraud detections and alert quality. The no-skill precision reference is the observed **0.1732%** fraud prevalence. Average precision weights precision by recall increments. Trapezoidal PR-AUC integrates the precision–recall points with linear interpolation. The selected forest recorded **0.8785 average precision** and **0.8781 trapezoidal PR-AUC**. The weighted Logistic Regression values of 0.7624 and 0.7899 illustrate that the two calculations can differ on the same scores. [Precision–recall curves and prevalence reference](charts/05_precision_recall_curves.png) · [Separate PR summary measures](charts/08_average_precision_comparison.png)

### Confusion matrix and imbalance comparisons

The selected forest correctly classified 42,635 genuine transactions and **64 fraud cases**. It missed **10 fraud cases** and incorrectly flagged **13 genuine transactions**. The row-normalized matrix expresses these outcomes within their respective actual classes, including a 13.51% missed-fraud rate and a 0.0305% genuine false-alert rate. [Exact confusion matrix](charts/01_best_model_confusion_matrix.png) · [Row-normalized confusion matrix](charts/02_normalized_confusion_matrix.png)

- **Random Forest.** The weighted model detected 64 fraud cases and flagged 13 genuine transactions. The standard forest detected 59 fraud cases and flagged 4 genuine transactions. The accompanying recall values were 86.49% and 79.73%. [Held-out error counts](charts/07_false_positive_false_negative_comparison.png)
- **Logistic Regression.** The weighted model detected 59 fraud cases with 9 false alerts, compared with 53 detections and 17 false alerts for the standard model. Its F1 was 0.8310, compared with 0.7361 for the standard model. Its average precision was 0.7624, while the standard model’s was 0.7815. [Held-out operating metrics](model_comparison.csv)
- **SMOTE Logistic Regression.** The SMOTE model detected 62 fraud cases, nine more than standard Logistic Regression, with 17 false alerts for both. Its recall was 83.78%, F1 was 0.8105, and average precision was 0.7931. These comparisons describe the trained models at their respective validation-selected cutoffs. Estimating the contribution of weighting or oversampling alone would require a controlled comparison under a common operating constraint. [Held-out model comparison](charts/03_model_comparison.png) · [SMOTE experiment](../training/smote_results.json)

## 7. Final model, selection rationale, and generalization

The final pipeline is the **class-weighted Random Forest**, version `1.0.0+b1a87c211831`, with **50 trees**, **maximum depth 12**, and the frozen cutoff **`0.3386318023100041`**. Phase 4 selected it using the highest validation average precision, **0.7930**, as the primary criterion. The documented tie-breakers were optimized validation F1, recall, and lower training time, followed by the model identifier for an exact tie. The cutoff was chosen to maximize F1 on validation. Test comparisons are descriptive and the Phase 4 choice governs the final model. [Model metadata](../../models/model_metadata.json) · [Phase 4 selection and threshold analysis](../training/hyperparameter_results.json)

| Selected-model metric at frozen cutoff | Validation | Held-out test |
| --- | ---: | ---: |
| Transactions | 42,721 | 42,722 |
| Fraud cases | 74 | 74 |
| Precision | 93.33% | 83.12% |
| Recall | 75.68% | 86.49% |
| F1 | 0.8358 | 0.8477 |
| ROC-AUC | 0.9222 | 0.9816 |
| Average precision | 0.7930 | 0.8785 |
| Fraud detected / missed | 56 / 18 | 64 / 10 |
| Genuine transactions flagged | 4 | 13 |

The selected operating point generalized to unseen transactions from this historical dataset with higher recall and lower precision than on validation. Each partition had 74 fraud cases, so one additional detection moves recall by approximately 1.35 percentage points. The observed differences are specific to the saved partitions. [Validation model metrics](../../models/model_metadata.json) · [Held-out metrics](test_metrics.json)

## 8. Practical value, limitations, and future work

The held-out result illustrates how the model could prioritize a review queue. Flagging 77 of 42,722 transactions included 64 labelled fraud cases while keeping the queue small relative to the evaluated batch. The 10 misses and 13 false alerts quantify the remaining review and detection risks within this experiment. [Fraud detection summary](charts/10_fraud_detection_summary.png)

The data cover a short period in 2013, and the split samples from the same historical release. Temporal drift, different customer populations, and differences in transaction processing may change performance. The anonymized PCA variables also limit interpretation of the underlying banking attributes. Formal confidence intervals, probability calibration, and prospective banking validation were not performed. [Phase 3 dataset limitations](../eda/eda_findings.md) · [Score distribution](charts/09_prediction_score_distribution.png)

Future work should evaluate the frozen pipeline on independent and more recent temporal samples, quantify uncertainty around recall and precision, and assess how missed-fraud and false-alert costs affect a review cutoff on fresh development data. A real deployment would require additional validation, calibration and drift monitoring, human review procedures, and authorized integration with a financial institution’s transaction systems. This project’s evidence comes from an offline historical evaluation. [Held-out evaluation scope](evaluation_metadata.json)

## 9. Conclusion

The project produced a reproducible held-out evaluation of six models under strong class imbalance. The validation-selected class-weighted forest detected **64 of 74** held-out fraud cases while flagging **13** genuine transactions. Its **0.8785** average precision, **86.49%** recall, and **83.12%** precision support its use as an academic fraud-review prototype within the measured dataset. The experiment provides a basis for further validation before any operational use. [Model evidence](test_metrics.json) · [Slide summary and evaluator script](presentation_summary.md)
