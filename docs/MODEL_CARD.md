# Model card · Class-weighted Random Forest

## Identity and intended use

| Field | Value |
| --- | --- |
| Model identifier | `weighted_random_forest` |
| Artifact version | `1.0.0+b1a87c211831` |
| Trusted local artifact | `models/best_model.joblib` |
| SHA-256 | `b1a87c2118310fa45c6e95da79026b0cf9ca448efffb9f53812c6c9085388b69` |
| Decision cutoff | `0.3386318023100041` |
| Positive class | `1` (fraud), with `0` for genuine |
| Training environment | Windows, Python 3.13.1, scikit-learn 1.7.2, imbalanced-learn 0.14.2, joblib 1.6.0 |

The pipeline flags compatible anonymized transactions for review in a college demonstration. It returns a class-1 score and flags rows at or above the saved cutoff. The fitted pipeline includes preprocessing. Use it with the matching metadata and a trusted source for both files. [Model metadata](../models/model_metadata.json) · [Artifact setup](INSTALLATION.md#obtain-the-data-and-local-artifacts)

## Data and training

The dataset has 284,807 transactions and 492 fraud labels (0.1727%). The 70/15/15 split uses seed 42. Identical transaction groups stay within one partition, and preprocessing is fit on the training partition. Model tuning used training folds, model selection used validation, and official evaluation used the held-out test partition. [Dataset source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [Saved split report](../outputs/split_report.json)

| Partition | Rows | Fraud |
| --- | ---: | ---: |
| Training | 199,364 | 344 |
| Validation | 42,721 | 74 |
| Held-out test | 42,722 | 74 |

Inputs are ordered as `Time`, `V1` through `V28`, then `Amount`. Median imputation is applied inside the fitted pipeline. `Time` and `Amount` are standardized, and the PCA components retain their numeric scale. The shipped classifier uses 50 trees, maximum depth 12, minimum split size 5, minimum leaf size 2, and square-root feature sampling. `balanced_subsample` computes class weights for each tree’s bootstrap sample. The separate SMOTE Logistic Regression experiment applied resampling during training only. [Training report](../outputs/training/training_summary.md)

The class-weighted forest was selected by the highest validation average precision, 0.7930. The cutoff maximized F1 on validation and was frozen for test scoring. [Validation comparison](../outputs/training/model_comparison.csv)

## Evaluation

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| Accuracy | 99.95% | 99.95% |
| Precision | 93.33% | 83.12% |
| Recall | 75.68% | 86.49% |
| F1 | 0.8358 | 0.8477 |
| ROC-AUC | 0.9222 | 0.9816 |
| Average precision | 0.7930 | 0.8785 |

The held-out trapezoidal PR-AUC is 0.8781, reported separately from average precision. The confusion matrix has 42,635 true negatives, 13 false positives, 10 false negatives, and 64 true positives. With 74 positive test examples, a small change in fraud detections can move recall substantially. [Official test metrics](../outputs/evaluation/test_metrics.json) · [Evaluation report](../outputs/evaluation/evaluation_report.md)

## Limitations and operational boundaries

- This is an academic prototype based on a short historical sample of European transactions. The evaluation cannot establish performance on current populations or other feature distributions.
- The released PCA components have limited interpretability. Custom inputs require the same feature representation.
- The model score is uncalibrated. Potential fraud classifications are review signals, and both missed fraud and false alerts occur.
- The evaluation uses anonymized features and provides no subgroup fairness assessment. Production use would require fresh temporal validation, calibrated scores, monitoring, and operational controls.

The complete model settings, package versions, split fingerprints, and recorded duration are in the [model metadata](../models/model_metadata.json).
