# Phase 4 training summary

Validation scores come from the original Phase 2 validation split. Thresholds maximize validation F1. The table uses those thresholds, and the scores are uncalibrated Class 1 estimates for review.

| Model | Fit time (s) | Cutoff | Average precision | ROC-AUC | Accuracy | Precision | Recall | F1 | F2 | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `weighted_random_forest` | 35.14 | 0.3386318023 | 0.7930 | 0.9222 | 0.9995 | 0.9333 | 0.7568 | 0.8358 | 0.7865 | 42643 / 4 / 18 / 56 |
| `tuned_random_forest` | 69.02 | 0.4981477551 | 0.7631 | 0.9613 | 0.9995 | 1.0000 | 0.7162 | 0.8346 | 0.7593 | 42647 / 0 / 21 / 53 |
| `random_forest` | 44.43 | 0.4353959201 | 0.7586 | 0.9453 | 0.9995 | 0.9815 | 0.7162 | 0.8281 | 0.7571 | 42646 / 1 / 21 / 53 |
| `logistic_regression` | 1.32 | 0.2007833205 | 0.6864 | 0.9649 | 0.9992 | 0.8519 | 0.6216 | 0.7188 | 0.6571 | 42639 / 8 / 28 / 46 |
| `smote_logistic_regression` | 1.61 | 0.9394088334 | 0.6836 | 0.9492 | 0.9993 | 0.8387 | 0.7027 | 0.7647 | 0.7263 | 42637 / 10 / 22 / 52 |
| `weighted_logistic_regression` | 1.99 | 0.9999997986 | 0.6812 | 0.9396 | 0.9993 | 0.9107 | 0.6892 | 0.7846 | 0.7244 | 42642 / 5 / 23 / 51 |

## Selected model

`weighted_random_forest` ranked first with validation average precision of 0.793031. Its saved cutoff is `0.3386318023100041`. The selection policy uses optimized F1, recall, and fit time for ties.

The training timestamp uses the source artifact save time because the original run did not record an exact fit timestamp.

The fitted pipeline and metadata are saved in `models/best_model.joblib` and `models/model_metadata.json`.

## Automated validation

Pytest recorded 99 passed, 0 failed, 0 skipped, and 4 warnings.
