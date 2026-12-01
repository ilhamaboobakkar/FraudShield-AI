# Exploratory data analysis findings

**Credit Card Fraud Detection Using Machine Learning · Phase 3, Step 4**

## 1. Dataset overview

The Kaggle release contains anonymized transactions from European cardholders over two days in September 2013. The original file contains **284,807 transactions and 31 columns**. Its 30 numeric predictors are `Time`, `Amount`, and `V1`–`V28`. The latter are anonymized principal-component scores. The binary target `Class` uses 0 for genuine and 1 for fraudulent. [Publisher's dataset card](https://www.kaggle.com/mlg-ulb/creditcardfraud/)

All feature findings and figures below use the **199,364 rows in the raw training partition** of the stratified 70/15/15 split (seed 42). Full-dataset counts are descriptive, and validation and test counts come from the Phase 2 aggregates. Training contains **0 missing cells** and **755 exact duplicate rows** after the first occurrence. Phase 2 retained repeated records and assigned identical feature-and-label rows to the same split. [EDA statistics](eda_statistics.json) · [Phase 2 split report](../split_report.json) · [Figure 01 · Training class counts](charts/01_class_distribution.png)

## 2. Class imbalance findings

| Scope | Transactions | Genuine | Fraudulent | Fraud share |
| --- | ---: | ---: | ---: | ---: |
| Original dataset | 284,807 | 284,315 | 492 | 0.1727% |
| Training | 199,364 | 199,020 | 344 | 0.1725% |
| Validation aggregate | 42,721 | 42,647 | 74 | 0.1732% |
| Test aggregate | 42,722 | 42,648 | 74 | 0.1732% |

Training contains **578.55 genuine transactions per fraud case**. The fraud share is nearly the same across the three saved partitions. The count chart uses a common linear scale, and the prevalence chart adds a labeled 0–1% view so the minority share is legible. [Class distribution data](class_distribution.csv) · [Figure 01 · Training class counts](charts/01_class_distribution.png) · [Figure 02 · Fraud prevalence](charts/02_fraud_percentage.png)

## 3. Transaction amount patterns

Training Amount ranges from **0.00 to 25,691.16** in the original units. Its mean is **88.37**, median **22.00**, and sample standard deviation **249.06**. The middle half lies between **5.62 and 77.00**. The mean above the median and the range in the histogram show a right-skewed distribution with a long upper tail. The histogram uses `log(1 + Amount)` spacing to display both zero amounts and the upper tail. [Figure 03 · Training Amount distribution](charts/03_transaction_amount_distribution.png)

## 4. Fraud versus genuine transaction amounts

| Training class | Rows | Mean | Median | Q1 | Q3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Genuine | 199,020 | 88.32 | 22.00 | 5.68 | 77.00 |
| Fraudulent | 344 | 120.24 | 7.025 | 1.00 | 105.89 |

Fraudulent transactions have a lower median, a higher mean, and a wider interquartile range (**104.89** versus **71.32**). The central ranges overlap. The class difference therefore depends on which part of the distribution is examined. [Figure 04 · Amount boxplots by class](charts/04_amount_by_class_boxplot.png)

## 5. Time-related transaction patterns

Training spans **0–172,792 elapsed seconds** (47.998 hours), with a median of **23.53 hours**. On the two-hour histogram, the largest genuine bin is **20–22 hours** with **13,313 transactions (6.69% of genuine rows)**. The largest fraud bin is **10–12 hours** with **34 transactions (9.88% of fraud rows)**. The class-specific denominators make these within-class activity shares. The chart expresses time in hours since the first recorded transaction. [Figure 05 · Transaction timing by class](charts/05_transaction_time_distribution.png)

## 6. Feature correlations

The strongest absolute training correlation with `Class` is **`V17`, Pearson r = −0.3257**. `V11` and `V4` are positively associated with the fraud label at **+0.1600** and **+0.1353**. The marginal coefficients for `Time` (**−0.0142**) and `Amount` (**+0.0053**) are close to zero. Among predictors, the largest absolute off-diagonal correlation is **`V2` with `Amount` (r = −0.5272)**. These coefficients describe linear associations in the training partition. [Figure 06 · Pearson correlation matrix](charts/06_correlation_heatmap.png) · [Figure 07 · Training features ranked by absolute correlation with Class](charts/07_top_features_correlated_with_fraud.png)

## 7. Selected PCA feature observations

| PCA component | Genuine median | Fraud median | Pearson r with Class |
| --- | ---: | ---: | ---: |
| `V17` | −0.0648 | −5.2048 | −0.3257 |
| `V14` | 0.0525 | −6.9924 | −0.3109 |
| `V12` | 0.1400 | −5.6597 | −0.2660 |
| `V10` | −0.0898 | −4.6047 | −0.2176 |

The four components were selected by absolute training correlation with `Class`. In each panel the fraud median lies below the genuine median, and the two histograms share portions of the score range. These directions describe the released PCA coordinates. The underlying variables are anonymized. [Figure 07 · Training correlation ranking](charts/07_top_features_correlated_with_fraud.png) · [Figure 08 · Selected PCA distributions](charts/08_selected_pca_feature_distributions.png)

## 8. Outlier findings

The training Amount quartiles of **5.62** and **77.00** give an IQR of **71.38**. The 1.5×IQR fences are **−101.45** and **184.07**. The rule flags **22,356 transactions (11.21% of observed amounts)** above the upper fence and **0** below the lower fence. Flagged rows include **61 fraud cases (17.73% of training fraud)** and **22,295 genuine cases (11.20% of genuine rows)**. Fraud accounts for **0.2729% of the flagged group**. This was a descriptive flag, and all rows were retained. [Figure 09 · Amount outlier boxplot and counts](charts/09_amount_outlier_boxplot.png)

## 9. Important patterns relevant to fraud detection

The PCA shifts provide candidates for model comparison. Amount and elapsed time have weak marginal linear associations with `Class`, and the class-specific summaries leave room to investigate nonlinear effects or interactions. The amount-versus-time scatter places both labels in overlapping regions. It displays **5,000 genuine rows sampled with seed 42 and all 344 training fraud cases**, so the points illustrate location and spread under that sampling design. [Figure 04 · Amount by class](charts/04_amount_by_class_boxplot.png) · [Figure 05 · Timing by class](charts/05_transaction_time_distribution.png) · [Figure 08 · Selected PCA distributions](charts/08_selected_pca_feature_distributions.png) · [Figure 10 · Sampled Amount-versus-time scatter](charts/10_amount_vs_time_scatter.png)

## 10. Implications for Logistic Regression

A regularized Logistic Regression model is a suitable linear baseline for assessing the combined PCA associations. Use the existing preprocessing specification and fit `Time` and `Amount` scaling within the training data for each comparison. Compare class weighting and regularization using development data. Treat the marginal rankings as hypotheses, since fitted coefficients will reflect the features jointly. The Amount tail also motivates comparing a log transform as a separately specified development experiment. [Figure 02 · Fraud prevalence](charts/02_fraud_percentage.png) · [Figure 03 · Amount distribution](charts/03_transaction_amount_distribution.png) · [Figure 07 · Training correlation ranking](charts/07_top_features_correlated_with_fraud.png)

## 11. Implications for Random Forest

A Random Forest provides a way to evaluate nonlinear splits and interactions among PCA scores, Amount, and elapsed time. With only **344 training fraud cases**, compare class weighting and tree-complexity controls on development data. The overlapping distributions make the incremental benefit of interactions an empirical question. [Figure 04 · Amount by class](charts/04_amount_by_class_boxplot.png) · [Figure 08 · Selected PCA distributions](charts/08_selected_pca_feature_distributions.png) · [Figure 10 · Sampled Amount-versus-time scatter](charts/10_amount_vs_time_scatter.png)

## 12. Why accuracy alone can be misleading

An always-genuine decision rule would agree with **199,020 of 199,364 training labels (99.8275% accuracy)** while detecting **0 of 344 fraud cases**. This arithmetic reference is based on the observed label counts. It illustrates how the majority class can dominate accuracy. [Figure 01 · Training class counts](charts/01_class_distribution.png) · [Figure 02 · Fraud prevalence](charts/02_fraud_percentage.png)

## 13. Why precision, recall, F1, and PR-AUC matter

| Metric | Interpretation in fraud detection |
| --- | --- |
| Precision | Fraction of flagged transactions that are actually fraudulent. It measures alert quality. |
| Recall | Fraction of actual fraud cases that are flagged. It measures fraud coverage. |
| F1 | Harmonic mean of precision and recall at a chosen threshold. It summarizes their balance. |
| PR-AUC | Area under the precision–recall curve across thresholds. It summarizes how alert quality changes as fraud coverage increases. |

Use fraud as the positive class. Report the precision–recall curve and label **average precision (AP)** explicitly if using it as the scalar PR summary. A no-skill precision reference is the fraud prevalence of the partition being evaluated. Choose an operating threshold on validation data and reserve the test split for final evaluation. [Figure 02 · Observed class imbalance](charts/02_fraud_percentage.png) · [Scikit-learn metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-and-f-measures) · [Saito and Rehmsmeier, 2015](https://doi.org/10.1371/journal.pone.0118432)

## 14. Limitations

- The two-day 2013 sample limits conclusions about longer periods, other populations, and present-day fraud patterns. [Publisher's dataset card](https://www.kaggle.com/mlg-ulb/creditcardfraud/)
- The anonymized PCA coordinates limit interpretation of the underlying banking variables. Marginal Pearson coefficients describe linear association and leave interactions and mechanisms unresolved. [Figure 06 · Correlation matrix](charts/06_correlation_heatmap.png) · [Figure 08 · PCA distributions](charts/08_selected_pca_feature_distributions.png)
- Validation and test each contain **74 fraud cases**. One additional true positive changes recall by about **1.35 percentage points** on either split. [Class distribution data](class_distribution.csv)
- Timing percentages use a different denominator for each class, and the scatter deliberately samples genuine rows. These views describe the plotted distributions. [Figure 05 · Timing by class](charts/05_transaction_time_distribution.png) · [Figure 10 · Sampled scatter](charts/10_amount_vs_time_scatter.png)

## 15. Final EDA conclusion

The evidence supports comparing a regularized linear baseline with a tree ensemble under the same split and precision–recall evaluation plan. Class rarity sets the evaluation priorities, while the PCA shifts and overlap across amount and time provide specific questions for later modeling. [Figure 02 · Fraud prevalence](charts/02_fraud_percentage.png) · [Figure 08 · Selected PCA distributions](charts/08_selected_pca_feature_distributions.png) · [Figure 10 · Sampled scatter](charts/10_amount_vs_time_scatter.png)

## How to Explain EDA to the Project Evaluator

1. **Establish the scope.** Feature findings come from training and full-file counts describe the source. Point out **344 fraud cases among 199,364 training transactions**. [Figure 01 · Training counts](charts/01_class_distribution.png)
2. **Walk through the evidence.** Use Amount medians to illustrate class differences, then show which anonymized PCA scores shift between classes. [Figure 04 · Amount by class](charts/04_amount_by_class_boxplot.png) · [Figure 08 · PCA distributions](charts/08_selected_pca_feature_distributions.png)
3. **Connect the evidence to evaluation.** Explain how an always-genuine rule achieves **99.8275%** agreement with the training labels while producing zero fraud alerts. Describe precision as alert quality and recall as fraud coverage. [Figure 02 · Fraud prevalence](charts/02_fraud_percentage.png)
4. **State the conclusion.** Present Logistic Regression and Random Forest as candidates to compare using later validation results. Identify the sampled genuine rows when presenting the scatter. [Figure 10 · Sampled scatter](charts/10_amount_vs_time_scatter.png)
