"""Project scope and methodology page."""

import streamlit as st
from streamlit.navigation.page import StreamlitPage

from ..components import demo_guide, methodology, model_label, report_tabs
from ..data_loader import ARTIFACT_ERRORS, load_dataset, load_test_summary
from ..theme import TAGLINE


def _project_and_data() -> None:
    st.subheader("Problem statement")
    st.write("Fraud occurs in a small share of card transactions. A detector must identify suspicious activity while "
             "keeping false alerts on genuine purchases manageable. High overall accuracy can conceal poor fraud detection.")
    st.subheader("Proposed solution")
    st.write("Compare supervised classifiers on anonymized transaction features, select a model and operating cutoff on "
             "validation data, and use the fitted pipeline to flag individual transactions and CSV batches for review.")
    st.subheader("Project objectives")
    st.markdown("- Verify the dataset and build reproducible, leakage-aware data splits.\n"
                "- Compare baseline, weighted, resampled and tuned classifiers under severe class imbalance.\n"
                "- Measure alert quality and fraud coverage on a held-out test set.\n"
                "- Demonstrate scoring, interpretation and export in a local application.")

    st.subheader("Dataset source and description")
    st.write("The Kaggle dataset contains anonymized transactions from European cardholders over two days in September 2013. "
             "Worldline and the Machine Learning Group at Université Libre de Bruxelles published the data.")
    try:
        dataset = load_dataset()
    except ARTIFACT_ERRORS:
        st.caption("Historical class counts are unavailable until the saved EDA report is restored.")
    else:
        st.caption(f"Original dataset · {dataset.rows:,} transactions · {dataset.genuine:,} genuine · {dataset.fraud:,} fraud "
                   f"({dataset.fraud_share:.4%})")
    st.markdown("`Time` measures elapsed seconds. `Amount` records the transaction amount. `V1`–`V28` are anonymized "
                "principal components. `Class` is the target, where `0` is genuine and `1` is fraud.")
    st.markdown("[Kaggle reference · Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)")


def _machine_learning() -> None:
    methodology()
    st.subheader("Data preprocessing and exploratory analysis")
    st.write("The 70/15/15 stratified split kept exact duplicate transactions together. Median imputation was fitted on "
             "training data, and the preprocessing pipeline scaled Time and Amount. The PCA columns kept their numeric scale.")
    st.write("Training-only EDA examined label rarity, amount and timing distributions, PCA components, Pearson correlations, "
             "and amount outliers. Data Analytics also reports original dataset counts and aggregate split sizes.")
    st.subheader("Logistic Regression and Random Forest")
    st.write("Logistic Regression served as a regularized linear baseline. Random Forest combined decision trees to model "
             "nonlinear patterns and feature interactions. The project evaluated standard and class-weighted variants of both.")
    st.subheader("Class imbalance and hyperparameter tuning")
    st.write("The training experiments compared weighting with a training-only SMOTE Logistic Regression run. A small "
             "randomized forest search used three stratified group folds and scored average precision. Phase 4 selected "
             "the final pipeline by validation average precision and chose its cutoff by validation F1.")
    st.subheader("Held-out model evaluation")
    try:
        evaluation = load_test_summary()
    except ARTIFACT_ERRORS:
        st.caption("Official metrics are unavailable until the saved Phase 5 evaluation is restored.")
    else:
        st.write(f"The Phase 4 selection was **{model_label(evaluation.model)}**. The frozen cutoff "
                 f"was `{evaluation.threshold}`. On {evaluation.rows:,} held-out rows, precision was "
                 f"**{evaluation.metrics['precision']:.2%}**, recall was **{evaluation.metrics['recall']:.2%}**, "
                 f"and average precision was **{evaluation.metrics['average_precision']:.4f}**.")
    st.caption("Model Performance contains the official metrics, confusion matrix, curves, and held-out comparisons.")


def _application() -> None:
    st.subheader("Application architecture")
    st.markdown("- **Presentation** · Streamlit handles transaction forms, CSV uploads, interactive Plotly charts and downloads.\n"
                "- **Inference** · The application validates feature inputs and uses the cached, checksum-verified joblib pipeline "
                "with its saved cutoff. Batch inference scores the file in one call.\n"
                "- **Reporting** · Dashboard and reporting pages read cached EDA, training and held-out evaluation artifacts.")
    st.subheader("Technology stack")
    st.write("Python, Streamlit, pandas, NumPy, scikit-learn, imbalanced-learn, joblib, Plotly, and pytest.")
    st.subheader("Practical applications")
    st.write("The prototype demonstrates how a review team could prioritize suspicious transactions, compare alert trade-offs, "
             "and export results from historical or otherwise compatible anonymized data.")
    st.subheader("Limitations and future improvements")
    st.write("The historical sample covers a short period. PCA anonymization limits explanation, and the scores are "
             "uncalibrated review signals. A future study could use recent independent time splits, quantify uncertainty, "
             "calibrate scores, and assess drift and the cost of false alerts and missed fraud.")
    st.subheader("Developer information")
    st.write("Developed as an individual college machine learning project using Google Antigravity and Visual Studio Code.")


def show_about(single: StreamlitPage, batch: StreamlitPage, performance: StreamlitPage) -> None:
    st.title("About Project")
    st.header("Credit Card Fraud Detection Using Machine Learning")
    st.caption(f"FraudShield AI · {TAGLINE}")
    st.info("FraudShield AI is an academic prototype. It uses historical data and local scoring. It has no live banking connection.")
    demo_guide(single, batch, performance, expanded=True)
    report_tabs("about_sections", {
        "Project & dataset": _project_and_data,
        "Machine learning": _machine_learning,
        "Application & limitations": _application,
    })
