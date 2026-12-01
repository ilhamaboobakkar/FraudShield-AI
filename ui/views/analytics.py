"""Read-only views of original dataset counts and the saved training EDA."""

import re

import plotly.graph_objects as go
import streamlit as st

from ..components import dataset_cards, report_tabs, transaction_mix
from ..data_loader import EDA_DIR, load_dataset, load_json_report, load_partition_counts, load_report_file
from ..report_charts import correlation_heatmap, horizontal_bars, plot, saved_png, saved_scatter
from ..theme import BLUE, CYAN, FRAUD, GRID

_CHARTS = EDA_DIR / "charts"
_REPORT_ERRORS = (OSError, ValueError, KeyError, TypeError)
_PARTITIONS = {"full_dataset": "Original dataset", "train": "Training", "validation": "Validation aggregate",
               "test": "Held-out test aggregate"}


def _overview(training: dict) -> None:
    try:
        dataset = load_dataset()
    except _REPORT_ERRORS:
        st.info("Original dataset counts are unavailable.")
        saved_png(_CHARTS / "01_class_distribution.png", "Training · Genuine versus fraud label counts")
    else:
        st.subheader("Original dataset overview")
        st.caption("Historical European card transactions from September 2013")
        dataset_cards(dataset)
        mix, context = st.columns([1, 1.15])
        with mix:
            st.subheader("Genuine versus fraud")
            st.caption("Original dataset · Label counts")
            transaction_mix(dataset)
        with context, st.container(border=True):
            st.subheader("Why class imbalance matters")
            counts = training.get("class_distribution", {})
            if counts.get("rows") and counts.get("fraudulent_count"):
                st.write(f"In training, {counts['fraudulent_count']:,} of {counts['rows']:,} transactions were labeled fraud "
                         f"({counts['fraudulent_count'] / counts['rows']:.4%}). Predicting genuine for every transaction "
                         f"would reach {counts['genuine_count'] / counts['rows']:.4%} training accuracy and detect zero fraud cases.")
            st.write("Precision measures how many alerts are correct. Recall measures how many fraud cases are detected. "
                     "Average precision summarizes alert quality across cutoffs.")

    st.subheader("Fraud prevalence by partition")
    try:
        table = load_partition_counts()
        fraud = table.loc[table["label"].eq("fraudulent")].copy()
        if fraud.empty:
            raise ValueError("No fraud count rows in the saved distribution.")
    except _REPORT_ERRORS:
        saved_png(_CHARTS / "02_fraud_percentage.png", "Original dataset and saved partitions · Fraud prevalence")
        return

    table["partition"] = table["partition"].replace(_PARTITIONS)
    fraud["partition"] = fraud["partition"].replace(_PARTITIONS)
    figure = go.Figure(go.Bar(
        x=fraud["partition"], y=fraud["percentage"] / 100, marker_color=[BLUE, CYAN, BLUE, BLUE][:len(fraud)],
        customdata=fraud["count"], hovertemplate="%{x}<br>%{y:.4%} fraud · %{customdata:,} cases<extra></extra>",
    ))
    figure.update_yaxes(title="Fraud share", tickformat=".2%", rangemode="tozero", gridcolor=GRID)
    plot(figure, height=290)
    st.caption("Validation and held-out test are shown as aggregate label counts. Feature analysis uses the training split.")
    display = table.rename(columns={"partition": "Dataset or partition", "label": "Class", "count": "Rows", "percentage": "Share (%)"})
    st.dataframe(display, hide_index=True, width="stretch",
                 column_config={"Share (%)": st.column_config.NumberColumn(format="%.4f")})


def _amount_and_time(training: dict) -> None:
    amounts, by_class = st.columns(2)
    with amounts:
        st.subheader("Transaction amount distribution")
        saved_png(_CHARTS / "03_transaction_amount_distribution.png", "Training · Log-spaced bins show zero amounts and the upper tail")
        amount = training.get("numeric_statistics", {}).get("Amount", {})
        if all(amount.get(key) is not None for key in ("mean", "median", "max")):
            st.write(f"Mean amount {amount['mean']:,.2f} · Median {amount['median']:,.2f} · Maximum {amount['max']:,.2f}. "
                     "The higher mean and long upper tail indicate right skew.")
    with by_class:
        st.subheader("Amount by class")
        saved_png(_CHARTS / "04_amount_by_class_boxplot.png", "Training · Amount by observed class, in original units")
        medians = [training.get("amount_by_class", {}).get(label, {}).get("median") for label in ("genuine", "fraudulent")]
        if all(value is not None for value in medians):
            st.write(f"Median amount was {medians[0]:,.2f} for genuine transactions and {medians[1]:,.3f} for fraud cases. "
                     "The distributions overlap.")

    st.subheader("Transaction time analysis")
    saved_png(_CHARTS / "05_transaction_time_distribution.png", "Training · Activity per two-hour bin as a share of each class")
    times = training.get("numeric_statistics", {}).get("Time", {})
    if times.get("median") is not None and times.get("max") is not None:
        st.write(f"Training records span {times['max'] / 3600:.2f} elapsed hours. The median occurs "
                 f"{times['median'] / 3600:.2f} hours after the first transaction in the dataset.")

    st.subheader("Amount versus time")
    scatter_caption = "Training · Sample of genuine transactions and all fraud rows with observed coordinates"
    try:
        figure = saved_scatter(_CHARTS / "10_amount_vs_time_scatter.html")
    except _REPORT_ERRORS:
        saved_png(_CHARTS / "10_amount_vs_time_scatter.png", scatter_caption)
    else:
        st.caption(scatter_caption)
        plot(figure, height=400)
    st.caption("The scatter sampling changes the displayed class mix. Use the overview for class prevalence.")


def _correlations(training: dict) -> None:
    correlations = training.get("correlations", {})
    counts = training.get("class_distribution", {})
    st.subheader("Pearson correlation heatmap")
    try:
        figure = correlation_heatmap(correlations, both_classes=bool(counts.get("genuine_count") and counts.get("fraudulent_count")))
    except _REPORT_ERRORS:
        saved_png(_CHARTS / "06_correlation_heatmap.png", "Training · Pearson correlations")
    else:
        st.caption("Training · Hover over a cell for the coefficient. Class uses 0 for genuine and 1 for fraud.")
        plot(figure, height=590)

    ranking = correlations.get("top_10_by_absolute_class_correlation", [])
    if ranking:
        st.subheader("Strongest associations with Class")
        values = [item["correlation"] for item in ranking]
        figure = horizontal_bars([item["feature"] for item in ranking], values, axis="Pearson r with Class")
        figure.update_traces(marker_color=[BLUE if value < 0 else FRAUD for value in values])
        figure.update_xaxes(range=[-0.4, 0.4] if max(abs(value) for value in values) < 0.4 else [-1, 1])
        plot(figure, height=330)
        st.caption(f"Training · {ranking[0]['feature']} has the strongest absolute correlation with Class "
                   f"(r = {values[0]:+.4f}). Pearson r measures linear association.")

    st.subheader("Selected PCA component distributions")
    saved_png(_CHARTS / "08_selected_pca_feature_distributions.png",
              "Training · Within-class distributions of anonymized components selected by absolute correlation with Class")


def _outliers_and_findings(training: dict) -> None:
    st.subheader("Amount outlier analysis")
    saved_png(_CHARTS / "09_amount_outlier_boxplot.png", "Training · Amounts outside the 1.5×IQR fences")
    outliers = training.get("amount_iqr_outliers", {})
    if outliers.get("observed_count") and outliers.get("upper_fence") is not None:
        st.write(f"{outliers['outlier_count']:,} of {outliers['observed_count']:,} observed amounts "
                 f"({outliers['outlier_count'] / outliers['observed_count']:.2%}) were outside the fences. "
                 f"{outliers['above_upper_fence']:,} exceeded the upper fence of {outliers['upper_fence']:,.2f}. "
                 "This descriptive rule identifies unusually large or small amounts.")

    st.subheader("Phase 3 findings")
    try:
        findings = load_report_file(EDA_DIR / "eda_findings.md").decode("utf-8")
    except _REPORT_ERRORS:
        st.info("The written Phase 3 findings are unavailable. The charts and summaries use the saved EDA data.")
        return
    for name, text in re.findall(r"^## \d+\. ([^\n]+)\n(.*?)(?=^## |\Z)", findings, flags=re.M | re.S):
        if name.startswith(("Transaction amount patterns", "Time-related", "Selected PCA", "Outlier", "Limitations")):
            with st.expander(name):
                st.markdown(re.sub(r"\s*\[[^\]\n]+\]\([^)\n]+\)(?:\s*·)?", "", text).strip())


def show_data_analytics() -> None:
    st.title("Data Analytics")
    st.caption("Historical dataset counts and Phase 3 findings from the raw training split")
    try:
        training = load_json_report(EDA_DIR / "eda_statistics.json")["training_eda"]
    except _REPORT_ERRORS:
        training = {}
        st.warning("The saved training statistics are unavailable. Available Phase 3 charts are shown below.")

    report_tabs("analytics_sections", {
        "Overview": lambda: _overview(training),
        "Amount & time": lambda: _amount_and_time(training),
        "Correlations & PCA": lambda: _correlations(training),
        "Outliers & findings": lambda: _outliers_and_findings(training),
    })
