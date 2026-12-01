"""Present the archived held-out evaluation and Phase 4 model configuration."""

from io import BytesIO
from math import isfinite
from zipfile import ZipFile

import plotly.graph_objects as go
import streamlit as st

from ..components import metric_cards, model_label, report_tabs
from ..data_loader import EVALUATION_DIR, MODELS_DIR, MODEL_METADATA_FILE, TRAINING_DIR, load_csv_report, load_json_report, load_report_file
from ..report_charts import confusion_figure, horizontal_bars, plot, saved_curves, saved_png
from ..theme import BLUE, CYAN, FRAUD, GRID

_CHARTS = EVALUATION_DIR / "charts"
_REPORT_ERRORS = (OSError, ValueError, KeyError, TypeError)
_METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
    "balanced_accuracy": "Balanced accuracy", "specificity": "Specificity", "roc_auc": "ROC-AUC",
    "average_precision": "Average precision", "trapezoidal_pr_auc": "Trapezoidal PR-AUC",
}
_SCORE_METRICS = {"roc_auc", "average_precision", "trapezoidal_pr_auc"}
_EVALUATION_CHARTS = {
    "01_best_model_confusion_matrix.png": "Selected model matrix",
    "02_normalized_confusion_matrix.png": "Normalized matrix",
    "03_model_comparison.png": "Model comparison",
    "04_roc_curves.png": "ROC curves",
    "05_precision_recall_curves.png": "Precision–recall curves",
    "06_precision_recall_f1_comparison.png": "Precision, recall and F1 comparison",
    "07_false_positive_false_negative_comparison.png": "False alerts and missed fraud",
    "08_average_precision_comparison.png": "Average precision and trapezoidal PR-AUC comparison",
    "09_prediction_score_distribution.png": "Prediction score distribution",
    "10_fraud_detection_summary.png": "Fraud detection summary",
}


def _finite(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _metric_text(key: str, value: object) -> str:
    if not _finite(value) or not (0 <= value <= 1):
        return "Unavailable"
    return f"{value:.4f}" if key in _SCORE_METRICS else f"{value:.2%}"


def _load_evaluation() -> tuple[dict, str, dict]:
    report = load_json_report(EVALUATION_DIR / "test_metrics.json")
    name = report["selected_model"]
    selected = report["models"][name]
    if (report.get("status") != "completed" or report.get("evaluation_split") != "test"
            or report.get("positive_label") != 1 or selected.get("selected") is not True):
        raise ValueError("The report does not identify a completed held-out evaluation with a Phase 4 selection.")
    return report, name, selected


def _overview(report: dict, selected: dict) -> None:
    metrics = selected.get("metrics") or {}
    sample = report.get("test_dataset", {})
    if type(sample.get("rows")) is int and type(sample.get("fraud_rows")) is int and sample["rows"] > 0:
        st.caption(f"Held-out test · {sample['rows']:,} transactions · {sample['fraud_rows']:,} labeled fraud "
                   f"({sample['fraud_rows'] / sample['rows']:.4%})")
    metric_cards([(label, _metric_text(key, metrics.get(key)), "fs-cyan" if key in _SCORE_METRICS else "fs-blue")
                  for key, label in _METRICS.items()], description="Selected model held-out test metrics")
    st.caption("Accuracy, precision, recall, F1, balanced accuracy and specificity use the frozen cutoff. "
               "ROC-AUC, average precision and trapezoidal PR-AUC use the saved scores across cutoffs.")

    st.subheader("Confusion matrix")
    matrix = metrics.get("confusion_matrix")
    if (report.get("confusion_matrix_labels") == [0, 1] and isinstance(matrix, list) and len(matrix) == 2
            and all(isinstance(row, list) and len(row) == 2 and all(type(value) is int and value >= 0 for value in row)
                    for row in matrix)):
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        plot(confusion_figure(matrix), height=290)
        st.write(f"The selected model detected **{tp:,} fraud cases (TP)** and missed **{fn:,} (FN)**. "
                 f"It incorrectly flagged **{fp:,} genuine transactions (FP)** and correctly cleared **{tn:,} (TN)**.")
    else:
        saved_png(_CHARTS / "01_best_model_confusion_matrix.png", "Held-out test · Phase 4 selection")
    st.caption("Rows are actual labels. Columns are predictions. Green marks correct classifications and red marks errors.")


def _curves() -> None:
    try:
        roc, pr = saved_curves(_CHARTS / "roc_precision_recall_interactive.html")
    except _REPORT_ERRORS:
        roc = pr = None
    st.subheader("ROC curve")
    if roc is None:
        saved_png(_CHARTS / "04_roc_curves.png", "Held-out test · ROC curves")
    else:
        plot(roc, height=440)
    st.caption("Held-out test · True-positive versus false-positive rates across score cutoffs.")

    st.subheader("Precision–recall curve")
    if pr is None:
        saved_png(_CHARTS / "05_precision_recall_curves.png", "Held-out test · Precision–recall curves")
    else:
        plot(pr, height=440)
    st.caption("Held-out test · The dotted baseline marks fraud prevalence. Average precision weights precision by recall "
               "increments. Trapezoidal PR-AUC integrates the curve using linear interpolation.")


def _comparison(selected: str | None) -> None:
    st.subheader("Held-out model comparison")
    st.caption("The Phase 4 choice was made on validation data. These test comparisons are descriptive.")
    try:
        table = load_csv_report(EVALUATION_DIR / "model_comparison.csv")
        if table.empty or "model" not in table:
            raise ValueError("Model comparison rows are missing.")
    except _REPORT_ERRORS:
        saved_png(_CHARTS / "03_model_comparison.png", "Held-out test · Model comparison")
        saved_png(_CHARTS / "07_false_positive_false_negative_comparison.png", "Held-out test · False positives and false negatives")
        return

    fields = [key for key in _METRICS if key in table and table[key].notna().any()]
    names = table["model"].map(model_label)
    labels = names.where(table["model"].ne(selected), names + " · Phase 4")
    if fields:
        metric = st.selectbox("Compare metric", fields, format_func=_METRICS.__getitem__,
                              index=fields.index("average_precision") if "average_precision" in fields else 0)
        available = table[metric].notna()
        figure = horizontal_bars(labels[available].tolist(), table.loc[available, metric].tolist(), axis=_METRICS[metric])
        figure.update_traces(marker_color=[CYAN if name == selected else BLUE for name in table.loc[available, "model"]])
        figure.update_xaxes(range=[0, 1.01], tickformat=".0%" if metric not in _SCORE_METRICS else ".1f")
        plot(figure, height=320)

    st.subheader("False positives and false negatives")
    if {"false_positives", "false_negatives"}.issubset(table.columns):
        figure = go.Figure()
        for key, label, color in (("false_positives", "False positives", BLUE), ("false_negatives", "False negatives", FRAUD)):
            figure.add_bar(name=label, x=table[key], y=labels, orientation="h", marker_color=color,
                           hovertemplate="%{y}<br>%{x:,} transactions<extra>%{fullData.name}</extra>")
        figure.update_layout(barmode="group", legend={"orientation": "h", "y": 1.03, "yanchor": "bottom"})
        figure.update_xaxes(title="Held-out test transactions", rangemode="tozero", gridcolor=GRID)
        figure.update_yaxes(autorange="reversed", automargin=True)
        plot(figure, height=370)
    else:
        saved_png(_CHARTS / "07_false_positive_false_negative_comparison.png", "Held-out test · False positives and false negatives")

    display = table.assign(model=labels).loc[:, ["model", *fields]].rename(columns={"model": "Model", **_METRICS})
    st.dataframe(display, hide_index=True, width="stretch",
                 column_config={_METRICS[key]: st.column_config.NumberColumn(format="%.4f") for key in fields})
    st.caption("Table metrics are fractions on a scale from 0 to 1. Threshold-based metrics use each model’s recorded cutoff.")


def _importance(name: str) -> None:
    st.subheader("Feature importance")
    try:
        importance = load_csv_report(TRAINING_DIR / "random_forest_feature_importance.csv")
        top = importance.dropna(subset=[name]).nlargest(12, name)
        if top.empty:
            raise ValueError("No importance values were saved for the selected model.")
        figure = horizontal_bars(top["feature"].tolist(), top[name].tolist(), axis="Mean decrease in impurity")
    except _REPORT_ERRORS:
        if name in ("random_forest", "weighted_random_forest"):
            saved_png(TRAINING_DIR / "random_forest_feature_importance.png", "Training · Standard and class-weighted Random Forest")
        else:
            st.caption("The selected model has no saved feature importance report.")
        return
    plot(figure, height=390)
    st.caption("Phase 4 training · Top features by the selected forest’s impurity-based importance. "
               "The V features are anonymized PCA components.")


def _training_details(metadata: dict) -> None:
    st.subheader("Phase 4 training configuration")
    if metadata:
        duration = metadata.get("training_duration_seconds")
        strategy = metadata.get("imbalance_strategy", {})
        if _finite(duration) and duration >= 0:
            st.write(f"**Recorded training duration** · {duration:,.2f} s")
        if "class_weight" in strategy:
            weight = strategy["class_weight"]
            st.write(f"**Class weighting** · {'Per-tree balanced class weights' if weight == 'balanced_subsample' else weight or 'None'}")
        if type(strategy.get("smote")) is bool:
            st.write(f"**SMOTE for the selected model** · {'Used' if strategy['smote'] else 'Disabled'}")
        parameters = metadata.get("hyperparameters")
        if parameters:
            key_parameters = {"n_estimators": "Trees", "max_depth": "Maximum depth", "min_samples_split": "Minimum samples to split",
                              "min_samples_leaf": "Minimum samples per leaf", "max_features": "Features per split",
                              "random_state": "Random seed"}
            summary = " · ".join(f"**{label}** {parameters[key]}" for key, label in key_parameters.items() if key in parameters)
            if summary:
                st.markdown(summary)
            with st.expander("Full saved hyperparameters"):
                st.json(parameters)
        _importance(metadata["model_name"])
    else:
        st.info("The Phase 4 model configuration is unavailable.")

    st.subheader("Model limitations")
    st.markdown("- The evaluation uses a historical holdout from a short 2013 sample. Transfer to later periods and other "
                "populations remains unmeasured.\n"
                "- The anonymized PCA components limit interpretation of the underlying transaction attributes.\n"
                "- Scores are uncalibrated estimates for review. The recorded test metrics describe this split and cutoff.")


def _downloads() -> None:
    st.subheader("Evaluation files")
    for column, (label, filename, mime) in zip(st.columns(3), (
        ("Download model comparison CSV", "model_comparison.csv", "text/csv"),
        ("Download evaluation report", "evaluation_report.md", "text/markdown"),
        ("Download classification report", "classification_report.csv", "text/csv"),
    ), strict=True):
        try:
            payload = load_report_file(EVALUATION_DIR / filename)
        except OSError:
            column.caption(f"{label.removeprefix('Download ')} unavailable.")
        else:
            column.download_button(label, payload, filename, mime, on_click="ignore", width="stretch", icon=":material/download:")

    files = [name for name in _EVALUATION_CHARTS if (_CHARTS / name).is_file()]
    if not files:
        st.info("Saved evaluation charts are unavailable.")
        return
    chosen = st.multiselect("Charts to include in the ZIP", files, format_func=_EVALUATION_CHARTS.__getitem__,
                            default=[name for name in files if name[:2] in {"01", "04", "05", "07"}])
    if chosen:
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name in chosen:
                try:
                    archive.writestr(name, load_report_file(_CHARTS / name))
                except OSError:
                    st.caption(f"{_EVALUATION_CHARTS[name]} became unavailable.")
            included = bool(archive.namelist())
        if included:
            st.download_button("Download selected evaluation charts", buffer.getvalue(), "fraudshield-evaluation-charts.zip",
                               "application/zip", on_click="ignore", icon=":material/download:")


def show_model_performance() -> None:
    st.title("Model Performance")
    st.caption("Phase 5 held-out test results at the frozen Phase 4 validation cutoffs")
    try:
        report, name, selected = _load_evaluation()
    except _REPORT_ERRORS:
        report, name, selected = {}, None, {}
        st.warning("The selected-model held-out metrics are unavailable. Saved charts and downloads appear where available.")

    try:
        metadata = load_json_report(MODELS_DIR / MODEL_METADATA_FILE)
    except _REPORT_ERRORS:
        metadata = {}
    if selected and metadata and (
        metadata.get("model_name") != name or metadata.get("artifact_sha256") != selected.get("artifact_sha256")
        or metadata.get("classification_threshold") != selected.get("threshold")
    ):
        st.warning("The saved evaluation and model metadata disagree. Results below describe the archived Phase 5 evaluation.")
        metadata = {}

    model_name = name or metadata.get("model_name")
    if model_name:
        with st.container(border=True):
            st.caption("Selected in Phase 4")
            st.subheader(model_label(model_name))
            details = " · ".join(str(metadata[key]) for key in ("algorithm", "model_version") if metadata.get(key))
            if details:
                st.caption(details)
            cutoff = selected.get("threshold", metadata.get("classification_threshold"))
            if _finite(cutoff) and 0 <= cutoff <= 1:
                st.markdown(f"**Frozen cutoff** `{cutoff}` · Scores at or above this cutoff are flagged for review.")
            validation = metadata.get("validation_metrics", {}).get("optimized", {})
            if _finite(validation.get("average_precision")):
                st.caption(f"Validation average precision {validation['average_precision']:.4f} was the primary selection criterion. "
                           "The cutoff was chosen to maximize validation F1.")

    report_tabs("performance_sections", {
        "Test overview": lambda: _overview(report, selected),
        "ROC & precision–recall": _curves,
        "Model comparison": lambda: _comparison(model_name),
        "Training & limitations": lambda: _training_details(metadata),
        "Downloads": _downloads,
    })
