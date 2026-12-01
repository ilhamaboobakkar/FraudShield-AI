"""Streamlit upload, vectorized inference, and review of local batch predictions."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from streamlit.errors import StreamlitAPIException

from ..batch_data import MAX_COLUMNS, BatchInput, CSVValidationError, batch_row_limit, read_batch_csv, spreadsheet_csv
from ..components import metric_cards, model_label
from ..data_loader import ARTIFACT_ERRORS, ModelSummary, load_demo_transactions, load_model
from ..theme import BLUE, FRAUD, GRID, LEGITIMATE, style_chart

_UPLOAD = "batch_csv_parsed"
_RESULT = "batch_csv_result"
_LABELS = {0: "Likely Legitimate", 1: "Potential Fraud"}
_PREDICTION_COLUMNS = ["predicted_class", "prediction_label", "fraud_score", "threshold"]


@dataclass(frozen=True)
class BatchResult:
    table: pd.DataFrame
    all_csv: bytes
    flagged_csv: bytes
    elapsed_seconds: float


def _clear_batch() -> None:
    st.session_state.pop(_UPLOAD, None)
    st.session_state.pop(_RESULT, None)


def _score_batch(batch: BatchInput, model: ModelSummary) -> BatchResult:
    start = perf_counter()
    scored = model.predictor.predict_batch(batch.features)
    table = batch.original_columns()
    table["predicted_class"] = scored["predicted_class"]
    table["prediction_label"] = scored["predicted_class"].map(_LABELS)
    table["fraud_score"] = scored["fraud_score"]
    table["threshold"] = model.predictor.threshold
    review_columns = list(batch.identifiers.columns)
    if batch.labels is not None:
        review_columns.append("Class")
    review_columns.extend(_PREDICTION_COLUMNS)
    all_csv = spreadsheet_csv(table)
    flagged_csv = spreadsheet_csv(table.loc[table["predicted_class"].eq(1)])
    # Keep features in the parsed upload and downloads. Filters need only review columns.
    review_table = table.loc[:, review_columns]
    return BatchResult(review_table, all_csv, flagged_csv, perf_counter() - start)


def _input_downloads(model: ModelSummary) -> None:
    order = model.metadata["feature_names"]
    try:
        demos = load_demo_transactions(model.metadata)
    except ARTIFACT_ERRORS:
        demos = []
        st.caption("Training demo CSV unavailable. Check the local demo asset and model metadata.")

    template, demo = st.columns(2)
    template.download_button("Download CSV template", spreadsheet_csv(pd.DataFrame(columns=order)),
                             "fraudshield-template.csv", "text/csv", on_click="ignore",
                             icon=":material/download:", width="stretch")
    if demos:
        rows = [{"source_row_id": item.source_row_id, **item.features, "Class": item.source_label} for item in demos]
        demo.download_button("Download training demo CSV", spreadsheet_csv(pd.DataFrame(rows)),
                             "fraudshield-training-demo.csv", "text/csv", on_click="ignore",
                             icon=":material/download:", width="stretch")
        demo.caption("Three selected training examples with their original labels.")


def _charts(table: pd.DataFrame, flagged_count: int, threshold: float) -> None:
    score_chart, class_chart = st.columns(2)
    with score_chart:
        st.subheader("Fraud score distribution")
        counts, edges = np.histogram(table["fraud_score"], bins=20, range=(0, 1))
        figure = go.Figure(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts, width=0.047, marker_color=BLUE,
            customdata=[f"{low:.2f}–{high:.2f}" for low, high in zip(edges[:-1], edges[1:], strict=True)],
            hovertemplate="Score range %{customdata}<br>%{y:,} transactions<extra></extra>",
        ))
        style_chart(figure)
        figure.update_xaxes(title="Model fraud score", range=[0, 1])
        figure.update_yaxes(title="Transactions", gridcolor=GRID, rangemode="tozero", separatethousands=True)
        figure.add_vline(x=threshold, line_dash="dash", line_color=FRAUD, annotation_text="Saved cutoff",
                         annotation_position="top left" if threshold > 0.5 else "top right")
        st.plotly_chart(figure, theme=None, config={"displayModeBar": False})

    with class_chart:
        st.subheader("Prediction distribution")
        counts = [len(table) - flagged_count, flagged_count]
        figure = go.Figure(go.Bar(x=[_LABELS[0], _LABELS[1]], y=counts, marker_color=[LEGITIMATE, FRAUD],
                                 text=[f"{count:,}" for count in counts], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{x}<br>%{y:,} transactions<extra></extra>"))
        style_chart(figure)
        figure.update_yaxes(title="Transactions", gridcolor=GRID, range=[0, max(counts) * 1.18],
                            separatethousands=True)
        st.plotly_chart(figure, theme=None, config={"displayModeBar": False})


def _uploaded_metrics(table: pd.DataFrame) -> None:
    if "Class" not in table:
        return

    actual, predicted = table["Class"], table["predicted_class"]
    with st.container(border=True):
        st.subheader("Uploaded-file evaluation")
        st.caption("These metrics use the labels supplied in this CSV. Official Phase 5 held-out test metrics are on the Model Performance page.")
        st.caption(f"Supplied labels · {(actual == 0).sum():,} genuine · {(actual == 1).sum():,} fraud")
        metrics = {
            "Accuracy": accuracy_score(actual, predicted),
            "Precision": precision_score(actual, predicted, zero_division=0),
            "Recall": recall_score(actual, predicted, zero_division=0),
            "F1-score": f1_score(actual, predicted, zero_division=0),
        }
        metric_cards([(name, f"{value:.2%}", "fs-blue") for name, value in metrics.items()],
                     description="Uploaded-file classification metrics")


def _show_results(result: BatchResult, model: ModelSummary) -> None:
    table = result.table
    flagged = table["predicted_class"].eq(1)
    total, flagged_count = len(table), int(flagged.sum())
    st.subheader("Batch results")
    st.caption(f"{model_label(model.metadata['model_name'])} · Saved cutoff {model.predictor.threshold:.12g} · "
               f"Processing time {result.elapsed_seconds:.3f} s (inference and CSV preparation)")
    metric_cards([
        ("Transactions analyzed", f"{total:,}", "fs-cyan"),
        ("Likely legitimate", f"{total - flagged_count:,}", "fs-legitimate"),
        ("Potential fraud", f"{flagged_count:,}", "fs-fraud"),
        ("Flagged share", f"{flagged_count / total:.2%}", "fs-blue"),
        ("Average fraud score", f"{table['fraud_score'].mean():.4f}", "fs-blue"),
    ], description="Batch prediction summary")
    st.caption("Fraud scores are uncalibrated model estimates. Review high-scoring transactions through your standard checks.")
    _charts(table, flagged_count, model.predictor.threshold)

    st.subheader("Prediction results")
    class_filter, score_filter = st.columns(2)
    selected = class_filter.selectbox("Predicted class", ["All classes", *_LABELS.values()], key="batch_class_filter")
    minimum = score_filter.slider("Minimum fraud score", 0.0, 1.0, step=0.01, key="batch_score_filter")
    visible = table["fraud_score"].ge(minimum)
    if selected != "All classes":
        visible &= table["prediction_label"].eq(selected)
    st.caption(f"Showing {visible.sum():,} of {total:,} transactions. Downloads include the full batch or all flagged rows.")
    if visible.any():
        st.dataframe(table.loc[visible], hide_index=True, height=320)
    else:
        st.info("No transactions match these filters. Try a lower minimum score or select All classes.")

    st.subheader("Highest-scoring flagged transactions")
    if flagged_count:
        highest = table.loc[flagged, "fraud_score"].nlargest(10).index
        st.dataframe(table.loc[highest], hide_index=True)
    else:
        st.info("No transactions reached the saved classification cutoff.")

    all_rows, flagged_rows = st.columns(2)
    all_rows.download_button("Download all predictions", result.all_csv, "fraudshield-predictions.csv", "text/csv",
                             icon=":material/download:", on_click="ignore", width="stretch")
    flagged_rows.download_button("Download flagged transactions", result.flagged_csv, "fraudshield-flagged.csv", "text/csv",
                                 icon=":material/download:", on_click="ignore", width="stretch")
    _uploaded_metrics(table)


def show_batch_analysis() -> None:
    st.title("Batch CSV Analysis")
    st.caption("Score anonymized transactions with the saved FraudShield AI model and review flagged rows.")
    try:
        with st.spinner("Preparing the saved classifier…"):
            model = load_model()
    except ARTIFACT_ERRORS:
        _clear_batch()
        st.warning("The finalized model is unavailable. Check best_model.joblib and model_metadata.json in models/.")
        return

    order = model.metadata["feature_names"]
    try:
        max_rows = batch_row_limit()
    except ValueError as error:
        _clear_batch()
        st.error(str(error))
        return
    max_mb = st.get_option("server.maxUploadSize")
    max_bytes = max_mb * 1024**2
    with st.container(border=True):
        st.subheader("Prepare your CSV")
        st.write(f"Upload up to {max_rows:,} transactions ({max_mb:g} MB, {MAX_COLUMNS} columns) with the 30 numeric model features. "
                 "Include a Class column with 0 for genuine and 1 for fraud to evaluate labels separately.")
        st.caption("Uploads are processed in this server session’s memory. Use anonymized features only and omit payment credentials.")
        _input_downloads(model)
        try:
            # Keep the browser's CSV filter. Handle the suffix below so rejected
            # files produce a user-facing message during the app rerun.
            uploaded = st.file_uploader("Upload transaction CSV", type=["csv", "text/csv"], key="batch_csv_upload")
        except StreamlitAPIException:
            _clear_batch()
            st.error("Choose a UTF-8 file with the .csv extension.")
            return

    if uploaded is None:
        _clear_batch()
        st.caption("Upload a CSV to preview its contents. The training demo is ready to use as downloaded.")
        return
    if "\0" in uploaded.name or not uploaded.name.casefold().endswith(".csv"):
        _clear_batch()
        st.error("Choose a UTF-8 file with the .csv extension.")
        return
    if uploaded.size > max_bytes:
        _clear_batch()
        st.error(f"The CSV exceeds the configured {max_mb:g} MB upload limit.")
        return

    payload = uploaded.getvalue()
    signature = (sha256(payload).digest(), model.metadata["artifact_sha256"], model.predictor.threshold,
                 tuple(order), max_bytes, max_rows)
    cached_signature, batch, error_message = st.session_state.get(_UPLOAD, (None, None, None))
    if signature != cached_signature:
        st.session_state.pop(_RESULT, None)
        try:
            with st.spinner("Validating the CSV…"):
                batch, error_message = read_batch_csv(payload, order, max_bytes=max_bytes, max_rows=max_rows), None
        except CSVValidationError as error:
            batch, error_message = None, str(error)
        except (ValueError, TypeError, OverflowError):
            batch, error_message = None, "The CSV could not be validated. Check the format and numeric feature values."
        st.session_state[_UPLOAD] = (signature, batch, error_message)
    if batch is None:
        st.error(error_message)
        return

    st.subheader("Upload preview")
    st.caption(f"{len(batch.features):,} validated transactions · Showing up to 8 rows.")
    if batch.ignored_columns:
        st.caption(f"Excluded {batch.ignored_columns:,} extra columns. Results retain recognized row identifiers and optional Class labels.")
    st.dataframe(batch.original_columns(limit=8), hide_index=True)
    if st.button("Analyze CSV", type="primary", icon=":material/search:"):
        st.session_state.pop(_RESULT, None)
        try:
            with st.spinner("Scoring transactions with the saved model…"):
                st.session_state[_RESULT] = _score_batch(batch, model)
        except (ValueError, TypeError, OverflowError, FloatingPointError):
            st.error("The saved model could not score this CSV. Check the feature values and try again.")
    result = st.session_state.get(_RESULT)
    if result is not None:
        _show_results(result, model)
