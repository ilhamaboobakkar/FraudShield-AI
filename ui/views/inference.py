"""Single-transaction scoring and training examples."""

from collections.abc import Mapping, Sequence
from csv import DictWriter
from dataclasses import dataclass
from io import StringIO
from math import isfinite
from time import perf_counter

import streamlit as st

from ..components import metric_cards, model_label
from ..data_loader import ARTIFACT_ERRORS, DemoTransaction, load_demo_transactions, load_model

_INPUTS = "single_transaction_inputs"
_DEMO = "single_transaction_demo"
_RESULT = "single_transaction_result"
_FORM_REVISION = "single_transaction_form_revision"
_DEMO_NAMES = {"genuine": "Genuine example", "fraud": "Fraud example", "near_threshold": "Near-cutoff example"}
_SOURCE_LABELS = {0: "Genuine (Class 0)", 1: "Fraud (Class 1)"}


@dataclass(frozen=True)
class TransactionResult:
    features: dict[str, float]
    score: float
    predicted_class: int
    model_name: str
    model_version: str
    artifact_sha256: str
    threshold: float
    elapsed_ms: float
    source: DemoTransaction | None

    @property
    def label(self) -> str:
        return "Potential Fraud" if self.predicted_class == 1 else "Likely Legitimate"


def _input_key(name: str, revision: int) -> str:
    return f"single_transaction_feature_{revision}_{name}"


def _use_demo(demo: DemoTransaction) -> None:
    # repr round-trips the saved float without trimming PCA precision.
    values = {name: repr(value) for name, value in demo.features.items()}
    st.session_state[_INPUTS] = values
    st.session_state[_DEMO] = demo
    st.session_state.pop(_RESULT, None)
    # Remount the form so the browser discards any buffered values from the previous row.
    st.session_state[_FORM_REVISION] = st.session_state.get(_FORM_REVISION, 0) + 1


def _numeric_features(raw: Mapping[str, str], order: Sequence[str]) -> dict[str, float]:
    missing = [name for name in order if not raw[name].strip()]
    if missing:
        raise ValueError(f"Enter a value for {', '.join(missing)}.")
    features = {}
    invalid = []
    negative = []
    for name in order:
        try:
            value = float(raw[name])
        except ValueError:
            invalid.append(name)
            continue
        if not isfinite(value):
            invalid.append(name)
        elif name in ("Time", "Amount") and value < 0:
            negative.append(name)
        else:
            features[name] = value
    errors = []
    if invalid:
        errors.append(f"Enter a finite number for {', '.join(invalid)}.")
    if negative:
        errors.append(f"{', '.join(negative)} must be zero or greater.")
    if errors:
        raise ValueError(" ".join(errors))
    return features


def _prediction_csv(result: TransactionResult) -> str:
    source = result.source
    row = {
        **result.features, "model_name": result.model_name, "model_version": result.model_version,
        "model_artifact_sha256": result.artifact_sha256, "fraud_score": result.score,
        "predicted_class": result.predicted_class, "prediction_label": result.label,
        "classification_threshold": result.threshold, "prediction_time_ms": result.elapsed_ms,
        "training_source_row_id": source.source_row_id if source else "",
        "training_source_label": source.source_label if source else "",
    }
    buffer = StringIO(newline="")
    writer = DictWriter(buffer, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    return buffer.getvalue()


def _show_result(result: TransactionResult) -> None:
    st.subheader("Prediction result")
    fraud = result.predicted_class == 1
    tone = "fraud" if fraud else "legitimate"
    st.html(f'''<section class="fs-outcome fs-outcome-{tone}" aria-label="Transaction classification">
        <span class="fs-status fs-{tone}">Predicted Class {result.predicted_class}</span>
        <strong>{result.label}</strong>
    </section>''')
    metric_cards([
        ("Fraud score", f"{result.score:.12g}", "fs-cyan fs-metric-technical"),
        ("Saved cutoff", f"{result.threshold:.12g}", "fs-blue fs-metric-technical"),
        ("Prediction time", f"{result.elapsed_ms:.2f} ms", "fs-blue fs-metric-technical"),
    ], description="Single transaction metrics")
    st.caption(f"Last submitted transaction · Model {model_label(result.model_name)}")
    if result.source:
        st.caption(f"Training source label · {_SOURCE_LABELS[result.source.source_label]} · Row {result.source.source_row_id:,}")
    if fraud:
        st.write("**Next action** · Queue the transaction for manual review and verify it through the usual review process.")
    else:
        st.write("**Next action** · Continue the standard transaction checks.")
    st.caption("Fraud scores are uncalibrated model estimates for review.")
    st.download_button("Download prediction CSV", data=_prediction_csv(result), file_name="fraudshield-prediction.csv",
                       mime="text/csv", icon=":material/download:", on_click="ignore")


def show_single_transaction() -> None:
    st.title("Single Transaction Prediction")
    st.caption("Enter Time, Amount, and all 28 PCA values, or load a training example.")
    try:
        with st.spinner("Preparing the saved classifier…"):
            model = load_model()
    except ARTIFACT_ERRORS:
        st.warning("The finalized model is unavailable. Check best_model.joblib and model_metadata.json in models/.")
        return

    metadata = model.metadata
    order = metadata["feature_names"]
    demos = []
    try:
        demos = load_demo_transactions(metadata)
    except ARTIFACT_ERRORS:
        st.warning("Training examples unavailable. Check the local demo asset and model metadata.")
    if demos:
        st.subheader("Training examples")
        st.caption("Selected training-set demonstrations. Use held-out test results to assess performance.")
        for column, demo in zip(st.columns(len(demos)), demos, strict=True):
            column.button(_DEMO_NAMES[demo.id], on_click=_use_demo, args=(demo,), width="stretch")

    chosen = next((demo for demo in demos if demo == st.session_state.get(_DEMO)), None)
    if chosen:
        st.caption(f"Loaded row {chosen.source_row_id:,} · Source label {_SOURCE_LABELS[chosen.source_label]}. "
                   "You can edit the values before predicting.")

    saved = st.session_state.get(_INPUTS, {})
    revision = st.session_state.get(_FORM_REVISION, 0)
    for name in order:
        st.session_state.setdefault(_input_key(name, revision), saved.get(name, ""))

    raw = {}
    with st.form(f"single_transaction_{revision}", clear_on_submit=False):
        st.subheader("Transaction details")
        time, amount = st.columns(2)
        raw["Time"] = time.text_input("Time (seconds)", key=_input_key("Time", revision),
                                      help="Elapsed seconds since the first transaction in the source dataset.")
        raw["Amount"] = amount.text_input("Amount", key=_input_key("Amount", revision))
        with st.expander("Advanced features · V1–V28"):
            st.caption("V1–V28 are anonymized principal component analysis (PCA) features. Supply all 28 values from your feature source.")
            pca = [name for name in order if name not in ("Time", "Amount")]
            for index, column in enumerate(st.columns(4)):
                for name in pca[index * 7:(index + 1) * 7]:
                    raw[name] = column.text_input(name, key=_input_key(name, revision))
        submitted = st.form_submit_button("Analyze transaction", type="primary", icon=":material/search:")

    if submitted:
        st.session_state[_INPUTS] = raw
        st.session_state.pop(_RESULT, None)
        try:
            features = _numeric_features(raw, order)
        except ValueError as error:
            st.error(str(error))
        else:
            try:
                with st.spinner("Scoring the transaction…"):
                    start = perf_counter()
                    prediction = model.predictor.predict_one(features)
                    elapsed = (perf_counter() - start) * 1000
            except (ValueError, TypeError, OverflowError, FloatingPointError):
                st.error("The saved model could not score these values. Check the feature values and try again.")
            else:
                source = chosen if chosen and chosen.features == features else None
                st.session_state[_RESULT] = TransactionResult(
                    features, float(prediction["fraud_score"]), int(prediction["predicted_class"]), metadata["model_name"],
                    metadata["model_version"], metadata["artifact_sha256"], model.predictor.threshold, elapsed, source,
                )

    result = st.session_state.get(_RESULT)
    if result and (result.artifact_sha256, result.model_version, result.threshold) == (
        metadata["artifact_sha256"], metadata["model_version"], model.predictor.threshold
    ):
        if chosen and not result.source:
            st.caption("Edited example · The source label shown above applies to the original training row.")
        _show_result(result)
    elif not submitted:
        st.caption("Your score and classification will appear here after you analyze a transaction.")
