"""Overview of the historical dataset and the finalized model."""

import streamlit as st
from streamlit.navigation.page import StreamlitPage

from ..components import dataset_cards, demo_guide, heldout_overview, methodology, transaction_mix, welcome
from ..data_loader import ARTIFACT_ERRORS, load_dataset, load_model, load_test_summary


def show_dashboard(single_page: StreamlitPage, batch_page: StreamlitPage, performance_page: StreamlitPage) -> None:
    issues = []

    def load_available(loader, label):
        try:
            return loader()
        except ARTIFACT_ERRORS:
            issues.append(f"{label} unavailable. Check the local project artifacts.")

    model = load_available(load_model, "Model files")
    dataset = load_available(load_dataset, "Historical statistics")
    evaluation = load_available(load_test_summary, "Held-out evaluation")
    if model and evaluation and (
        model.metadata["model_name"] != evaluation.model or model.metadata["artifact_sha256"] != evaluation.artifact_sha256
        or evaluation.threshold != model.predictor.threshold
    ):
        issues.append("The held-out report references a different model artifact or cutoff.")
        evaluation = None

    name = model.metadata["model_name"] if model else evaluation.model if evaluation else None
    threshold = model.predictor.threshold if model else evaluation.threshold if evaluation else None
    welcome(name, available=model is not None, threshold=threshold)
    single, batch = st.columns(2)
    with single:
        if st.button("Single transaction", icon=":material/search:", type="primary", width="stretch"):
            st.switch_page(single_page)
    with batch:
        if st.button("Batch CSV analysis", icon=":material/upload_file:", width="stretch"):
            st.switch_page(batch_page)
    demo_guide(single_page, batch_page, performance_page)

    for issue in issues:
        st.warning(issue)
    st.subheader("Historical dataset")
    st.caption("Anonymized European card transactions from September 2013.")
    if dataset:
        dataset_cards(dataset)

    mix, performance = st.columns([1, 1.38])
    with mix, st.container(border=True):
        st.subheader("Transaction mix")
        st.caption("Legitimate and fraud labels in the historical dataset")
        if dataset:
            transaction_mix(dataset)
    with performance, st.container(border=True):
        st.subheader("Held-out performance")
        if evaluation:
            st.caption(f"Selected model · {evaluation.rows:,} held-out test transactions")
            heldout_overview(evaluation)
    methodology()
