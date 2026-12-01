"""FraudShield AI Streamlit entry point and page routing."""

import streamlit as st

from ui.components import footer, sidebar_brand
from ui.theme import APP_ICON, apply_theme


def main() -> None:
    st.set_page_config(page_title="FraudShield AI", page_icon=APP_ICON if APP_ICON.is_file() else None,
                       layout="wide", initial_sidebar_state="auto")
    apply_theme()

    def single_view() -> None:
        from ui.views.inference import show_single_transaction

        show_single_transaction()

    def batch_view() -> None:
        from ui.views.batch import show_batch_analysis

        show_batch_analysis()

    def analytics_view() -> None:
        from ui.views.analytics import show_data_analytics

        show_data_analytics()

    def performance_view() -> None:
        from ui.views.performance import show_model_performance

        show_model_performance()

    single = st.Page(single_view, title="Single Transaction Prediction", icon=":material/search:", url_path="single-transaction")
    batch = st.Page(batch_view, title="Batch CSV Analysis", icon=":material/upload_file:", url_path="batch-csv")
    performance = st.Page(performance_view, title="Model Performance", icon=":material/analytics:", url_path="model-performance")

    def dashboard() -> None:
        from ui.views.dashboard import show_dashboard

        show_dashboard(single, batch, performance)

    def about() -> None:
        from ui.views.reports import show_about

        show_about(single, batch, performance)

    pages = [
        st.Page(dashboard, title="Dashboard", default=True, icon=":material/dashboard:"),
        single, batch,
        st.Page(analytics_view, title="Data Analytics", icon=":material/monitoring:", url_path="data-analytics"),
        performance,
        st.Page(about, title="About Project", icon=":material/info:", url_path="about"),
    ]
    active_page = st.navigation(pages, position="hidden")
    with st.sidebar:
        sidebar_brand()
        for page in pages:
            st.page_link(page)
    active_page.run()
    footer()


if __name__ == "__main__":
    main()
