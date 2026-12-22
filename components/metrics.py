"""Metric cards and empty states."""
import streamlit as st


def metric_row(items):
    """items: list of (label, value) pairs shown side by side."""
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def percent(value):
    return "N/A" if value is None else f"{value * 100:.2f}%"


def empty_state(message, page=None, link_label=None):
    st.info(message)
    if page:
        st.page_link(page, label=link_label, icon="➡️")


def require_dataset():
    """Return the loaded dataset, or show an empty state and stop the page."""
    df = st.session_state.get("df")
    if df is None:
        empty_state("No dataset loaded yet.", "pages/02_Dataset_Explorer.py",
                    "Upload a CSV in Dataset Explorer")
        st.stop()
    return df
