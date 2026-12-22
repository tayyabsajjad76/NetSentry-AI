"""Sidebar status panel and the dashboard's CSS."""
import streamlit as st

from services.model_loader import available_tasks

CSS = """
<style>
[data-testid="stSidebar"] {border-right: 1px solid #22335f;}
[data-testid="stMetric"] {background: #121b36; border: 1px solid #22335f;
    border-left: 4px solid #2f81f7; border-radius: 8px; padding: 12px 16px;}
h1, h2, h3 {letter-spacing: .2px;}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown("### 🛡️ NIDS Console")
        df = st.session_state.get("df")
        if df is None:
            st.caption("Dataset: not loaded")
        else:
            st.caption(f"Dataset: {st.session_state.get('df_name', '')} ({len(df):,} rows)")
        tasks = available_tasks()
        st.caption("Trained models: " + (", ".join(tasks) if tasks else "none yet"))
