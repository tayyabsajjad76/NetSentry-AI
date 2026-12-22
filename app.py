"""Entry point: page setup, navigation and shared styling."""
import streamlit as st

from components.sidebar import apply_style, render_sidebar

st.set_page_config(page_title="NIDS | SOC Dashboard", page_icon="🛡️", layout="wide")
apply_style()

pages = [
    st.Page("pages/01_Overview.py", title="Overview", icon="📊", default=True),
    st.Page("pages/02_Dataset_Explorer.py", title="Dataset Explorer", icon="🗂️"),
    st.Page("pages/03_Traffic_Analysis.py", title="Traffic Analysis", icon="📈"),
    st.Page("pages/04_Model_Comparison.py", title="Models & Training", icon="🧠"),
    st.Page("pages/05_Intrusion_Detection.py", title="Intrusion Detection", icon="🚨"),
    st.Page("pages/06_Detection_History.py", title="Detection History", icon="🕘"),
    st.Page("pages/07_Security_Reports.py", title="Security Reports", icon="📄"),
]
page = st.navigation(pages)
render_sidebar()
page.run()
