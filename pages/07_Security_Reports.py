import streamlit as st

from services import history_service, report_service
from services.model_loader import available_tasks, load_bundle

st.title("Security Reports")
bundles = {}
for task in available_tasks():
    try:
        bundles[task] = load_bundle(task)
    except ValueError as error:
        st.warning(str(error))

history = history_service.load()
sections = report_service.build_sections(st.session_state.get("df"), bundles, history)
if not sections:
    st.info("Nothing to report yet. Load a dataset, train models or run a detection.")
    st.stop()

for title, table in sections.items():
    st.subheader(title)
    st.dataframe(table, width="stretch", hide_index=True)

left, right = st.columns(2)
report = report_service.to_csv(sections)
left.download_button("Download CSV report", report,
                     "nids_report.csv", "text/csv")
if right.button("Prepare PDF report"):
    try:
        st.session_state["pdf"] = (report, report_service.to_pdf(sections, history))
    except Exception as error:
        st.error(f"PDF could not be created: {error}")
if st.session_state.get("pdf", ("",))[0] == report:  # hide an outdated PDF
    right.download_button("Download PDF report", st.session_state["pdf"][1], "nids_report.pdf",
                          "application/pdf")
