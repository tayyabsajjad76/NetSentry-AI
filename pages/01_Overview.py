import streamlit as st

from components import charts
from components.metrics import empty_state, metric_row, percent
from services import dataset_service as ds
from services import history_service
from services.model_loader import load_bundle, select_task

st.title("Security Overview")
history = history_service.load()
df = st.session_state.get("df")

st.subheader("Detections (model predictions)")
if history.empty:
    empty_state("No detections yet.", "pages/05_Intrusion_Detection.py", "Run a detection")
else:
    total = len(history)
    bad = int((history["Classification"] == "Malicious").sum())
    metric_row([("Analyzed records", f"{total:,}"), ("Normal", f"{total - bad:,}"),
                ("Potentially malicious", f"{bad:,}"), ("Attack percentage", percent(bad / total))])
    left, right = st.columns(2)
    with left:
        charts.donut(history["Classification"].value_counts(), "Normal vs malicious")
    with right:
        attacks = history[(history["Classification"] == "Malicious")
                          & ~history["Attack Category"].str.startswith("Not available")]
        if attacks.empty:
            st.info("No attack categories yet. Use a multiclass model to see them.")
        else:
            charts.bar(attacks["Attack Category"].value_counts(), "Attack categories")

st.subheader("Model performance (test split)")
task = select_task()
if task is None:
    empty_state("No trained models yet.", "pages/04_Model_Comparison.py", "Train models")
else:
    try:
        meta = load_bundle(task)["meta"]
        names = list(meta["results"])
        name = st.selectbox("Model", names, index=names.index(meta["best_model"]))
        r = meta["results"][name]
        metric_row([("Accuracy", percent(r["accuracy"])), ("Precision", percent(r["precision"])),
                    ("Recall", percent(r["recall"])), ("F1-score", percent(r["f1"]))])
    except ValueError as error:
        st.error(str(error))

if df is not None and ds.label_column(df):
    st.subheader("Loaded dataset (true labels)")
    labels = df[ds.label_column(df)].dropna()
    left, right = st.columns(2)
    with left:
        charts.donut(ds.traffic_class(labels).value_counts(), "Dataset: normal vs malicious")
    with right:
        charts.bar(labels.value_counts(), "Dataset: labels", log_y=True)

if not history.empty:
    st.subheader("Recent detection activity")
    st.dataframe(history.head(20), width="stretch", hide_index=True)
