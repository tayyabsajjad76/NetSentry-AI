import pandas as pd
import plotly.express as px
import streamlit as st

from components import charts
from components.metrics import metric_row, percent
from services import dataset_service as ds
from services import training_service
from services.model_loader import load_bundle, select_task

st.title("Models & Training")
df = st.session_state.get("df")

with st.expander("Train the four models", expanded=df is not None):
    if df is None or not ds.label_column(df):
        st.info("Load a labelled CSV in Dataset Explorer to train.")
    else:
        task = st.radio("Task", ["binary", "multiclass"], horizontal=True, format_func=str.title)
        max_rows = st.select_slider("Maximum training + test records",
                                    [20_000, 50_000, 100_000, 200_000, 500_000], value=50_000)
        use_port = st.checkbox("Use port numbers as features (can inflate scores)")
        st.caption("Training replaces the saved models of the same task.")
        if st.button("Train models", type="primary"):
            bar = st.progress(0.0, "Preparing data...")
            try:
                training_service.train(df, task, use_port, max_rows, bar.progress)
                st.success("Training finished and models saved.")
            except (ValueError, MemoryError) as error:
                st.error(f"Training failed: {error or 'not enough memory. Use fewer records.'}")

st.subheader("Comparison")
chosen_task = select_task("Show results for")
if chosen_task is None:
    st.info("No evaluation results yet. Train the models first.")
    st.stop()
try:
    meta = load_bundle(chosen_task)["meta"]
except ValueError as error:
    st.error(str(error))
    st.stop()

st.caption(f"Trained {meta['trained_at']} | {meta['train_rows']:,} train, {meta['test_rows']:,} "
           f"test | {len(meta['features'])} features | {meta['duplicates_removed']:,} duplicates "
           "removed before split")
if meta["skipped_classes"]:
    st.warning("Left out (fewer than 5 records): " + ", ".join(meta["skipped_classes"]))
if chosen_task == "multiclass":
    st.caption("Precision, recall and F1 are macro averages.")

names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score",
         "false_positive_rate": "False positive rate"}
table = pd.DataFrame({m: {names[k]: r[k] for k in names} for m, r in meta["results"].items()}).T
st.dataframe(table.style.format(percent, na_rep="N/A"), width="stretch")
st.success(f"Highest F1-score: {meta['best_model']}")

long = table.drop(columns="False positive rate").reset_index().melt("index", var_name="Metric")
fig = px.bar(long, x="Metric", y="value", color="index", barmode="group",
             title="Model comparison")
fig.update_layout(yaxis_tickformat=".0%", legend_title="", yaxis_title="Score")
charts.show(fig)

name = st.selectbox("Model details", list(meta["results"]))
result = meta["results"][name]
metric_row([("Accuracy", percent(result["accuracy"])), ("F1-score", percent(result["f1"])),
            ("False positive rate", percent(result["false_positive_rate"]))])
classes = meta["classes"]
matrix = pd.DataFrame(result["confusion_matrix"], index=classes, columns=classes)
matrix.index.name, matrix.columns.name = "Actual", "Predicted"
charts.heatmap(matrix, f"Confusion matrix: {name}")
st.markdown("**Classification report**")
report = pd.DataFrame({k: v for k, v in result["report"].items() if isinstance(v, dict)}).T
st.dataframe(report.round(4), width="stretch")
