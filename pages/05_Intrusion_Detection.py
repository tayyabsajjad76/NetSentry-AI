import numpy as np
import pandas as pd
import streamlit as st

from components.metrics import empty_state, metric_row
from services import dataset_service as ds
from services import history_service, prediction_service
from services.model_loader import load_bundle, select_task

st.title("Intrusion Detection")
task = select_task()
if task is None:
    empty_state("Detection needs a trained model.", "pages/04_Model_Comparison.py",
                "Train models")
    st.stop()
try:
    bundle = load_bundle(task)
except ValueError as error:
    st.error(str(error))
    st.stop()
meta = bundle["meta"]
names = list(meta["results"])
model = st.selectbox("Model", names, index=names.index(meta["best_model"]))
save = st.checkbox("Save results to Detection History", value=True)

batch, single = st.tabs(["CSV file", "Single record"])
with batch:
    file = st.file_uploader("Network traffic CSV", type="csv", key="detect_file")
    if file and st.button("Run detection", type="primary"):
        try:
            with st.spinner("Predicting..."):
                frame, total = ds.load_csv(file.getvalue(), 100_000)
                results = prediction_service.predict(frame, bundle, model)
                if save:
                    history_service.save(results, file.name)
            st.session_state["last_results"] = results
            st.session_state["last_note"] = (
                f"{file.name}: random sample of {len(frame):,} of {total:,} rows"
                if total > len(frame) else f"{file.name}: all {total:,} rows")
        except ValueError as error:
            st.error(str(error))
    results = st.session_state.get("last_results")
    if results is not None:
        st.caption(st.session_state["last_note"])
        bad = int((results["Classification"] == "Malicious").sum())
        metric_row([("Records", f"{len(results):,}"), ("Benign", f"{len(results) - bad:,}"),
                    ("Malicious", f"{bad:,}")])
        if bad:
            st.error(f"⚠️ {bad:,} potentially malicious record(s) detected.")
        else:
            st.success("No malicious records detected by this model.")
        only = st.toggle("Show malicious only")
        view = results[results["Classification"] == "Malicious"] if only else results
        st.dataframe(view.head(5000), width="stretch", hide_index=True)
        st.caption("Confidence is the model's own probability, not a guarantee. "
                   "Table shows up to 5,000 rows; the CSV has all.")
        st.download_button("Download predictions (CSV)", results.to_csv(index=False),
                           "predictions.csv", "text/csv")

with single:
    features = meta["features"]
    df = st.session_state.get("df")
    source = st.radio("Start from", ["Empty record", "Row of loaded dataset"], horizontal=True)
    record = pd.DataFrame([[np.nan] * len(features)], columns=features)
    row = 0
    if source == "Row of loaded dataset":
        if df is None:
            st.info("No dataset is loaded.")
            st.stop()
        missing = [f for f in features if f not in df.columns]
        if missing:
            st.error("The loaded dataset lacks: " + ", ".join(missing))
            st.stop()
        row = int(st.number_input("Row number", 0, len(df) - 1, 0))
        record = df.iloc[[row]][features].reset_index(drop=True)
    st.caption("Edit values below. Every feature is required.")
    values = record.T.astype(float)
    values.columns = ["Value"]
    edited = st.data_editor(values, width="stretch", key=f"editor_{task}_{source}_{row}")
    if st.button("Predict record"):
        entry = edited.T.reset_index(drop=True)
        blank = [f for f in features if pd.isna(entry.at[0, f])]
        if blank and source == "Empty record":
            st.error(f"Fill all features. {len(blank)} are empty.")
        else:
            try:
                result = prediction_service.predict(entry, bundle, model)
                if save:
                    history_service.save(result, "single record")
                first = result.iloc[0]
                text = (f"{first['Classification']} | {first['Attack Category']} | "
                        f"confidence {first['Confidence']:.1%}")
                (st.error if first["Classification"] == "Malicious" else st.success)(text)
                if first["Imputed Values"]:
                    st.warning(f"{first['Imputed Values']} empty/infinite value(s) were filled "
                               "with training medians.")
            except ValueError as error:
                st.error(str(error))
