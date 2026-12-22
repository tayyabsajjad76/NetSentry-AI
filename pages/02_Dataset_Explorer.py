import pandas as pd
import streamlit as st

from components import charts
from components.metrics import metric_row
from services import dataset_service as ds

st.title("Dataset Explorer")
max_rows = st.select_slider("Maximum rows to load (bigger files are randomly sampled)",
                            [50_000, 100_000, 200_000, 500_000, 1_000_000], value=200_000)
files = st.file_uploader("Upload CIC-IDS2017 style CSV file(s)", type="csv",
                         accept_multiple_files=True)

if files and st.button("Load dataset", type="primary"):
    try:
        frames, total = [], 0
        with st.spinner("Reading..."):
            for file in files:
                frame, rows = ds.load_csv(file.getvalue(), max(1, max_rows // len(files)))
                frames.append(frame)
                total += rows
        st.session_state["df"] = pd.concat(frames, ignore_index=True)
        st.session_state["df_name"] = ", ".join(f.name for f in files)
        st.session_state["df_total"] = total
        st.rerun()
    except ValueError as error:
        st.error(str(error))

df = st.session_state.get("df")
if df is None:
    st.info("Choose a CSV file, then press Load dataset.")
    st.stop()

total = st.session_state.get("df_total", len(df))
if total > len(df):
    st.warning(f"Showing a random sample of {len(df):,} of {total:,} rows. "
               "All statistics describe the sample; rare attacks may be under-represented.")

metric_row([("Rows", f"{len(df):,}"), ("Columns", df.shape[1]),
            ("Missing values", f"{int(df.isna().sum().sum()):,}"),
            ("Duplicate rows", f"{int(df.duplicated().sum()):,}")])

preview, columns, stats, target = st.tabs(["Search & preview", "Columns", "Statistics", "Target"])
with preview:
    left, mid, right = st.columns(3)
    column = left.selectbox("Column", df.columns)
    text = mid.text_input("Contains")
    limit = right.number_input("Rows to show", 10, 5000, 100)
    view = df
    if text:
        view = df[df[column].astype(str).str.contains(text, case=False, regex=False, na=False)]
    st.caption(f"{len(view):,} matching rows")
    st.dataframe(view.head(int(limit)), width="stretch")
with columns:
    info = pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values,
                         "Missing": df.isna().sum().values,
                         "Missing %": (df.isna().mean() * 100).round(2).values,
                         "Unique": df.nunique().values})
    st.dataframe(info, width="stretch", hide_index=True)
with stats:
    numeric = df.select_dtypes("number").replace([float("inf"), float("-inf")], float("nan"))
    if numeric.empty:
        st.info("There are no numeric columns.")
    else:
        st.dataframe(numeric.describe().T, width="stretch")
with target:
    label = ds.label_column(df)
    if not label:
        st.info("No label column found (expected 'Label').")
    else:
        charts.bar(df[label].value_counts(), "Class distribution", log_y=True)
