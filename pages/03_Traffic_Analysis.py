import numpy as np
import plotly.express as px
import streamlit as st

from components import charts
from components.metrics import require_dataset
from services import dataset_service as ds

st.title("Network Traffic Analysis")
df = require_dataset().replace([np.inf, -np.inf], np.nan)
label = ds.label_column(df)
traffic = ds.traffic_class(df[label]) if label else None


def column_or_note(title, *aliases):
    name = ds.find_column(df, title, *aliases)
    if name is None:
        st.info(f"'{title}' is not in this dataset, so this chart is unavailable.")
    return name


def histogram(title, *aliases):
    name = column_or_note(title, *aliases)
    if name is None:
        return
    values = df[name]
    if not np.issubdtype(values.dtype, np.number) or values.notna().sum() == 0:
        st.info(f"'{name}' has no numeric values.")
        return
    keep = values.dropna().index
    if len(keep) > 20_000:
        keep = keep.to_series().sample(20_000, random_state=42).index
    logged = np.log10(values.loc[keep].clip(lower=0) + 1)
    fig = px.histogram(x=logged, color=None if traffic is None else traffic.loc[keep],
                       nbins=50, title=name, color_discrete_map=charts.COLORS,
                       barmode="overlay")
    fig.update_layout(xaxis_title="log10(value + 1)", legend_title="")
    charts.show(fig)


if label:
    left, right = st.columns(2)
    with left:
        charts.donut(traffic.value_counts(), "Normal vs malicious")
    with right:
        charts.bar(df[label].value_counts(), "Attack categories", log_y=True)
else:
    st.info("No label column, so normal vs attack charts are unavailable.")

st.subheader("Protocols and ports")
for column, (title, alias) in zip(st.columns(3), [("Protocol", "proto"),
                                                  ("Source Port", "src_port"),
                                                  ("Destination Port", "dst_port")]):
    with column:
        name = column_or_note(title, alias)
        if name:
            counts = df[name].value_counts().head(15)
            if title == "Protocol":
                counts = counts.rename(index={6: "TCP", 17: "UDP", 1: "ICMP", 0: "Other (0)"})
            charts.bar(counts, f"Top {title.lower()} values")

st.subheader("Flow duration and packet counts")
specs = [[("Flow Duration",)], [("Total Fwd Packets", "Total Fwd Packet")],
         [("Total Backward Packets", "Total Bwd Packets", "Total Bwd packets")]]
for column, spec in zip(st.columns(3), specs):
    with column:
        histogram(*spec[0])

st.subheader("Forward vs backward traffic (bytes)")
left, right = st.columns(2)
with left:
    histogram("Total Length of Fwd Packets", "Total Length of Fwd Packet", "TotLen Fwd Pkts")
with right:
    histogram("Total Length of Bwd Packets", "Total Length of Bwd Packet", "TotLen Bwd Pkts")

st.subheader("Traffic statistics")
numeric = df.select_dtypes("number")
if numeric.empty:
    st.info("There are no numeric columns.")
    st.stop()
st.dataframe(numeric.describe().T, width="stretch")

st.subheader("Feature correlation")
usable = numeric.loc[:, numeric.nunique() > 1]
if usable.shape[1] < 2:
    st.info("At least two changing numeric columns are needed.")
else:
    chosen = st.multiselect("Features", list(usable.columns), default=list(usable.columns)[:15])
    if len(chosen) >= 2:
        sample = usable[chosen].sample(min(len(usable), 20_000), random_state=42)
        charts.heatmap(sample.corr().round(2), "Correlation", fmt=False, scale="RdBu_r",
                       zmin=-1, zmax=1)
