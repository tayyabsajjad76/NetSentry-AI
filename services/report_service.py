"""Build the report tables, CSV text and PDF file."""
import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from fpdf import FPDF

from services import dataset_service as ds


def build_sections(df, bundles, history):
    """Return {title: table}. Only real data is included."""
    sections = {}
    if df is not None:
        rows = [("Rows", len(df)), ("Columns", df.shape[1]),
                ("Missing values", int(df.isna().sum().sum())),
                ("Duplicate rows", int(df.duplicated().sum()))]
        sections["Dataset Overview"] = pd.DataFrame(rows, columns=["Item", "Value"])
        label = ds.label_column(df)
        if label:
            sections["Traffic Statistics"] = (ds.traffic_class(df[label].dropna())
                                              .value_counts().rename_axis("Class")
                                              .reset_index(name="Records"))
            sections["Attack Distribution (dataset labels)"] = (
                df[label].value_counts().rename_axis("Label").reset_index(name="Records"))
    performance = []
    for task, bundle in bundles.items():
        for name, r in bundle["meta"]["results"].items():
            performance.append({"Task": task, "Model": name, **{
                title: None if r[k] is None else round(r[k], 4) for title, k in (
                    ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                    ("F1", "f1"), ("FPR", "false_positive_rate"))}})
    if performance:
        sections["Model Performance"] = pd.DataFrame(performance)
    if not history.empty:
        sections["Detection Summary"] = (history.groupby(["Model", "Classification"])
                                         .size().reset_index(name="Records"))
        alerts = history[history["Classification"] == "Malicious"]
        if not alerts.empty:
            sections["Potential Security Alerts"] = (
                alerts.groupby(["Attack Category", "Model", "Source"])
                .agg(Records=("Detection ID", "size"), Mean_Confidence=("Confidence", "mean"),
                     Latest=("Timestamp", "max"))
                .round(4).reset_index().sort_values("Records", ascending=False))
    return sections


def to_csv(sections):
    return "\n".join(f"{title}\n{table.to_csv(index=False)}" for title, table in sections.items())


def _safe(value):
    return str(value).encode("latin-1", "replace").decode("latin-1")


def _chart(history):
    counts = history["Classification"].value_counts()
    fig, axis = plt.subplots(figsize=(6, 3))
    sns.barplot(x=counts.values, y=counts.index.astype(str), ax=axis, color="#2f81f7")
    axis.set_xlabel("Detections")
    axis.set_ylabel("")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def to_pdf(sections, history):
    pdf = FPDF(orientation="landscape")
    pdf.set_auto_page_break(True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Network Intrusion Detection - Security Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 7, f"Generated {datetime.now():%Y-%m-%d %H:%M}", new_x="LMARGIN", new_y="NEXT")
    for title, table in sections.items():
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, _safe(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=8)
        shown = table.head(40)
        with pdf.table() as grid:
            for row in [list(shown.columns)] + shown.astype(str).values.tolist():
                cells = grid.row()
                for value in row:
                    cells.cell(_safe(value))
        if len(table) > 40:
            pdf.cell(0, 6, f"First 40 of {len(table)} rows. Full data is in the CSV export.",
                     new_x="LMARGIN", new_y="NEXT")
    if not history.empty:
        pdf.add_page()
        pdf.image(_chart(history), w=180)
    return bytes(pdf.output())
