"""Reusable Plotly charts with one consistent look."""
import plotly.express as px
import streamlit as st

COLORS = {"Benign": "#2f81f7", "Malicious": "#f85149"}


def show(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch", theme=None)


def donut(counts, title):
    """counts: Series indexed by category name."""
    names = counts.index.astype(str)
    show(px.pie(names=names, values=counts.values, hole=0.55, title=title,
                color=names, color_discrete_map=COLORS))


def bar(counts, title, x_title="", log_y=False):
    fig = px.bar(x=counts.index.astype(str), y=counts.values, title=title, log_y=log_y,
                 color_discrete_sequence=["#2f81f7"])
    fig.update_layout(xaxis_title=x_title, yaxis_title="Records")
    fig.update_xaxes(type="category")
    show(fig)


def heatmap(matrix, title, fmt=True, scale="Blues", zmin=None, zmax=None):
    fig = px.imshow(matrix, title=title, text_auto=fmt, aspect="auto",
                    color_continuous_scale=scale, zmin=zmin, zmax=zmax)
    show(fig)
