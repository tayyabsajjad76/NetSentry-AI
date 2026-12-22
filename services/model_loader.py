"""Load saved model bundles. Only load files that this app created."""
from pathlib import Path

import joblib
import sklearn
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
TASKS = ("binary", "multiclass")


def model_path(task):
    return MODEL_DIR / f"nids_{task}.joblib"


def available_tasks():
    return [t for t in TASKS if model_path(t).exists()]


@st.cache_resource(show_spinner="Loading models...", max_entries=2)
def _load(path, modified):
    return joblib.load(path)


def load_bundle(task):
    """Return {'pipelines':..., 'meta':...}. Raises ValueError with a readable message."""
    path = model_path(task)
    if not path.exists():
        raise ValueError("No trained model found. Train one on the Models page.")
    try:
        bundle = _load(str(path), path.stat().st_mtime)
        saved = bundle["meta"]["sklearn_version"]
    except Exception as error:
        raise ValueError(f"Model file could not be loaded ({error}). Train the models again.")
    if saved != sklearn.__version__:
        raise ValueError(f"Model was saved with scikit-learn {saved}, installed is "
                         f"{sklearn.__version__}. Train the models again.")
    return bundle


def select_task(label="Classification type"):
    """Selectbox over the trained tasks; None when nothing is trained."""
    tasks = available_tasks()
    if not tasks:
        return None
    return st.selectbox(label, tasks, format_func=str.title)
