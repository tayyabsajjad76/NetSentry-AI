"""Validate inputs and run predictions with the saved pipeline."""
import numpy as np
import pandas as pd

from services import dataset_service as ds


def prepare(df, features):
    """Return the model input in training order. Never invents missing columns."""
    if df.empty:
        raise ValueError("There are no records to predict.")
    lookup = {ds.key(c): c for c in df.columns}
    missing = [f for f in features if ds.key(f) not in lookup]
    if missing:
        raise ValueError(f"{len(missing)} required column(s) missing: {', '.join(missing)}")
    x = pd.DataFrame(index=df.index)
    bad = []
    for feature in features:
        source = df[lookup[ds.key(feature)]]
        values = pd.to_numeric(source, errors="coerce")
        text = source.astype("string").str.strip().str.lower()
        invalid = values.isna() & source.notna() & ~text.isin(["", "nan", "inf", "-inf", "infinity"])
        if invalid.any():
            bad.append(feature)
        x[feature] = values.astype(float)
    if bad:
        raise ValueError(f"Non-numeric values in column(s): {', '.join(bad)}")
    return x.replace([np.inf, -np.inf], np.nan)


def predict(df, bundle, model_name):
    meta = bundle["meta"]
    x = prepare(df, meta["features"])
    pipeline = bundle["pipelines"][model_name]
    probabilities = pipeline.predict_proba(x)
    labels = pd.Series(pipeline.classes_[probabilities.argmax(axis=1)], index=x.index)
    category = (labels if meta["task"] == "multiclass"
                else pd.Series("Not available (binary)", index=x.index))
    return pd.DataFrame({
        "Record": x.index,
        "Classification": ds.traffic_class(labels),
        "Attack Category": category,
        "Confidence": probabilities.max(axis=1).round(4),
        "Imputed Values": x.isna().sum(axis=1),
        "Model": model_name,
    }, index=x.index)
