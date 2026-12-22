"""The ML engine's training side: one method for all four models."""
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from services import dataset_service as ds
from services.model_loader import model_path

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "KNN"]


def _build(name):
    """Preprocessing and model live in one Pipeline, so they are fitted on training data only."""
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if name in ("Logistic Regression", "KNN"):
        steps.append(("scaler", StandardScaler()))
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    return Pipeline(steps + [("model", models[name])])


def _evaluate(y_true, y_pred, classes, binary):
    if binary:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", pos_label="Malicious", zero_division=0)
    else:
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0)
    benign_true = ds.is_benign(pd.Series(y_true)).to_numpy()
    benign_pred = ds.is_benign(pd.Series(y_pred)).to_numpy()
    fpr = float((~benign_pred[benign_true]).mean()) if benign_true.any() else None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "false_positive_rate": fpr,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "report": classification_report(y_true, y_pred, labels=classes,
                                        output_dict=True, zero_division=0),
    }


def train(df, task, use_port=False, max_rows=100_000, progress=None):
    """task: 'binary' or 'multiclass'. Saves and returns the metadata."""
    label = ds.label_column(df)
    if not label:
        raise ValueError("Training needs a label column (for example 'Label').")
    features = ds.feature_columns(df, use_port)
    if not features:
        raise ValueError("No numeric feature columns were found.")

    data = df[features + [label]].replace([np.inf, -np.inf], np.nan)
    data = data[data[label].notna()]
    before = len(data)
    data = data.drop_duplicates()  # before splitting, so test rows are never seen in training
    duplicates = before - len(data)

    y = (ds.traffic_class(data[label]) if task == "binary" else data[label].astype(str))
    if len(data) > max_rows:
        picked, _ = train_test_split(data.index, train_size=max_rows, random_state=42,
                                     stratify=y if y.value_counts().min() >= 2 else None)
        data, y = data.loc[picked], y.loc[picked]

    counts = y.value_counts()
    rare = counts[counts < 5].index.tolist()
    data, y = data[~y.isin(rare)], y[~y.isin(rare)]
    classes = sorted(y.unique().tolist())
    if len(classes) < 2:
        raise ValueError("Training needs at least two classes with 5 or more records each.")
    if not ds.is_benign(pd.Series(classes)).any():
        raise ValueError("The data has no benign/normal records.")
    if len(data) < 50:
        raise ValueError("At least 50 usable records are needed for training.")

    x_train, x_test, y_train, y_test = train_test_split(
        data[features], y, test_size=0.2, random_state=42, stratify=y)

    pipelines, results = {}, {}
    for number, name in enumerate(MODEL_NAMES):
        if progress:
            progress(number / len(MODEL_NAMES), f"Training {name}...")
        pipeline = _build(name).fit(x_train, y_train)
        results[name] = _evaluate(y_test.to_numpy(), pipeline.predict(x_test), classes,
                                  task == "binary")
        pipelines[name] = pipeline

    meta = {
        "task": task, "features": features, "classes": classes, "results": results,
        "best_model": max(results, key=lambda n: results[n]["f1"]),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_rows": len(x_train), "test_rows": len(x_test),
        "duplicates_removed": duplicates, "skipped_classes": rare,
        "sklearn_version": sklearn.__version__,
    }
    path = model_path(task)
    path.parent.mkdir(exist_ok=True)
    joblib.dump({"pipelines": pipelines, "meta": meta}, path, compress=3)
    if progress:
        progress(1.0, "Done")
    return meta
