"""Persistent detection history in SQLite."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "history.db"


def _connect():
    DB_PATH.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS detections (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " timestamp TEXT, classification TEXT, category TEXT, model TEXT,"
        " confidence REAL, source TEXT)")
    return connection


def save(results, source):
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    rows = [(now, r["Classification"], r["Attack Category"], r["Model"],
             float(r["Confidence"]), source) for r in results.to_dict("records")]
    with closing(_connect()) as connection, connection:
        connection.executemany(
            "INSERT INTO detections (timestamp, classification, category, model, confidence,"
            " source) VALUES (?, ?, ?, ?, ?, ?)", rows)


def load():
    with closing(_connect()) as connection:
        frame = pd.read_sql_query("SELECT * FROM detections ORDER BY id DESC", connection)
    frame.columns = ["Detection ID", "Timestamp", "Classification", "Attack Category",
                     "Model", "Confidence", "Source"]
    return frame


def clear():
    with closing(_connect()) as connection, connection:
        connection.execute("DELETE FROM detections")
