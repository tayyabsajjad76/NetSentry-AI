"""CSV loading, cleaning and column detection (shared by training and prediction)."""
import io
import re

import numpy as np
import pandas as pd

CHUNK = 100_000
LABEL_NAMES = ("label", "attack", "attack_type", "class")
BENIGN_NAMES = {"BENIGN", "NORMAL", "0"}
# Columns that identify a host or moment. A model must not learn from these.
IDENTIFIERS = {"flowid", "sourceip", "srcip", "destinationip", "dstip", "timestamp", "unnamed0"}


def key(name):
    """'Destination Port' and ' destination_port ' both become 'destinationport'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, *aliases):
    lookup = {key(c): c for c in df.columns}
    for alias in aliases:
        if key(alias) in lookup:
            return lookup[key(alias)]
    return None


def label_column(df):
    return find_column(df, *LABEL_NAMES)


def _clean(chunk):
    chunk.columns = [str(c).strip() for c in chunk.columns]
    label = label_column(chunk)
    if label:
        # CIC-IDS2017 web attack labels contain a broken dash character.
        chunk[label] = (chunk[label].astype("string").str.strip()
                        .str.replace(r"[^\x20-\x7E]+", "-", regex=True))
    return chunk


def _read(raw, max_rows, encoding):
    """Read in chunks and keep a uniform random sample of at most max_rows."""
    rng = np.random.default_rng(42)
    kept, total = None, 0
    for chunk in pd.read_csv(io.BytesIO(raw), chunksize=CHUNK, low_memory=False,
                             encoding=encoding, skipinitialspace=True):
        chunk = _clean(chunk)
        chunk.index = range(total, total + len(chunk))
        total += len(chunk)
        chunk["__order"] = rng.random(len(chunk))
        kept = chunk if kept is None else pd.concat([kept, chunk])
        if len(kept) > max_rows:
            kept = kept.nsmallest(max_rows, "__order")
    if kept is None or total == 0:
        raise ValueError("The file has no data rows.")
    return kept.sort_index().drop(columns="__order"), total


def load_csv(raw, max_rows=200_000):
    """Return (dataframe, total_rows_in_file). Raises ValueError with a readable message."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return _read(raw, max_rows, encoding)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise ValueError("The file is empty.")
        except pd.errors.ParserError as error:
            raise ValueError(f"This is not a valid CSV file: {error}")
    raise ValueError("Could not read the file's text encoding.")


def is_benign(labels):
    return labels.astype(str).str.strip().str.upper().isin(BENIGN_NAMES)


def traffic_class(labels):
    return pd.Series(np.where(is_benign(labels), "Benign", "Malicious"), index=labels.index)


def feature_columns(df, use_port=False):
    """Numeric columns usable as model inputs."""
    skip = set(IDENTIFIERS) | {key(label_column(df) or "")}
    if not use_port:
        skip |= {"destinationport", "sourceport", "dstport", "srcport"}
    return [c for c in df.columns
            if key(c) not in skip and pd.api.types.is_numeric_dtype(df[c])
            and df[c].notna().any()]
