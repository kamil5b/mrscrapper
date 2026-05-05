import io
import pickle
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

DB_PATH = Path("/app/data/price_anomaly.db")


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def get_conn():
    conn = _conn()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS csv_files (
                id      TEXT PRIMARY KEY,
                data    BLOB NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS datasets (
                id              TEXT PRIMARY KEY,
                data_type       TEXT NOT NULL,
                df_data         BLOB NOT NULL,
                agg_store_data  BLOB,
                val_id          TEXT,
                source_csv_id   TEXT
            )
        """)


# ── csv_files ──────────────────────────────────────────────────────────────────


def save_csv(file_id: str, df: pd.DataFrame) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO csv_files (id, data) VALUES (?, ?)",
            (file_id, buf.getvalue()),
        )


def load_csv(file_id: str) -> pd.DataFrame | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT data FROM csv_files WHERE id = ?", (file_id,)
        ).fetchone()
    if row is None:
        return None
    return pd.read_parquet(io.BytesIO(row[0]))


# ── datasets ───────────────────────────────────────────────────────────────────


def save_dataset(
    dataset_id: str,
    data_type: str,
    df: pd.DataFrame,
    agg_store: dict | None = None,
    val_id: str | None = None,
    source_csv_id: str | None = None,
) -> None:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    agg_blob = pickle.dumps(agg_store) if agg_store is not None else None
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO datasets
               (id, data_type, df_data, agg_store_data, val_id, source_csv_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (dataset_id, data_type, buf.getvalue(), agg_blob, val_id, source_csv_id),
        )


def load_dataset(dataset_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute(
            """SELECT data_type, df_data, agg_store_data, val_id, source_csv_id
               FROM datasets WHERE id = ?""",
            (dataset_id,),
        ).fetchone()
    if row is None:
        return None
    data_type, df_blob, agg_blob, val_id, source_csv_id = row
    return {
        "data_type": data_type,
        "df": pd.read_parquet(io.BytesIO(df_blob)),
        "agg_store": pickle.loads(agg_blob) if agg_blob else None,
        "val_id": val_id,
        "source_csv_id": source_csv_id,
    }
