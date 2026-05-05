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
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_runs (
                id              TEXT PRIMARY KEY,
                run_dir         TEXT NOT NULL,
                agg_store_path  TEXT NOT NULL,
                created_at      TEXT NOT NULL DEFAULT (datetime('now'))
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


def load_latest_train_agg_store() -> dict | None:
    """Return the agg_store from the most recently saved train dataset."""
    with get_conn() as conn:
        row = conn.execute(
            """SELECT agg_store_data FROM datasets
               WHERE data_type = 'train'
               ORDER BY rowid DESC LIMIT 1""",
        ).fetchone()
    if row is None or row[0] is None:
        return None
    return pickle.loads(row[0])


# ── model_runs ─────────────────────────────────────────────────────────────────


def save_model_run(run_id: str, run_dir: str, agg_store_path: str) -> None:
    """Record the file paths of a completed training run."""
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO model_runs (id, run_dir, agg_store_path)
               VALUES (?, ?, ?)""",
            (run_id, run_dir, agg_store_path),
        )


def load_latest_model_run() -> dict | None:
    """Return the run_dir and agg_store_path of the most recently saved run."""
    with get_conn() as conn:
        row = conn.execute(
            """SELECT id, run_dir, agg_store_path FROM model_runs
               ORDER BY created_at DESC LIMIT 1"""
        ).fetchone()
    if row is None:
        return None
    return {"run_id": row[0], "run_dir": row[1], "agg_store_path": row[2]}
