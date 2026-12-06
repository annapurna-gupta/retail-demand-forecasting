"""Phase 8c: Isolated per-retailer workspace storage (Parquet + SQLite)."""

from datetime import datetime, timezone
import io
import json
import re
import shutil
import sqlite3
import uuid
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import load_config, resolve_path

SCHEMA_VERSION = "2.0"
VALID_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _workspaces_root(config_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    rel = cfg.get("retailer", {}).get("workspaces_dir", "data/workspaces")
    root = resolve_path(rel)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _validate_retailer_id(retailer_id: str) -> str:
    if not isinstance(retailer_id, str) or not VALID_ID_RE.match(retailer_id):
        raise ValueError(
            f"Invalid retailer_id '{retailer_id}'. Must be 3-64 chars of [a-zA-Z0-9_-]."
        )
    return retailer_id


def _workspace_dir(retailer_id: str, config_path: str | Path | None = None) -> Path:
    rid = _validate_retailer_id(retailer_id)
    return _workspaces_root(config_path) / rid


def _db_path(retailer_id: str, config_path: str | Path | None = None) -> Path:
    return _workspace_dir(retailer_id, config_path) / "retailer.db"


def _connect(retailer_id: str, config_path: str | Path | None = None) -> sqlite3.Connection:
    dbp = _db_path(retailer_id, config_path)
    if not dbp.exists():
        raise FileNotFoundError(f"Workspace '{retailer_id}' does not exist.")
    conn = sqlite3.connect(dbp)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db(conn: sqlite3.Connection, retailer_id: str, retailer_name: str) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS workspace_meta (
            retailer_id TEXT PRIMARY KEY,
            retailer_name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            auto_update INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS stock_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            retailer_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            stock_date TEXT NOT NULL,
            stock_units REAL NOT NULL,
            days_to_expiry REAL,
            recorded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS prediction_log (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            retailer_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            run_time TEXT NOT NULL,
            product_id TEXT NOT NULL,
            prediction_week TEXT NOT NULL,
            horizon INTEGER NOT NULL,
            target_week TEXT NOT NULL,
            global_forecast REAL NOT NULL,
            local_correction REAL,
            local_weight REAL NOT NULL DEFAULT 0.0,
            final_forecast REAL NOT NULL,
            global_model_version TEXT NOT NULL,
            local_model_version TEXT,
            confidence TEXT NOT NULL,
            model_used TEXT NOT NULL,
            stock_snapshot_units REAL,
            risk_label TEXT
        );

        CREATE TRIGGER IF NOT EXISTS trg_prediction_log_no_update
        BEFORE UPDATE ON prediction_log
        BEGIN
            SELECT RAISE(ABORT, 'prediction_log is append-only and cannot be updated');
        END;

        CREATE TRIGGER IF NOT EXISTS trg_prediction_log_no_delete
        BEFORE DELETE ON prediction_log
        BEGIN
            SELECT RAISE(ABORT, 'prediction_log is append-only and cannot be deleted');
        END;

        CREATE TABLE IF NOT EXISTS actuals (
            retailer_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            week TEXT NOT NULL,
            units_sold REAL NOT NULL,
            uploaded_at TEXT NOT NULL,
            PRIMARY KEY (retailer_id, product_id, week)
        );

        CREATE TABLE IF NOT EXISTS evaluation_results (
            eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
            retailer_id TEXT NOT NULL,
            evaluated_at TEXT NOT NULL,
            cycle_id TEXT NOT NULL,
            segment_type TEXT NOT NULL,
            segment_value TEXT NOT NULL,
            horizon INTEGER NOT NULL,
            n_rows INTEGER NOT NULL,
            matched_weeks INTEGER NOT NULL,
            wape REAL NOT NULL,
            accuracy REAL NOT NULL,
            mae REAL NOT NULL,
            rmse REAL NOT NULL,
            bias REAL NOT NULL,
            hit_rate REAL,
            skill_vs_naive REAL
        );

        CREATE TABLE IF NOT EXISTS model_registry (
            version TEXT PRIMARY KEY,
            retailer_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            train_rows INTEGER NOT NULL,
            holdout_wape_global REAL NOT NULL,
            holdout_wape_hybrid REAL NOT NULL,
            weights_json TEXT NOT NULL,
            gate_passed INTEGER NOT NULL,
            gate_reason TEXT NOT NULL,
            model_path TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS upload_audit_trail (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            retailer_id TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            upload_type TEXT NOT NULL,
            rows_added INTEGER NOT NULL,
            rows_replaced INTEGER NOT NULL,
            quality_summary_json TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO workspace_meta (retailer_id, retailer_name, created_at, schema_version, auto_update)
        VALUES (?, ?, ?, ?, 0)
        """,
        (retailer_id, retailer_name, _utc_now(), SCHEMA_VERSION),
    )
    conn.commit()


def create_workspace(
    retailer_name: str,
    retailer_id: str | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create an isolated workspace folder and SQLite database for a retailer."""
    clean_name = str(retailer_name).strip()
    if not clean_name:
        raise ValueError("Retailer name cannot be empty.")

    if retailer_id is None:
        slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:24] or "retailer"
        rid = f"{slug}_{uuid.uuid4().hex[:6]}"
    else:
        rid = _validate_retailer_id(retailer_id)

    wdir = _workspace_dir(rid, config_path)
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "models").mkdir(exist_ok=True)

    conn = sqlite3.connect(wdir / "retailer.db")
    try:
        _init_db(conn, rid, clean_name)
    finally:
        conn.close()

    return get_workspace_meta(rid, config_path)


def list_workspaces(config_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return metadata for all existing retailer workspaces."""
    root = _workspaces_root(config_path)
    items: list[dict[str, Any]] = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and (sub / "retailer.db").exists():
            try:
                items.append(get_workspace_meta(sub.name, config_path))
            except Exception:
                continue
    return items


def get_workspace_meta(
    retailer_id: str, config_path: str | Path | None = None
) -> dict[str, Any]:
    """Return workspace metadata dict for retailer_id."""
    conn = _connect(retailer_id, config_path)
    try:
        row = conn.execute(
            "SELECT * FROM workspace_meta WHERE retailer_id = ?", (retailer_id,)
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Metadata missing for workspace '{retailer_id}'.")
        return dict(row)
    finally:
        conn.close()


def set_auto_update(
    retailer_id: str, enabled: bool, config_path: str | Path | None = None
) -> None:
    """Toggle the automatic-update setting for a retailer workspace."""
    conn = _connect(retailer_id, config_path)
    try:
        conn.execute(
            "UPDATE workspace_meta SET auto_update = ? WHERE retailer_id = ?",
            (1 if enabled else 0, retailer_id),
        )
        conn.commit()
    finally:
        conn.close()


def delete_workspace(retailer_id: str, config_path: str | Path | None = None) -> None:
    """Permanently delete a retailer's workspace folder and database."""
    wdir = _workspace_dir(retailer_id, config_path)
    if wdir.exists():
        shutil.rmtree(wdir)


def export_workspace_zip(retailer_id: str, config_path: str | Path | None = None) -> bytes:
    """Export all files in a retailer's workspace as an in-memory ZIP archive."""
    wdir = _workspace_dir(retailer_id, config_path)
    if not wdir.exists():
        raise FileNotFoundError(f"Workspace '{retailer_id}' does not exist.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(wdir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(wdir).as_posix())
    return buf.getvalue()


def _merge_weekly_parquet(
    retailer_id: str,
    filename: str,
    new_df: pd.DataFrame,
    key_cols: list[str],
    config_path: str | Path | None = None,
) -> tuple[int, int]:
    """Merge new weekly rows into a workspace Parquet file (newer upload replaces matching keys)."""
    wdir = _workspace_dir(retailer_id, config_path)
    path = wdir / filename
    incoming = new_df.copy()
    incoming["schema_version"] = SCHEMA_VERSION

    if not path.exists():
        incoming.to_parquet(path, index=False)
        return len(incoming), 0

    existing = pd.read_parquet(path)
    if existing.empty:
        incoming.to_parquet(path, index=False)
        return len(incoming), 0

    for col in key_cols:
        if col == "week":
            existing[col] = pd.to_datetime(existing[col])
            incoming[col] = pd.to_datetime(incoming[col])

    incoming_keys = incoming[key_cols].drop_duplicates()
    merged_check = existing.merge(incoming_keys, on=key_cols, how="left", indicator=True)
    replaced = int((merged_check["_merge"] == "both").sum())
    kept_existing = existing.loc[merged_check["_merge"] == "left_only"].copy()

    combined = pd.concat([kept_existing, incoming], ignore_index=True)
    combined = combined.sort_values(key_cols).reset_index(drop=True)
    combined.to_parquet(path, index=False)
    added = len(incoming) - replaced
    return added, replaced


def save_weekly_sales(
    retailer_id: str,
    weekly_sales: pd.DataFrame,
    quality_summary: list[dict[str, Any]] | None = None,
    config_path: str | Path | None = None,
) -> tuple[int, int]:
    """Merge cleaned weekly sales into the workspace and record an audit trail entry."""
    added, replaced = _merge_weekly_parquet(
        retailer_id, "weekly_sales.parquet", weekly_sales, ["product_id", "week"], config_path
    )
    record_audit(
        retailer_id,
        upload_type="weekly_sales",
        rows_added=added,
        rows_replaced=replaced,
        quality_summary=quality_summary or [],
        config_path=config_path,
    )
    return added, replaced


def load_weekly_sales(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    path = _workspace_dir(retailer_id, config_path) / "weekly_sales.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def save_weekly_sentiment(
    retailer_id: str,
    weekly_sentiment: pd.DataFrame,
    config_path: str | Path | None = None,
) -> tuple[int, int]:
    return _merge_weekly_parquet(
        retailer_id,
        "weekly_sentiment.parquet",
        weekly_sentiment,
        ["product_id", "week"],
        config_path,
    )


def load_weekly_sentiment(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    path = _workspace_dir(retailer_id, config_path) / "weekly_sentiment.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def save_learning_table(
    retailer_id: str, learning_df: pd.DataFrame, config_path: str | Path | None = None
) -> None:
    path = _workspace_dir(retailer_id, config_path) / "learning_table.parquet"
    df = learning_df.copy()
    df["schema_version"] = SCHEMA_VERSION
    df.to_parquet(path, index=False)


def load_learning_table(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    path = _workspace_dir(retailer_id, config_path) / "learning_table.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def record_audit(
    retailer_id: str,
    upload_type: str,
    rows_added: int,
    rows_replaced: int,
    quality_summary: list[dict[str, Any]] | None = None,
    config_path: str | Path | None = None,
) -> None:
    conn = _connect(retailer_id, config_path)
    try:
        conn.execute(
            """
            INSERT INTO upload_audit_trail
            (retailer_id, uploaded_at, upload_type, rows_added, rows_replaced, quality_summary_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                retailer_id,
                _utc_now(),
                upload_type,
                int(rows_added),
                int(rows_replaced),
                json.dumps(quality_summary or []),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_audit_trail(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    conn = _connect(retailer_id, config_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM upload_audit_trail ORDER BY audit_id DESC", conn
        )
    finally:
        conn.close()


def save_stock_snapshots(
    retailer_id: str, stock_df: pd.DataFrame, config_path: str | Path | None = None
) -> int:
    if stock_df is None or stock_df.empty:
        return 0
    conn = _connect(retailer_id, config_path)
    now = _utc_now()
    rows = []
    for _, r in stock_df.iterrows():
        rows.append(
            (
                retailer_id,
                str(r["product_id"]),
                pd.Timestamp(r["date"]).date().isoformat(),
                float(r["stock_units"]),
                float(r["days_to_expiry"]) if "days_to_expiry" in r and pd.notna(r["days_to_expiry"]) else None,
                now,
            )
        )
    try:
        conn.executemany(
            """
            INSERT INTO stock_snapshots
            (retailer_id, product_id, stock_date, stock_units, days_to_expiry, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return len(rows)
    finally:
        conn.close()


def append_prediction_log(
    retailer_id: str, log_rows: list[dict[str, Any]], config_path: str | Path | None = None
) -> int:
    """Append immutable prediction rows (one per product x horizon) to prediction_log."""
    if not log_rows:
        return 0
    conn = _connect(retailer_id, config_path)
    cols = [
        "retailer_id",
        "run_id",
        "run_time",
        "product_id",
        "prediction_week",
        "horizon",
        "target_week",
        "global_forecast",
        "local_correction",
        "local_weight",
        "final_forecast",
        "global_model_version",
        "local_model_version",
        "confidence",
        "model_used",
        "stock_snapshot_units",
        "risk_label",
    ]
    tuples = [tuple(r.get(c) for c in cols) for r in log_rows]
    placeholders = ", ".join(["?"] * len(cols))
    try:
        conn.executemany(
            f"INSERT INTO prediction_log ({', '.join(cols)}) VALUES ({placeholders})",
            tuples,
        )
        conn.commit()
        return len(tuples)
    finally:
        conn.close()


def load_prediction_log(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    conn = _connect(retailer_id, config_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM prediction_log ORDER BY log_id ASC", conn
        )
    finally:
        conn.close()


def save_actuals(
    retailer_id: str, actuals_weekly: pd.DataFrame, config_path: str | Path | None = None
) -> int:
    if actuals_weekly.empty:
        return 0
    conn = _connect(retailer_id, config_path)
    now = _utc_now()
    tuples = [
        (
            retailer_id,
            str(r["product_id"]),
            pd.Timestamp(r["week"]).date().isoformat(),
            float(r["units_sold"]),
            now,
        )
        for _, r in actuals_weekly.iterrows()
    ]
    try:
        conn.executemany(
            """
            INSERT INTO actuals (retailer_id, product_id, week, units_sold, uploaded_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(retailer_id, product_id, week) DO UPDATE SET
                units_sold = excluded.units_sold,
                uploaded_at = excluded.uploaded_at
            """,
            tuples,
        )
        conn.commit()
        return len(tuples)
    finally:
        conn.close()


def load_actuals(retailer_id: str, config_path: str | Path | None = None) -> pd.DataFrame:
    conn = _connect(retailer_id, config_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM actuals ORDER BY week ASC, product_id ASC", conn
        )
    finally:
        conn.close()


def save_evaluation_results(
    retailer_id: str, eval_rows: list[dict[str, Any]], config_path: str | Path | None = None
) -> int:
    if not eval_rows:
        return 0
    conn = _connect(retailer_id, config_path)
    cols = [
        "retailer_id",
        "evaluated_at",
        "cycle_id",
        "segment_type",
        "segment_value",
        "horizon",
        "n_rows",
        "matched_weeks",
        "wape",
        "accuracy",
        "mae",
        "rmse",
        "bias",
        "hit_rate",
        "skill_vs_naive",
    ]
    tuples = [tuple(r.get(c) for c in cols) for r in eval_rows]
    placeholders = ", ".join(["?"] * len(cols))
    try:
        conn.executemany(
            f"INSERT INTO evaluation_results ({', '.join(cols)}) VALUES ({placeholders})",
            tuples,
        )
        conn.commit()
        return len(tuples)
    finally:
        conn.close()


def load_evaluation_results(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    conn = _connect(retailer_id, config_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM evaluation_results ORDER BY eval_id ASC", conn
        )
    finally:
        conn.close()


def register_model_version(
    retailer_id: str,
    version: str,
    status: str,
    train_rows: int,
    holdout_wape_global: float,
    holdout_wape_hybrid: float,
    weights: dict[str, float],
    gate_passed: bool,
    gate_reason: str,
    model_path: str,
    config_path: str | Path | None = None,
) -> None:
    conn = _connect(retailer_id, config_path)
    try:
        if status == "active":
            conn.execute(
                "UPDATE model_registry SET status = 'inactive' WHERE retailer_id = ? AND status = 'active'",
                (retailer_id,),
            )
        conn.execute(
            """
            INSERT INTO model_registry
            (version, retailer_id, created_at, status, train_rows, holdout_wape_global,
             holdout_wape_hybrid, weights_json, gate_passed, gate_reason, model_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version,
                retailer_id,
                _utc_now(),
                status,
                int(train_rows),
                float(holdout_wape_global),
                float(holdout_wape_hybrid),
                json.dumps(weights),
                1 if gate_passed else 0,
                gate_reason,
                model_path,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_model_registry(
    retailer_id: str, config_path: str | Path | None = None
) -> pd.DataFrame:
    conn = _connect(retailer_id, config_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM model_registry ORDER BY created_at ASC", conn
        )
    finally:
        conn.close()


def get_active_model_record(
    retailer_id: str, config_path: str | Path | None = None
) -> dict[str, Any] | None:
    conn = _connect(retailer_id, config_path)
    try:
        row = conn.execute(
            "SELECT * FROM model_registry WHERE retailer_id = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
            (retailer_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def set_model_status(
    retailer_id: str,
    version: str,
    status: str,
    config_path: str | Path | None = None,
) -> None:
    conn = _connect(retailer_id, config_path)
    try:
        if status == "active":
            conn.execute(
                "UPDATE model_registry SET status = 'inactive' WHERE retailer_id = ? AND status = 'active'",
                (retailer_id,),
            )
        conn.execute(
            "UPDATE model_registry SET status = ? WHERE retailer_id = ? AND version = ?",
            (status, retailer_id, version),
        )
        conn.commit()
    finally:
        conn.close()


def retailer_models_dir(
    retailer_id: str, config_path: str | Path | None = None
) -> Path:
    mdir = _workspace_dir(retailer_id, config_path) / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    return mdir
