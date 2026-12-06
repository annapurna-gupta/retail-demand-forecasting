"""Tests for Phase 8c (retailer workspaces, isolation, append-only log, merge, backup) and Phase 8b revised."""

import io
import sqlite3
import zipfile
from pathlib import Path
import yaml
import pandas as pd
import pytest

from src.predict import predict
from src.storage import (
    create_workspace,
    delete_workspace,
    export_workspace_zip,
    list_workspaces,
    load_audit_trail,
    load_prediction_log,
    load_weekly_sales,
)
from src.utils import load_config


def _make_temp_config(tmp_path: Path) -> Path:
    cfg = load_config()
    cfg["retailer"]["workspaces_dir"] = str(tmp_path / "workspaces")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def _sample_sales(pid: str, n_weeks: int = 32, units: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON"),
            "product_id": [pid] * n_weeks,
            "units_sold": [units] * n_weeks,
            "price": [40.0] * n_weeks,
        }
    )


def test_workspace_isolation_and_deletion(tmp_path):
    cfg_path = _make_temp_config(tmp_path)
    ws_a = create_workspace("Alpha Store", retailer_id="alpha_01", config_path=cfg_path)
    ws_b = create_workspace("Beta Store", retailer_id="beta_02", config_path=cfg_path)

    assert len(list_workspaces(cfg_path)) == 2
    with pytest.raises(ValueError):
        create_workspace("Bad", retailer_id="../escape", config_path=cfg_path)

    predict(_sample_sales("SKU_A"), mode="general", retailer_id=ws_a["retailer_id"], config_path=cfg_path)
    predict(_sample_sales("SKU_B"), mode="general", retailer_id=ws_b["retailer_id"], config_path=cfg_path)

    assert set(load_weekly_sales("alpha_01", cfg_path)["product_id"]) == {"SKU_A"}
    assert set(load_weekly_sales("beta_02", cfg_path)["product_id"]) == {"SKU_B"}

    delete_workspace("alpha_01", cfg_path)
    assert len(list_workspaces(cfg_path)) == 1
    assert set(load_weekly_sales("beta_02", cfg_path)["product_id"]) == {"SKU_B"}


def test_prediction_log_is_append_only_and_immutable(tmp_path):
    cfg_path = _make_temp_config(tmp_path)
    ws = create_workspace("Log Shop", retailer_id="log_shop", config_path=cfg_path)

    predict(_sample_sales("SKU_1", units=2), mode="general", retailer_id="log_shop", config_path=cfg_path)
    log1 = load_prediction_log("log_shop", cfg_path)
    assert len(log1) == 4  # horizons 1..4
    assert list(log1["horizon"]) == [1, 2, 3, 4]

    # Re-upload overlapping + new sales -> earlier log rows remain unchanged, 4 new rows appended
    predict(_sample_sales("SKU_1", n_weeks=34, units=5), mode="general", retailer_id="log_shop", config_path=cfg_path)
    log2 = load_prediction_log("log_shop", cfg_path)
    assert len(log2) == 8
    pd.testing.assert_frame_equal(log1, log2.iloc[:4].reset_index(drop=True))

    # Direct SQL UPDATE/DELETE must be blocked by triggers
    db_file = tmp_path / "workspaces" / "log_shop" / "retailer.db"
    conn = sqlite3.connect(db_file)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE prediction_log SET final_forecast = 999 WHERE log_id = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM prediction_log WHERE log_id = 1")
    finally:
        conn.close()


def test_history_merge_audit_and_zip_backup(tmp_path):
    cfg_path = _make_temp_config(tmp_path)
    create_workspace("Merge Shop", retailer_id="merge_shop", config_path=cfg_path)

    predict(_sample_sales("SKU_M", n_weeks=32, units=2), mode="general", retailer_id="merge_shop", config_path=cfg_path)
    predict(_sample_sales("SKU_M", n_weeks=33, units=4), mode="general", retailer_id="merge_shop", config_path=cfg_path)

    ws_sales = load_weekly_sales("merge_shop", cfg_path)
    assert len(ws_sales) == 32  # 33rd Monday is trimmed as an incomplete week
    assert (ws_sales["units_sold"] == 4).all()  # newer upload replaced overlapping weeks

    audit = load_audit_trail("merge_shop", cfg_path)
    assert len(audit) == 2
    assert audit.iloc[0]["rows_replaced"] == 31
    assert audit.iloc[0]["rows_added"] == 1

    zbytes = export_workspace_zip("merge_shop", cfg_path)
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = set(zf.namelist())
        assert "retailer.db" in names
        assert "weekly_sales.parquet" in names
