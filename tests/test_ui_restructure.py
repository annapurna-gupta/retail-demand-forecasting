"""UI tests for restructured Streamlit app: status precedence, Model Performance A/B/C, 8-page loads, isolation, checksums."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from app.app import RISK_COLORS, risk_badge_html
from app.retailer_ui import (
    RETAILER_PAGES,
    _latest_logged_forecasts,
    _load_retailer_snapshot,
    compute_performance_tables,
    render_retailer_page,
    resolve_model_status_label,
)
from src.actuals import upload_actuals_and_evaluate
from src.predict import predict
from src.retailer_model import build_learning_table, train_and_gate_retailer_model
from src.storage import create_workspace
from src.utils import load_config


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_model_status_precedence():
    # 1. Active River version wins even if a newer update was rejected
    reg_both = pd.DataFrame(
        [
            {"version": "arf_v1", "status": "active", "gate_reason": "ok"},
            {"version": "arf_v2", "status": "rejected", "gate_reason": "too small"},
        ]
    )
    lbl, rej = resolve_model_status_label({"unlocked": True, "active_model": {"version": "arf_v1"}}, reg_both)
    assert lbl == "River approved (version arf_v1)"
    assert rej is not None and rej["version"] == "arf_v2"

    # 2. No active model + latest rejected -> River: rejected by gate
    reg_rej = pd.DataFrame([{"version": "arf_v1", "status": "rejected", "gate_reason": "no gain"}])
    lbl2, _ = resolve_model_status_label({"unlocked": True, "active_model": None}, reg_rej)
    assert lbl2 == "River: rejected by gate"

    # 3. Not unlocked -> River: not enough data yet
    lbl3, _ = resolve_model_status_label({"unlocked": False, "active_model": None}, pd.DataFrame())
    assert lbl3 == "River: not enough data yet"

    # 4. Unlocked, no active/rejected -> XGBoost only
    lbl4, _ = resolve_model_status_label({"unlocked": True, "active_model": None}, pd.DataFrame())
    assert lbl4 == "XGBoost only"


def test_model_performance_sections_a_b_c():
    # Without River corrections -> Section C has_contribution=False
    matched_no_river = pd.DataFrame(
        [
            {
                "product_id": "p1",
                "prediction_week": "2024-01-01",
                "horizon": 1,
                "target_week": "2024-01-08",
                "global_forecast": 2.0,
                "local_correction": np.nan,
                "local_weight": 0.0,
                "final_forecast": 2.0,
                "actual_units": 4.0,
                "local_model_version": None,
            }
        ]
    )
    perf0 = compute_performance_tables(matched_no_river)
    assert perf0["overall_global"]["wape"] == 0.5
    assert perf0["overall_hybrid"]["wape"] == 0.5
    assert perf0["river"]["has_contribution"] is False

    # With River corrections -> Section C evaluates corrected rows & labels local_model_version
    matched_with_river = pd.DataFrame(
        [
            {
                "product_id": "p1",
                "prediction_week": "2024-01-01",
                "horizon": 1,
                "target_week": "2024-01-08",
                "global_forecast": 2.0,
                "local_correction": 0.5,
                "local_weight": 1.0,
                "final_forecast": 3.95,
                "actual_units": 4.0,
                "local_model_version": "arf_v1",
            },
            {
                "product_id": "p1",
                "prediction_week": "2024-01-01",
                "horizon": 2,
                "target_week": "2024-01-15",
                "global_forecast": 2.0,
                "local_correction": np.nan,
                "local_weight": 0.0,
                "final_forecast": 2.0,
                "actual_units": 4.0,
                "local_model_version": None,
            },
        ]
    )
    perf1 = compute_performance_tables(matched_with_river)
    assert perf1["river"]["has_contribution"] is True
    assert perf1["river"]["n_corrected_rows"] == 1
    assert perf1["river"]["pp_reduction"] > 0
    assert perf1["river"]["per_row"]["local_model_version"].iloc[0] == "arf_v1"


def test_apptest_pages_empty_xgb_river_isolation_and_checksums(tmp_path, monkeypatch):
    """AppTest page-load checks for empty, XGBoost-only, and River-approved workspaces + isolation."""
    global_h1 = Path("models/general/xgb_forecast_h1.json")
    checksum_before = _sha256(global_h1) if global_h1.exists() else None

    # Point workspaces_dir to tmp_path while keeping real models/ and data/processed/
    cfg = load_config()
    cfg["retailer"]["workspaces_dir"] = str((tmp_path / "workspaces").resolve())
    cfg["retailer"]["learning"]["unlock_products"] = 2
    cfg["retailer"]["learning"]["unlock_rows_per_horizon"] = 20
    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    import src.storage as storage_mod
    import src.retailer_model as rm_mod
    ws_root = tmp_path / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage_mod, "_workspaces_root", lambda config_path=None: ws_root)
    monkeypatch.setattr(rm_mod, "load_config", lambda config_path=None: load_config(tmp_cfg))

    # 1. Empty workspace
    create_workspace("Empty Store", retailer_id="ws_empty", config_path=tmp_cfg)

    # 2. XGBoost-only workspace (unlocked, no River model trained yet)
    create_workspace("XGB Store", retailer_id="ws_xgb", config_path=tmp_cfg)
    dates = pd.date_range("2024-01-01", periods=32, freq="W-MON")
    xgb_sales = pd.DataFrame(
        [{"date": d, "product_id": pid, "units_sold": 4, "price": 40.0} for pid in ("X1", "X2") for d in dates]
    )
    predict(xgb_sales, mode="general", retailer_id="ws_xgb", config_path=tmp_cfg)
    build_learning_table("ws_xgb", mode="general", config_path=tmp_cfg)

    # 3. River-approved workspace
    create_workspace("River Store", retailer_id="ws_river", config_path=tmp_cfg)
    riv_sales = pd.DataFrame(
        [{"date": d, "product_id": pid, "units_sold": 5, "price": 40.0} for pid in ("R1", "R2") for d in dates]
    )
    out_r = predict(riv_sales, mode="general", retailer_id="ws_river", config_path=tmp_cfg)
    last_w = pd.Timestamp(out_r["results"]["last_sales_week"].iloc[0])
    act_dates = [last_w + pd.Timedelta(weeks=k) for k in range(1, 5)] + [last_w + pd.Timedelta(weeks=4, days=6)]
    act_df = pd.DataFrame([{"date": d, "product_id": pid, "units_sold": 6} for pid in ("R1", "R2") for d in act_dates])
    upload_actuals_and_evaluate("ws_river", act_df, config_path=tmp_cfg)
    build_learning_table("ws_river", mode="general", config_path=tmp_cfg)
    gate = train_and_gate_retailer_model("ws_river", config_path=tmp_cfg)
    assert gate["promoted"] is True

    app_cfg = load_config()
    _load_retailer_snapshot.clear()

    # Verify all 8 pages render cleanly for Empty, XGBoost-only, and River-approved workspaces
    for rid, expected_prefix in [
        ("ws_empty", "River: not enough data yet"),
        ("ws_xgb", "XGBoost only"),
        ("ws_river", "River approved"),
    ]:
        snap = _load_retailer_snapshot(rid, 0)
        lbl, _ = resolve_model_status_label(snap["l_status"], snap["registry"])
        assert lbl.startswith(expected_prefix)
        for page in RETAILER_PAGES:
            render_retailer_page(
                page_name=page,
                retailer_id=rid,
                status_label=lbl,
                snap=snap,
                config=app_cfg,
                risk_colors=RISK_COLORS,
                risk_badge_fn=risk_badge_html,
            )

    # Verify workspace-switch isolation (River Store products never appear in XGB Store)
    snap_river = _load_retailer_snapshot("ws_river", 0)
    snap_xgb = _load_retailer_snapshot("ws_xgb", 0)
    river_pids = set(_latest_logged_forecasts(snap_river["pred_log"])["product_id"].tolist())
    xgb_pids = set(_latest_logged_forecasts(snap_xgb["pred_log"])["product_id"].tolist())
    assert river_pids == {"R1", "R2"}
    assert xgb_pids == {"X1", "X2"}
    assert river_pids.isdisjoint(xgb_pids)

    if checksum_before is not None:
        assert _sha256(global_h1) == checksum_before
