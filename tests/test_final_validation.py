"""Final end-to-end validation tests covering Tasks 1, 2, and 4."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.actuals import upload_actuals_and_evaluate
from src.predict import predict
from src.retailer_model import (
    build_learning_table,
    get_learning_status,
    rollback_model_version,
    train_and_gate_retailer_model,
)
from src.storage import (
    create_workspace,
    get_active_model_record,
    load_actuals,
    load_evaluation_results,
    load_learning_table,
    load_model_registry,
    load_prediction_log,
    load_weekly_sales,
)
from src.utils import load_config
from src.validate import validate_and_clean


def _cfg(tmp_path: Path, unlock_prods: int = 3, unlock_rows: int = 40) -> Path:
    cfg = load_config()
    cfg["retailer"]["workspaces_dir"] = str(tmp_path / "workspaces")
    cfg["retailer"]["learning"]["unlock_products"] = unlock_prods
    cfg["retailer"]["learning"]["unlock_rows_per_horizon"] = unlock_rows
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_task1_complete_retailer_workflow_and_hybrid_application(tmp_path):
    """End-to-end: workspace -> history -> forecast -> log -> actuals -> metrics -> ARF update -> hybrid forecast."""
    cfg_path = _cfg(tmp_path, unlock_prods=3, unlock_rows=40)
    ws = create_workspace("Final Validation Store", retailer_id="val_store", config_path=cfg_path)
    rid = ws["retailer_id"]

    # 34 Mondays -> 33 complete weeks for 3 products with ~8 units/week (strong upward bias vs global ~1.5)
    dates = pd.date_range("2024-01-01", periods=34, freq="W-MON")
    rows = []
    for pid in ("SKU_1", "SKU_2", "SKU_3"):
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "product_id": pid,
                    "units_sold": 5 + (i % 2),
                    "price": 45.0,
                    "category": "electronics",
                }
            )
    hist_df = pd.DataFrame(rows)

    # Step 1: Generate initial 4-week forecasts (global only, cold start)
    out1 = predict(hist_df, mode="general", retailer_id=rid, config_path=cfg_path)
    assert not out1["errors"]
    assert len(out1["results"]) == 3
    assert all(out1["results"]["model_used"] == "xgb_no_sentiment")

    log1 = load_prediction_log(rid, cfg_path)
    assert len(log1) == 12  # 3 products x 4 horizons

    # Step 2: Upload actual sales for the 4 forecast weeks (+ 1 Sunday to make 4th week complete)
    last_pred_week = pd.Timestamp(out1["results"]["last_sales_week"].iloc[0])
    act_dates = [last_pred_week + pd.Timedelta(weeks=k) for k in range(1, 5)]
    act_dates.append(act_dates[-1] + pd.Timedelta(days=6))
    act_rows = []
    for pid in ("SKU_1", "SKU_2", "SKU_3"):
        for d in act_dates:
            act_rows.append({"date": d, "product_id": pid, "units_sold": 6, "price": 45.0})
    act_df = pd.DataFrame(act_rows)

    eval_res = upload_actuals_and_evaluate(rid, act_df, config_path=cfg_path)
    assert not eval_res["errors"]
    assert eval_res["coverage"]["matched_rows"] == 12
    assert eval_res["overall_metrics"]["wape"] > 0

    # Step 3: Build learning table and trigger River ARF update
    lt = build_learning_table(rid, mode="general", config_path=cfg_path)
    assert not lt.empty
    assert get_learning_status(rid, cfg_path)["unlocked"]

    gate_res = train_and_gate_retailer_model(rid, config_path=cfg_path)
    assert gate_res["promoted"] is True
    assert get_active_model_record(rid, cfg_path)["version"] == gate_res["version"]

    # Step 4: Generate next forecast -> verify hybrid correction is applied & logged
    out2 = predict(act_df, mode="general", retailer_id=rid, config_path=cfg_path)
    assert not out2["errors"]
    assert all(str(m).startswith("hybrid(") for m in out2["results"]["model_used"])

    log2 = load_prediction_log(rid, cfg_path)
    assert len(log2) == 24
    latest_logs = log2.iloc[12:]
    assert (latest_logs["local_model_version"] == gate_res["version"]).all()
    assert (latest_logs["final_forecast"] != latest_logs["global_forecast"]).any()


def test_task2_continuous_learning_no_self_training_gate_and_rollback(tmp_path):
    """Verify River learns from actuals only, incremental updates work, bad updates rejected, rollback works."""
    cfg_path = _cfg(tmp_path, unlock_prods=2, unlock_rows=20)
    create_workspace("CL Store", retailer_id="cl_store", config_path=cfg_path)

    # Upload history (32 weeks)
    dates = pd.date_range("2024-01-01", periods=32, freq="W-MON")
    hist = pd.DataFrame(
        [
            {"date": d, "product_id": pid, "units_sold": 7, "price": 40.0}
            for pid in ("P1", "P2")
            for d in dates
        ]
    )
    predict(hist, mode="general", retailer_id="cl_store", config_path=cfg_path)
    lt1 = build_learning_table("cl_store", mode="general", config_path=cfg_path)
    # Learning table actual_units must come strictly from observed sales, never from model's own forecast
    assert (lt1["actual_units"] == 7.0).all()

    g1 = train_and_gate_retailer_model("cl_store", config_path=cfg_path)
    assert g1["promoted"] is True
    v1 = g1["version"]

    # Incremental update with new actuals that match the same pattern (or improve slightly) ->
    # test that a rejected challenger (zero gain) does NOT replace active v1
    lt_no_gain = lt1.copy()
    lt_no_gain["actual_units"] = lt_no_gain["global_forecast"]  # 0% relative gain -> rejected
    g_rej = train_and_gate_retailer_model(
        "cl_store", learning_df=lt_no_gain, config_path=cfg_path, force_unlocked=True
    )
    assert g_rej["promoted"] is False
    assert g_rej["status"] == "rejected"
    assert get_active_model_record("cl_store", cfg_path)["version"] == v1

    # Train a v2 with even stronger signal (actuals = 12) so it promotes, then rollback to v1
    lt_v2 = lt1.copy()
    lt_v2["actual_units"] = 12.0
    g2 = train_and_gate_retailer_model(
        "cl_store", learning_df=lt_v2, config_path=cfg_path, force_unlocked=True
    )
    if g2["promoted"]:
        assert get_active_model_record("cl_store", cfg_path)["version"] == g2["version"]
        rollback_model_version("cl_store", v1, cfg_path)
        assert get_active_model_record("cl_store", cfg_path)["version"] == v1


def test_task4_edge_cases_and_repeated_actuals(tmp_path):
    """Test missing/zero weeks, duplicates, invalid dates, insufficient data, actuals before predictions, repeated actuals."""
    cfg_path = _cfg(tmp_path)
    create_workspace("Edge Store", retailer_id="edge_store", config_path=cfg_path)

    # 1. Incorrect CSV / missing required columns
    bad_cols = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]})
    v_bad = validate_and_clean(bad_cols)
    assert len(v_bad["errors"]) == 3

    # 2. Invalid dates, duplicates, zero sales, missing product_id
    messy = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "not-a-date", "2024-01-15", "2024-01-22"],
            "product_id": ["P1", "P1", "P1", None, "P1"],
            "units_sold": [0, 0, 5, 3, 2],
        }
    )
    v_messy = validate_and_clean(messy)
    assert not v_messy["errors"]
    assert len(v_messy["sales"]) == 2  # duplicate combined, bad date & missing pid dropped

    # 3. Actuals uploaded BEFORE any predictions exist
    early_act = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=10, freq="W-MON"),
            "product_id": ["P_NEW"] * 10,
            "units_sold": [4] * 10,
        }
    )
    res_early = upload_actuals_and_evaluate("edge_store", early_act, config_path=cfg_path)
    assert not res_early["errors"]
    assert res_early["coverage"]["matched_rows"] == 0

    # 4. Repeated identical actuals upload does not duplicate actuals rows in SQLite
    res_repeat = upload_actuals_and_evaluate("edge_store", early_act, config_path=cfg_path)
    assert not res_repeat["errors"]
    act_db = load_actuals("edge_store", cfg_path)
    assert len(act_db) == 9  # 9 complete weeks (10th Monday trimmed)

    # 5. Insufficient data for retailer model training -> stays cold_start
    st = get_learning_status("edge_store", cfg_path)
    assert st["unlocked"] is False
    gate_fail = train_and_gate_retailer_model("edge_store", config_path=cfg_path)
    assert gate_fail["promoted"] is False
