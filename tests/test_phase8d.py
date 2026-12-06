"""Tests for Phase 8d: actuals matching, hand-worked metrics, rejection of pre-prediction actuals, and flags."""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.actuals import (
    compute_flags_and_alerts,
    compute_group_metrics,
    match_predictions_to_actuals,
    upload_actuals_and_evaluate,
)
from src.predict import predict
from src.storage import create_workspace, load_evaluation_results
from src.utils import load_config


def test_matching_and_hand_worked_metrics():
    log_df = pd.DataFrame(
        [
            # Earlier run for p1 h=1 (should be superseded by log_id=2)
            {
                "log_id": 1,
                "product_id": "p1",
                "prediction_week": "2024-01-01",
                "horizon": 1,
                "target_week": "2024-01-08",
                "final_forecast": 99.0,
                "model_used": "xgb",
            },
            # Latest run for p1 h=1: pred=12, actual=10 -> err=+2, abs=2
            {
                "log_id": 2,
                "product_id": "p1",
                "prediction_week": "2024-01-01",
                "horizon": 1,
                "target_week": "2024-01-08",
                "final_forecast": 12.0,
                "model_used": "xgb",
            },
            # p1 h=2: pred=8, actual=10 -> err=-2, abs=2
            {
                "log_id": 3,
                "product_id": "p1",
                "prediction_week": "2024-01-01",
                "horizon": 2,
                "target_week": "2024-01-15",
                "final_forecast": 8.0,
                "model_used": "xgb",
            },
            # Unmatched future row
            {
                "log_id": 4,
                "product_id": "p2",
                "prediction_week": "2024-01-01",
                "horizon": 1,
                "target_week": "2024-01-22",
                "final_forecast": 5.0,
                "model_used": "xgb",
            },
        ]
    )
    actuals_df = pd.DataFrame(
        [
            {"product_id": "p1", "week": "2023-12-25", "units_sold": 5.0},  # before prediction -> ignored
            {"product_id": "p1", "week": "2024-01-08", "units_sold": 10.0},
            {"product_id": "p1", "week": "2024-01-15", "units_sold": 10.0},
        ]
    )

    matched, cov = match_predictions_to_actuals(log_df, actuals_df)
    assert len(matched) == 2
    assert cov["total_log_rows"] == 3  # 3 unique (product, target_week, horizon)
    assert abs(cov["coverage"] - (2.0 / 3.0)) < 1e-6
    assert cov["unmatched_products"] == ["p2"]

    m = compute_group_metrics(matched)
    # sum(abs_err) = 4, sum(actual) = 20 -> WAPE = 0.20, Accuracy = 0.80, MAE = 2.0, RMSE = 2.0, Bias = 0.0
    assert abs(m["wape"] - 0.20) < 1e-6
    assert abs(m["accuracy"] - 0.80) < 1e-6
    assert abs(m["mae"] - 2.0) < 1e-6
    assert abs(m["rmse"] - 2.0) < 1e-6
    assert abs(m["bias"] - 0.0) < 1e-6
    # Both actuals >= 5, |2|/10 = 0.20 <= 0.20 -> hit_rate = 1.0
    assert abs(m["hit_rate"] - 1.0) < 1e-6


def test_flags_and_upload_actuals_e2e(tmp_path):
    cfg = load_config()
    cfg["retailer"]["workspaces_dir"] = str(tmp_path / "workspaces")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    create_workspace("Actuals Shop", retailer_id="act_shop", config_path=cfg_path)
    hist = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=32, freq="W-MON"),
            "product_id": ["SKU_1"] * 32,
            "units_sold": [2] * 32,
            "price": [30.0] * 32,
        }
    )
    predict(hist, mode="general", retailer_id="act_shop", config_path=cfg_path)

    # Upload 4 actual weeks following last complete week (2024-07-29 -> 2024-08-05..2024-08-26 + Sunday 2024-09-01)
    act_dates = pd.date_range("2024-08-05", periods=5, freq="W-MON")
    act_df = pd.DataFrame(
        {
            "date": act_dates,
            "product_id": ["SKU_1"] * 5,
            "units_sold": [10, 10, 10, 10, 10],  # big under-forecast -> poor product & persistent bias
        }
    )
    res = upload_actuals_and_evaluate("act_shop", act_df, config_path=cfg_path)
    assert not res["errors"]
    assert res["coverage"]["matched_rows"] == 4
    assert not res["flags"]["weak_products"].empty
    assert res["flags"]["weak_products"].iloc[0]["poor_product_flag"]
    assert res["flags"]["weak_products"].iloc[0]["persistent_bias_flag"] == "Under-forecast"

    eval_db = load_evaluation_results("act_shop", config_path=cfg_path)
    assert not eval_db.empty
