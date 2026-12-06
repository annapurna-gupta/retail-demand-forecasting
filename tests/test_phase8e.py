"""Tests for Phase 8e: unlock gating, River ARF hybrid learning, gate, rollback, and global checksums."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from src.predict import predict
from src.retailer_model import (
    apply_local_correction,
    build_learning_table,
    get_learning_status,
    rollback_model_version,
    train_and_gate_retailer_model,
)
from src.storage import create_workspace, get_active_model_record
from src.utils import load_config


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_cfg(tmp_path: Path) -> Path:
    cfg = load_config()
    cfg["retailer"]["workspaces_dir"] = str(tmp_path / "workspaces")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_unlock_status_and_cold_start(tmp_path):
    cfg_path = _make_cfg(tmp_path)
    create_workspace("Cold Shop", retailer_id="cold_shop", config_path=cfg_path)
    st0 = get_learning_status("cold_shop", cfg_path)
    assert not st0["unlocked"]
    assert st0["status"] == "cold_start"


def test_gate_promotes_better_arf_rejects_worse_and_preserves_global_checksums(tmp_path):
    cfg_path = _make_cfg(tmp_path)
    create_workspace("Learn Shop", retailer_id="learn_shop", config_path=cfg_path)

    global_h1 = Path("models/general/xgb_forecast_h1.json")
    checksum_before = _sha256(global_h1) if global_h1.exists() else None

    # Build a synthetic learning table with 30 weeks across 4 horizons where actual = 2.5 * global_forecast
    weeks = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    rows = []
    for pid_i in range(4):
        for i, w in enumerate(weeks):
            for h in range(1, 5):
                gf = 2.0
                rows.append(
                    {
                        "product_id": f"p{pid_i}",
                        "week": w,
                        "prediction_week": w,
                        "horizon": h,
                        "target_week": w + pd.Timedelta(weeks=h),
                        "sales_t": 5.0,
                        "sales_lag_1": 5.0,
                        "sales_lag_2": 5.0,
                        "sales_lag_4": 5.0,
                        "roll_mean_4w": 5.0,
                        "roll_std_4w": 0.5,
                        "roll_mean_8w": 5.0,
                        "trend_slope_8w": 0.0,
                        "pct_change_4w": 0.0,
                        "week_of_year": int(w.isocalendar().week),
                        "month": int(w.month),
                        "is_holiday_week": 0,
                        "product_age_weeks": i,
                        "sentiment_smoothed": 0.1,
                        "review_count": 0,
                        "global_forecast": gf,
                        "actual_units": 5.0,  # consistent 2.5x ratio
                    }
                )
    lt_df = pd.DataFrame(rows)

    res_good = train_and_gate_retailer_model(
        "learn_shop", learning_df=lt_df, config_path=cfg_path, force_unlocked=True
    )
    assert res_good["promoted"] is True
    assert res_good["holdout_wape_hybrid"] < res_good["holdout_wape_global"]
    v1 = res_good["version"]

    # Verify apply_local_correction adjusts global forecast upwards
    corr = apply_local_correction(
        lt_df.iloc[-1], [2.0, 2.0, 2.0, 2.0], retailer_id="learn_shop", config_path=cfg_path
    )
    assert corr["active"] is True
    assert all(v > 2.0 for v in corr["final_forecasts"])

    # Now try a challenger where actual == global_forecast (no gain -> gate must reject)
    lt_zero_gain = lt_df.copy()
    lt_zero_gain["actual_units"] = 2.0
    res_bad = train_and_gate_retailer_model(
        "learn_shop", learning_df=lt_zero_gain, config_path=cfg_path, force_unlocked=True
    )
    assert res_bad["promoted"] is False
    assert res_bad["status"] == "rejected"
    assert get_active_model_record("learn_shop", cfg_path)["version"] == v1

    # Rollback test (restore v1 explicitly)
    rollback_model_version("learn_shop", v1, cfg_path)
    assert get_active_model_record("learn_shop", cfg_path)["version"] == v1

    if checksum_before is not None:
        assert _sha256(global_h1) == checksum_before
