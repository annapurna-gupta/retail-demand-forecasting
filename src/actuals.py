"""Phase 8d: Actuals upload, prediction-log matching, metrics, segment analysis, and flags."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

from src.data_prep import flag_spikes_past_only, to_weekly
from src.modes.general import RISK_CLASSES
from src.storage import (
    load_actuals,
    load_prediction_log,
    load_weekly_sales,
    save_actuals,
    save_evaluation_results,
    save_weekly_sales,
)
from src.utils import load_config
from src.validate import validate_and_clean


def compute_group_metrics(df: pd.DataFrame, pred_col: str = "final_forecast") -> dict[str, Any]:
    """Compute group-sum WAPE, Accuracy, MAE, RMSE, Bias, Hit rate (>=5 units), and Naive skill."""
    if df.empty:
        return {
            "n_rows": 0,
            "matched_weeks": 0,
            "wape": 0.0,
            "accuracy": 0.0,
            "mae": 0.0,
            "rmse": 0.0,
            "bias": 0.0,
            "hit_rate": None,
            "skill_vs_naive": None,
        }

    y = df["actual_units"].to_numpy(dtype=float)
    yhat = df[pred_col].to_numpy(dtype=float)
    err = yhat - y
    abs_err = np.abs(err)
    sum_y = float(np.sum(y))

    wape = float(np.sum(abs_err) / sum_y) if sum_y > 0 else 0.0
    accuracy = float(max(0.0, 1.0 - wape))
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.sum(err) / sum_y) if sum_y > 0 else 0.0

    ge5 = y >= 5.0
    if np.any(ge5):
        hit_rate = float(np.mean((abs_err[ge5] / y[ge5]) <= 0.20))
    else:
        hit_rate = None

    skill_vs_naive = None
    if "naive_forecast" in df.columns and df["naive_forecast"].notna().all():
        naive_err = np.abs(df["naive_forecast"].to_numpy(dtype=float) - y)
        naive_wape = float(np.sum(naive_err) / sum_y) if sum_y > 0 else 0.0
        skill_vs_naive = float(naive_wape - wape)  # positive means model beats naive

    return {
        "n_rows": int(len(df)),
        "matched_weeks": int(df["target_week"].nunique()),
        "wape": wape,
        "accuracy": accuracy,
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "hit_rate": hit_rate,
        "skill_vs_naive": skill_vs_naive,
    }


def match_predictions_to_actuals(
    log_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    weekly_sales: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Match logged predictions to completed actual weeks (latest run per product-target-horizon)."""
    if log_df.empty or actuals_df.empty:
        return pd.DataFrame(), {
            "total_log_rows": len(log_df),
            "matched_rows": 0,
            "coverage": 0.0,
            "unmatched_products": sorted(log_df["product_id"].unique().tolist()) if not log_df.empty else [],
        }

    log = log_df.copy()
    log["prediction_week_dt"] = pd.to_datetime(log["prediction_week"])
    log["target_week_dt"] = pd.to_datetime(log["target_week"])

    # Keep latest run per (product_id, target_week, horizon)
    log = (
        log.sort_values("log_id")
        .groupby(["product_id", "target_week", "horizon"], as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    act = actuals_df.copy()
    act["week_dt"] = pd.to_datetime(act["week"])
    act = act.rename(columns={"units_sold": "actual_units"})

    merged = log.merge(
        act[["product_id", "week_dt", "actual_units"]],
        left_on=["product_id", "target_week_dt"],
        right_on=["product_id", "week_dt"],
        how="inner",
    )
    # Reject any match where target_week is not strictly after prediction_week
    merged = merged[merged["target_week_dt"] > merged["prediction_week_dt"]].copy()

    # Attach naive forecast (sales_t at prediction_week) & metadata if weekly_sales provided
    if weekly_sales is not None and not weekly_sales.empty:
        ws = weekly_sales.copy()
        ws["week_dt"] = pd.to_datetime(ws["week"])
        naive_ref = ws[["product_id", "week_dt", "units_sold"]].rename(
            columns={"week_dt": "prediction_week_dt", "units_sold": "naive_forecast"}
        )
        merged = merged.merge(naive_ref, on=["product_id", "prediction_week_dt"], how="left")

        target_meta_cols = [c for c in ("product_id", "week_dt", "is_spike", "product_category_name") if c in ws.columns]
        target_meta = ws[target_meta_cols].rename(columns={"week_dt": "target_week_dt"})
        merged = merged.merge(target_meta, on=["product_id", "target_week_dt"], how="left")
    else:
        merged["naive_forecast"] = np.nan

    matched_pids = set(merged["product_id"].unique())
    all_log_pids = set(log["product_id"].unique())
    coverage = float(len(merged) / len(log)) if len(log) > 0 else 0.0

    cov_report = {
        "total_log_rows": int(len(log)),
        "matched_rows": int(len(merged)),
        "coverage": coverage,
        "unmatched_products": sorted(all_log_pids - matched_pids),
    }
    return merged.reset_index(drop=True), cov_report


def compute_segment_breakdowns(
    matched_df: pd.DataFrame,
    weekly_sales: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Calculate metrics across horizons, products, categories, volume, pattern, age, season, spikes, model."""
    if matched_df.empty:
        return pd.DataFrame()

    df = matched_df.copy()
    df["abs_err"] = np.abs(df["final_forecast"] - df["actual_units"])
    total_abs_err = float(df["abs_err"].sum()) or 1.0

    # Enrich with product-level stats if weekly_sales available
    if weekly_sales is not None and not weekly_sales.empty:
        ws = weekly_sales.copy()
        p_stats = (
            ws.groupby("product_id", as_index=False)
            .agg(
                mean_units=("units_sold", "mean"),
                zero_share=("units_sold", lambda s: float((s == 0).mean())),
                n_weeks=("week", "nunique"),
            )
        )
        df = df.merge(p_stats, on="product_id", how="left")
        if df["mean_units"].nunique() >= 3:
            df["volume_band"] = pd.qcut(
                df["mean_units"].rank(method="first"),
                q=3,
                labels=["Low", "Medium", "High"],
            ).astype(str)
        else:
            df["volume_band"] = "All"
        df["demand_pattern"] = np.where(df["zero_share"] > 0.50, "Intermittent (>50% zeros)", "Regular")
        df["product_age"] = np.where(df["n_weeks"] < 26, "Under 26w", "Established (>=26w)")
    else:
        df["volume_band"] = "Unknown"
        df["demand_pattern"] = "Unknown"
        df["product_age"] = "Unknown"

    df["season"] = df["target_week_dt"].dt.to_period("Q").astype(str)
    df["spike_flag"] = np.where(df.get("is_spike", 0) == 1, "Spike week", "Normal week")
    df["category_seg"] = df.get("product_category_name", pd.Series("unknown", index=df.index)).fillna("unknown")

    rows: list[dict[str, Any]] = []

    def _add_segment(seg_type: str, group_col: str, top_k: int | None = None) -> None:
        parts = []
        for val, grp in df.groupby(group_col):
            m = compute_group_metrics(grp)
            m["segment_type"] = seg_type
            m["segment_value"] = str(val)
            m["horizon"] = int(val) if seg_type == "horizon" else 0
            m["error_share"] = float(grp["abs_err"].sum() / total_abs_err)
            parts.append(m)
        parts.sort(key=lambda r: r["error_share"], reverse=True)
        if top_k is not None:
            parts = parts[:top_k]
        rows.extend(parts)

    _add_segment("horizon", "horizon")
    _add_segment("product_worst10", "product_id", top_k=10)
    _add_segment("category", "category_seg")
    _add_segment("volume_band", "volume_band")
    _add_segment("demand_pattern", "demand_pattern")
    _add_segment("product_age", "product_age")
    _add_segment("season", "season")
    _add_segment("spike_weeks", "spike_flag")
    _add_segment("model_used", "model_used")

    return pd.DataFrame(rows)


def compute_flags_and_alerts(
    matched_df: pd.DataFrame,
    cov_report: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate poor product, persistent bias, outlier error, drift alert, and low coverage flags."""
    flags_cfg = config.get("retailer", {}).get("flags", {})
    poor_wape = float(flags_cfg.get("poor_product_wape", 0.40))
    pers_bias = float(flags_cfg.get("persistent_bias", 0.25))
    outlier_mult = float(flags_cfg.get("outlier_error_mult", 3.0))
    drift_ratio = float(flags_cfg.get("drift_alert_ratio", 1.5))
    low_cov = float(flags_cfg.get("low_coverage", 0.70))

    alerts: list[str] = []
    if cov_report["coverage"] < low_cov:
        alerts.append(
            f"Low coverage: {cov_report['coverage']:.1%} of log rows matched (< {low_cov:.0%}); metrics may not be representative."
        )

    if matched_df.empty:
        return {"alerts": alerts, "weak_products": pd.DataFrame(), "outliers": pd.DataFrame(), "drift_detected": False}

    df = matched_df.sort_values("target_week_dt").copy()
    df["abs_err"] = np.abs(df["final_forecast"] - df["actual_units"])

    # Drift alert: WAPE of last 4 matched weeks > 1.5x WAPE of 8 weeks before
    unique_weeks = np.sort(df["target_week_dt"].unique())
    drift_detected = False
    if len(unique_weeks) >= 6:
        last4 = set(unique_weeks[-4:])
        prev8 = set(unique_weeks[max(0, len(unique_weeks) - 12) : len(unique_weeks) - 4])
        if prev8:
            wape_last4 = compute_group_metrics(df[df["target_week_dt"].isin(last4)])["wape"]
            wape_prev8 = compute_group_metrics(df[df["target_week_dt"].isin(prev8)])["wape"]
            if wape_prev8 > 0 and wape_last4 > drift_ratio * wape_prev8:
                drift_detected = True
                alerts.append(
                    f"Drift alert: last 4 weeks WAPE ({wape_last4:.1%}) > {drift_ratio:.1f}x prior 8 weeks ({wape_prev8:.1%})."
                )

    weak_rows = []
    outlier_rows = []
    for pid, grp in df.groupby("product_id"):
        recent8 = grp.tail(8)
        m = compute_group_metrics(recent8)
        is_poor = m["wape"] > poor_wape
        is_biased = abs(m["bias"]) > pers_bias
        if is_poor or is_biased:
            bias_lbl = "Over-forecast" if m["bias"] > pers_bias else "Under-forecast" if m["bias"] < -pers_bias else ""
            weak_rows.append(
                {
                    "product_id": pid,
                    "matched_rows": len(recent8),
                    "wape": m["wape"],
                    "bias": m["bias"],
                    "poor_product_flag": is_poor,
                    "persistent_bias_flag": bias_lbl,
                }
            )

        typical_err = float(grp["abs_err"].median())
        if typical_err > 0:
            bad = grp[grp["abs_err"] > outlier_mult * typical_err]
            for _, br in bad.iterrows():
                outlier_rows.append(
                    {
                        "product_id": pid,
                        "target_week": br["target_week"],
                        "horizon": int(br["horizon"]),
                        "predicted": float(br["final_forecast"]),
                        "actual": float(br["actual_units"]),
                        "abs_error": float(br["abs_err"]),
                        "typical_abs_error": typical_err,
                    }
                )

    return {
        "alerts": alerts,
        "weak_products": pd.DataFrame(weak_rows),
        "outliers": pd.DataFrame(outlier_rows),
        "drift_detected": drift_detected,
    }


def evaluate_real_risk_outcomes(
    log_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    weekly_sales: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Check predicted risk labels against actual 8-week outcomes where stock snapshot was logged."""
    if log_df.empty or actuals_df.empty or weekly_sales.empty:
        return pd.DataFrame()

    with_stock = log_df[
        log_df["stock_snapshot_units"].notna()
        & log_df["risk_label"].isin(RISK_CLASSES)
        & (log_df["horizon"] == 1)
    ].copy()
    if with_stock.empty:
        return pd.DataFrame()

    act = actuals_df.copy()
    act["week_dt"] = pd.to_datetime(act["week"])
    act_map = act.set_index(["product_id", "week_dt"])["units_sold"].to_dict()

    ws = weekly_sales.sort_values(["product_id", "week"]).copy()
    ws["week_dt"] = pd.to_datetime(ws["week"])
    ws["roll_sum_4w"] = ws.groupby("product_id")["units_sold"].rolling(4, min_periods=1).sum().reset_index(level=0, drop=True)
    ws["peak_4w"] = ws.groupby("product_id")["roll_sum_4w"].cummax()
    peak_map = ws.set_index(["product_id", "week_dt"])["peak_4w"].to_dict()

    rules = config["general"]["label_rules"]
    lead_t = int(rules["understock_lead_time_weeks"])
    over_m = float(rules["overstock_multiplier"])
    obs_cfg = rules["obsolescence"]
    peak_ratio = float(obs_cfg["peak_ratio"])
    min_peak = float(obs_cfg["min_peak_units_4w"])

    eval_rows = []
    for _, r in with_stock.iterrows():
        pid = r["product_id"]
        pred_w = pd.Timestamp(r["prediction_week"])
        future_vals = [act_map.get((pid, pred_w + pd.Timedelta(weeks=k))) for k in range(1, 9)]
        if any(v is None for v in future_vals):
            continue
        stock = float(r["stock_snapshot_units"])
        peak = float(peak_map.get((pid, pred_w), 0.0))
        lead_s = sum(future_vals[:lead_t])
        w1_s = sum(future_vals[:4])
        w2_s = sum(future_vals[4:8])

        if stock > 0 and peak >= min_peak and w1_s < peak_ratio * peak and w2_s < peak_ratio * peak:
            actual_risk = "Obsolescence Risk"
        elif stock < lead_s:
            actual_risk = "Understock Risk"
        elif stock > over_m * w1_s or (w1_s == 0 and stock > 0):
            actual_risk = "Overstock Risk"
        else:
            actual_risk = "Healthy"

        eval_rows.append(
            {
                "product_id": pid,
                "prediction_week": r["prediction_week"],
                "predicted_risk": r["risk_label"],
                "actual_risk": actual_risk,
                "correct": int(r["risk_label"] == actual_risk),
            }
        )
    return pd.DataFrame(eval_rows)


def upload_actuals_and_evaluate(
    retailer_id: str,
    actuals_sales_df: pd.DataFrame,
    config_path: str | Path | None = None,
    dayfirst: bool = False,
) -> dict[str, Any]:
    """Validate actuals upload, merge into history, match to prediction_log, and store metrics."""
    config = load_config(config_path)
    val = validate_and_clean(sales_df=actuals_sales_df, dayfirst=dayfirst, negative_policy="drop")
    if val["errors"]:
        return {"errors": val["errors"], "warnings": val["warnings"]}

    weekly_act = to_weekly(
        val["sales"], group_col="product_id", date_col="date", units_col="units_sold", price_col="price"
    )
    q_list = val["quality_report"].to_dict("records") if not val["quality_report"].empty else []
    save_weekly_sales(retailer_id, weekly_act, quality_summary=q_list, config_path=config_path)
    save_actuals(retailer_id, weekly_act, config_path=config_path)

    full_ws = load_weekly_sales(retailer_id, config_path=config_path)
    full_ws["week"] = pd.to_datetime(full_ws["week"])
    full_ws["is_spike"] = flag_spikes_past_only(full_ws, group_col="product_id")
    full_act = load_actuals(retailer_id, config_path=config_path)
    log_df = load_prediction_log(retailer_id, config_path=config_path)

    matched, cov_report = match_predictions_to_actuals(log_df, full_act, weekly_sales=full_ws)
    segments = compute_segment_breakdowns(matched, weekly_sales=full_ws)
    flags = compute_flags_and_alerts(matched, cov_report, config)
    risk_check = evaluate_real_risk_outcomes(log_df, full_act, full_ws, config)

    # Persist overall + horizon evaluation results
    if not matched.empty:
        cycle_id = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        eval_rows = []
        overall = compute_group_metrics(matched)
        eval_rows.append(
            {
                "retailer_id": retailer_id,
                "evaluated_at": now,
                "cycle_id": cycle_id,
                "segment_type": "overall",
                "segment_value": "all",
                "horizon": 0,
                **overall,
            }
        )
        for h, grp in matched.groupby("horizon"):
            hm = compute_group_metrics(grp)
            eval_rows.append(
                {
                    "retailer_id": retailer_id,
                    "evaluated_at": now,
                    "cycle_id": cycle_id,
                    "segment_type": "horizon",
                    "segment_value": str(int(h)),
                    "horizon": int(h),
                    **hm,
                }
            )
        save_evaluation_results(retailer_id, eval_rows, config_path=config_path)

    return {
        "errors": [],
        "warnings": val["warnings"] + flags["alerts"],
        "matched": matched,
        "coverage": cov_report,
        "overall_metrics": compute_group_metrics(matched),
        "segments": segments,
        "flags": flags,
        "risk_check": risk_check,
    }
