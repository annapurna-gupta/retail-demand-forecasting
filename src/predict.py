"""Phase 8b: Unified scoring pipeline for uploaded CSVs (score, do not retrain)."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable
import uuid

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.data_prep import flag_spikes_past_only, to_weekly
from src.evaluate import format_risk_reason
from src.features import build_features
from src.forecast import _prepare_X
from src.risk_model import add_inventory_features
from src.sentiment import aggregate_weekly_sentiment, clean_review_text, score_reviews_bert
from src.storage import (
    append_prediction_log,
    load_weekly_sales,
    load_weekly_sentiment,
    save_stock_snapshots,
    save_weekly_sales,
    save_weekly_sentiment,
)
from src.utils import load_config, resolve_path
from src.validate import validate_and_clean


def _align_columns(df: pd.DataFrame, feature_cols: list[str], category_levels: list[str]) -> pd.DataFrame:
    """Reorder columns to match saved model feature_names, filling missing with NaN."""
    work = df.copy()
    for col in feature_cols:
        if col not in work.columns:
            work[col] = np.nan
    X, _ = _prepare_X(work, feature_cols, category_levels)
    return X


def predict(
    sales_df: pd.DataFrame,
    reviews_df: pd.DataFrame | None = None,
    stock_df: pd.DataFrame | None = None,
    mode: str = "general",
    retailer_id: str | None = None,
    config_path: str | Path | None = None,
    dayfirst: bool = False,
    negative_policy: str = "drop",
    score_reviews_fn: Callable[..., pd.DataFrame] | None = None,
    apply_local_correction_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate, preprocess, route, and score uploaded retail CSVs using saved models."""
    config = load_config(config_path)
    if mode not in ("general", "fmcg"):
        raise ValueError(f"Unsupported mode: {mode}")
    mode_cfg = config[mode]
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    lead_time = int(mode_cfg["lead_time_weeks"])
    models_dir = resolve_path(f"models/{mode}")

    val = validate_and_clean(
        sales_df=sales_df,
        reviews_df=reviews_df,
        stock_df=stock_df,
        dayfirst=dayfirst,
        negative_policy=negative_policy,
    )
    if val["errors"]:
        return {
            "results": pd.DataFrame(),
            "not_forecastable": pd.DataFrame(),
            "weekly_history": pd.DataFrame(),
            "quality_report": val["quality_report"],
            "warnings": val["warnings"],
            "errors": val["errors"],
        }

    clean_sales = val["sales"]
    clean_reviews = val["reviews"]
    clean_stock = val["stock"]
    warnings = list(val["warnings"])
    quality_report = val["quality_report"]

    # 1. Canonical weekly aggregation (reusing Phase 2 to_weekly + flag_spikes_past_only)
    weekly_sales = to_weekly(
        clean_sales, group_col="product_id", date_col="date", units_col="units_sold", price_col="price"
    )
    if negative_policy == "net":
        weekly_sales["units_sold"] = weekly_sales["units_sold"].clip(lower=0)

    cat_map = clean_sales.groupby("product_id")["category"].first().to_dict()
    weekly_sales["product_category_name"] = weekly_sales["product_id"].map(cat_map).fillna("unknown")
    weekly_sales["product_category_name_english"] = weekly_sales["product_category_name"]
    weekly_sales["is_spike"] = flag_spikes_past_only(weekly_sales, group_col="product_id")

    # Flag very large spikes in quality report (> 10x 95th percentile)
    p95_per_prod = weekly_sales.groupby("product_id")["units_sold"].transform(lambda s: np.percentile(s, 95))
    extreme_spikes = int(((weekly_sales["units_sold"] > 10 * p95_per_prod) & (weekly_sales["units_sold"] > 0)).sum())
    if extreme_spikes > 0:
        warnings.append(f"{extreme_spikes} extreme demand spike week(s) kept and flagged with is_spike.")

    # 2. Sentiment preprocessing (reusing Phase 3 functions if reviews supplied)
    if clean_reviews is not None and not clean_reviews.empty:
        scorer = score_reviews_fn or score_reviews_bert
        rev_work = clean_reviews.copy()
        rev_work["clean_text"] = rev_work["review_text"].map(clean_review_text)
        rev_work = rev_work[rev_work["clean_text"] != ""].reset_index(drop=True)
        rev_work["review_id"] = [f"up_{i}" for i in range(len(rev_work))]
        rev_work["order_id"] = rev_work["review_id"]
        rev_work["review_creation_date"] = rev_work["date"]

        preds_sent = scorer(
            rev_work["clean_text"].tolist(),
            model_name=mode_cfg["sentiment_model"],
        )
        scored_rev = pd.concat(
            [rev_work[["review_id", "order_id", "review_creation_date"]], preds_sent],
            axis=1,
        )
        order_links = rev_work[["order_id", "product_id"]].drop_duplicates()
        weekly_sentiment = aggregate_weekly_sentiment(
            reviews_scored=scored_rev,
            order_items=order_links,
            weekly_sales=weekly_sales,
            group_col="product_id",
        )
    else:
        weekly_sentiment = weekly_sales[["product_id", "week"]].copy()
        weekly_sentiment["sentiment_smoothed"] = 0.0
        weekly_sentiment["neg_share_smoothed"] = 0.0
        weekly_sentiment["review_count"] = 0

    # Persist & merge into retailer workspace when retailer_id is provided (Phase 8b Revised / 8c)
    if retailer_id is not None:
        q_list = quality_report.to_dict("records") if not quality_report.empty else []
        save_weekly_sales(retailer_id, weekly_sales, quality_summary=q_list, config_path=config_path)
        weekly_sales = load_weekly_sales(retailer_id, config_path=config_path)
        weekly_sales["week"] = pd.to_datetime(weekly_sales["week"])
        weekly_sales["is_spike"] = flag_spikes_past_only(weekly_sales, group_col="product_id")

        if clean_reviews is not None and not clean_reviews.empty:
            save_weekly_sentiment(retailer_id, weekly_sentiment, config_path=config_path)
        merged_sent = load_weekly_sentiment(retailer_id, config_path=config_path)
        if not merged_sent.empty:
            merged_sent["week"] = pd.to_datetime(merged_sent["week"])
            weekly_sentiment = weekly_sales[["product_id", "week"]].merge(
                merged_sent[["product_id", "week", "sentiment_smoothed", "neg_share_smoothed", "review_count"]],
                on=["product_id", "week"],
                how="left",
            )
            weekly_sentiment["sentiment_smoothed"] = weekly_sentiment["sentiment_smoothed"].fillna(0.0)
            weekly_sentiment["neg_share_smoothed"] = weekly_sentiment["neg_share_smoothed"].fillna(0.0)
            weekly_sentiment["review_count"] = weekly_sentiment["review_count"].fillna(0).astype(int)

        if clean_stock is not None and not clean_stock.empty:
            save_stock_snapshots(retailer_id, clean_stock, config_path=config_path)

    # 3. Build features using Phase 4 build_features()
    features_df = build_features(
        weekly_sales=weekly_sales,
        weekly_sentiment=weekly_sentiment,
        group_col="product_id",
        horizon_weeks=horizon_weeks,
    )

    # Check saved models exist
    fcst_meta_path = models_dir / "forecast_meta.json"
    fcst_nosent_path = models_dir / "forecast_no_sent_meta.json"
    risk_meta_path = models_dir / "risk_meta.json"
    risk_nosent_path = models_dir / "risk_no_sent_meta.json"

    if not fcst_meta_path.exists():
        return {
            "results": pd.DataFrame(),
            "not_forecastable": pd.DataFrame(),
            "weekly_history": features_df,
            "quality_report": quality_report,
            "warnings": warnings,
            "errors": [f"Saved models not found in '{models_dir}'. Run `python run_pipeline.py --all` first."],
        }

    fcst_meta = json.loads(fcst_meta_path.read_text(encoding="utf-8"))
    fcst_nosent_meta = (
        json.loads(fcst_nosent_path.read_text(encoding="utf-8"))
        if fcst_nosent_path.exists()
        else fcst_meta
    )
    scale_p95 = float(fcst_meta["1"].get("train_scale_p95", float("inf")))

    # Load forecast regressors
    regs_sent = {}
    regs_nosent = {}
    for h in range(1, horizon_weeks + 1):
        r_s = XGBRegressor()
        r_s.load_model(models_dir / f"xgb_forecast_h{h}.json")
        regs_sent[h] = r_s

        ns_file = models_dir / f"xgb_forecast_no_sent_h{h}.json"
        if ns_file.exists():
            r_ns = XGBRegressor()
            r_ns.load_model(ns_file)
            regs_nosent[h] = r_ns
        else:
            regs_nosent[h] = r_s

    # Load risk classifiers if needed
    clf_sent, risk_meta = None, None
    clf_nosent, risk_nosent_meta = None, None
    if risk_meta_path.exists():
        risk_meta = json.loads(risk_meta_path.read_text(encoding="utf-8"))
        clf_sent = XGBClassifier()
        clf_sent.load_model(models_dir / "xgb_risk_classifier.json")
    if risk_nosent_path.exists():
        risk_nosent_meta = json.loads(risk_nosent_path.read_text(encoding="utf-8"))
        clf_nosent = XGBClassifier()
        clf_nosent.load_model(models_dir / "xgb_risk_classifier_no_sent.json")

    stock_lookup = (
        clean_stock.set_index("product_id").to_dict("index")
        if clean_stock is not None and not clean_stock.empty
        else {}
    )

    result_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    log_rows: list[dict[str, Any]] = []
    run_id = uuid.uuid4().hex[:12]
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    global_version = f"global_{mode}_v1"

    for pid, p_hist in features_df.groupby("product_id"):
        p_hist = p_hist.sort_values("week")
        n_weeks = len(p_hist)
        latest = p_hist.tail(1).copy()
        last_week = pd.Timestamp(latest["week"].iloc[0])

        if n_weeks < 8:
            skipped_rows.append(
                {
                    "product_id": pid,
                    "weeks_history": n_weeks,
                    "reason": "Under 8 weeks of history",
                }
            )
            continue

        zero_share = float((p_hist["units_sold"] == 0).mean())
        mean_units = float(p_hist["units_sold"].mean())
        reviews_last_8w = int(p_hist.tail(8)["review_count"].sum())
        has_reviews = reviews_last_8w >= 5

        # Determine forecast routing
        confidence = "High"
        conf_reason = ""
        if n_weeks < 30:
            confidence = "Low"
            conf_reason = f"Short history ({n_weeks}w < 30w)"
        elif mean_units > scale_p95:
            confidence = "Low"
            conf_reason = f"Outside training scale (mean {mean_units:.1f} > p95 {scale_p95:.1f})"
        elif zero_share > 0.50:
            confidence = "Low"
            conf_reason = f"Intermittent demand ({zero_share:.0%} zero weeks)"

        if confidence == "Low":
            warnings.append(f"{pid}: Low confidence — {conf_reason}; using 4w moving average baseline.")
            ma_val = float(round(max(0.0, latest["roll_mean_4w"].iloc[0]), 2))
            fcst_vals = [ma_val] * horizon_weeks
            model_used = "baseline_moving_avg_4w"
        else:
            fcst_vals = []
            if has_reviews:
                model_used = "xgb_with_sentiment"
                for h in range(1, horizon_weeks + 1):
                    m_info = fcst_meta[str(h)]
                    X_h = _align_columns(latest, m_info["feature_cols"], m_info["category_levels"])
                    p = float(regs_sent[h].predict(X_h)[0])
                    if m_info["use_log1p"]:
                        p = float(np.expm1(p))
                    fcst_vals.append(round(max(0.0, p), 2))
            else:
                model_used = "xgb_no_sentiment"
                for h in range(1, horizon_weeks + 1):
                    m_info = fcst_nosent_meta[str(h)]
                    X_h = _align_columns(latest, m_info["feature_cols"], m_info["category_levels"])
                    p = float(regs_nosent[h].predict(X_h)[0])
                    if m_info["use_log1p"]:
                        p = float(np.expm1(p))
                    fcst_vals.append(round(max(0.0, p), 2))

        global_fcst_vals = list(fcst_vals)
        local_corrs = [None] * horizon_weeks
        local_weights = [0.0] * horizon_weeks
        local_version = None

        if confidence == "High":
            corr_fn = apply_local_correction_fn
            if corr_fn is None and retailer_id is not None:
                from src.retailer_model import apply_local_correction
                corr_fn = apply_local_correction
            if corr_fn is not None:
                corr_info = corr_fn(
                    latest_row=latest.iloc[0],
                    global_forecasts=global_fcst_vals,
                    retailer_id=retailer_id,
                    config_path=config_path,
                )
                if corr_info and corr_info.get("active"):
                    fcst_vals = [round(max(0.0, float(v)), 2) for v in corr_info["final_forecasts"]]
                    local_corrs = corr_info["local_corrections"]
                    local_weights = corr_info["local_weights"]
                    local_version = corr_info.get("local_model_version")
                    model_used = f"hybrid({model_used}+{local_version})"

        for h in range(1, horizon_weeks + 1):
            latest[f"forecast_h{h}"] = global_fcst_vals[h - 1]  # Risk classifier keeps using global forecast (Sec 8e)

        lead_demand = round(sum(fcst_vals[:lead_time]), 2)
        sent_display = (
            round(float(latest["sentiment_smoothed"].iloc[0]), 3) if has_reviews else np.nan
        )

        # Stock & Risk routing
        stk_info = stock_lookup.get(pid)
        stock_val = np.nan
        risk_label = "Stock not provided"
        risk_reason = "Stock not provided"

        if stk_info is not None:
            stock_date = pd.Timestamp(stk_info["date"])
            staleness_weeks = (last_week - stock_date).days / 7.0
            if staleness_weeks > 8.0:
                warnings.append(f"{pid}: Stock dated {staleness_weeks:.1f}w before last sales week (>8w); risk skipped.")
                risk_reason = "Stale stock (>8 weeks old)"
            else:
                if staleness_weeks > 4.0:
                    warnings.append(f"{pid}: Stale stock ({staleness_weeks:.1f}w old).")
                stock_val = float(stk_info["stock_units"])
                if confidence == "Low":
                    risk_label = "Not scored (Low confidence)"
                    risk_reason = f"Forecast is Low confidence ({conf_reason})"
                elif clf_sent is not None:
                    latest["simulated_stock"] = stock_val
                    latest = add_inventory_features(latest, config)
                    if has_reviews:
                        X_r = _align_columns(latest, risk_meta["feature_cols"], risk_meta["category_levels"])
                        idx_to_cls = {int(k): v for k, v in risk_meta["idx_to_cls"].items()}
                        risk_label = idx_to_cls[int(clf_sent.predict(X_r)[0])]
                    else:
                        use_clf = clf_nosent or clf_sent
                        use_meta = risk_nosent_meta or risk_meta
                        X_r = _align_columns(latest, use_meta["feature_cols"], use_meta["category_levels"])
                        idx_to_cls = {int(k): v for k, v in use_meta["idx_to_cls"].items()}
                        risk_label = idx_to_cls[int(use_clf.predict(X_r)[0])]
                    latest["predicted_risk"] = risk_label
                    risk_reason = format_risk_reason(latest.iloc[0]) + " (Model trained on simulated inventory)"

        row_out: dict[str, Any] = {
            "product_id": pid,
            "category": latest["category"].iloc[0],
            "last_sales_week": last_week.date().isoformat(),
            "weeks_history": n_weeks,
        }
        for h in range(1, horizon_weeks + 1):
            row_out[f"forecast_week_{h}"] = fcst_vals[h - 1]
        row_out["expected_lead_time_demand"] = lead_demand
        row_out["forecast_4w_sum"] = round(sum(fcst_vals), 2)
        row_out["stock_units"] = stock_val
        row_out["sentiment_score"] = sent_display
        row_out["risk_label"] = risk_label
        row_out["risk_reason"] = risk_reason
        row_out["confidence"] = confidence
        row_out["confidence_reason"] = conf_reason
        row_out["model_used"] = model_used
        result_rows.append(row_out)

        if retailer_id is not None:
            for h in range(1, horizon_weeks + 1):
                target_w = (last_week + pd.Timedelta(weeks=h)).date().isoformat()
                log_rows.append(
                    {
                        "retailer_id": retailer_id,
                        "run_id": run_id,
                        "run_time": run_time,
                        "product_id": pid,
                        "prediction_week": last_week.date().isoformat(),
                        "horizon": h,
                        "target_week": target_w,
                        "global_forecast": float(global_fcst_vals[h - 1]),
                        "local_correction": None if local_corrs[h - 1] is None else float(local_corrs[h - 1]),
                        "local_weight": float(local_weights[h - 1]),
                        "final_forecast": float(fcst_vals[h - 1]),
                        "global_model_version": global_version,
                        "local_model_version": local_version,
                        "confidence": confidence,
                        "model_used": model_used,
                        "stock_snapshot_units": None if pd.isna(stock_val) else float(stock_val),
                        "risk_label": risk_label,
                    }
                )

    if retailer_id is not None and log_rows:
        append_prediction_log(retailer_id, log_rows, config_path=config_path)

    if skipped_rows:
        warnings.append(f"{len(skipped_rows)} product(s) had under 8 weeks of history and were skipped.")

    return {
        "results": pd.DataFrame(result_rows),
        "not_forecastable": pd.DataFrame(skipped_rows),
        "weekly_history": features_df,
        "quality_report": quality_report,
        "warnings": warnings,
        "errors": [],
    }
