"""Phase 8e: Retailer-specific incremental learning (River ARFRegressor) and gated hybrid forecast."""

import json
import pickle
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd
from river.forest import ARFRegressor
from xgboost import XGBRegressor

from src.actuals import match_predictions_to_actuals
from src.features import BASE_NUMERIC_FEATURES, SENTIMENT_FEATURES, build_features
from src.forecast import _prepare_X, compute_forecast_metrics
from src.storage import (
    get_active_model_record,
    load_actuals,
    load_learning_table,
    load_model_registry,
    load_prediction_log,
    load_weekly_sales,
    load_weekly_sentiment,
    register_model_version,
    retailer_models_dir,
    save_learning_table,
    set_model_status,
)
from src.utils import load_config, resolve_path

RETAILER_FEATURE_COLS: list[str] = [
    "sales_t",
    "sales_lag_1",
    "sales_lag_2",
    "sales_lag_4",
    "roll_mean_4w",
    "roll_std_4w",
    "roll_mean_8w",
    "trend_slope_8w",
    "pct_change_4w",
    "week_of_year",
    "month",
    "is_holiday_week",
    "product_age_weeks",
    "sentiment_smoothed",
    "review_count",
    "global_forecast",
]


def _row_to_river_dict(row: pd.Series, feature_cols: list[str]) -> dict[str, float]:
    d: dict[str, float] = {}
    for c in feature_cols:
        val = row.get(c, 0.0)
        d[c] = 0.0 if pd.isna(val) else float(val)
    return d


def compute_hybrid_forecast(
    global_fcst: float,
    correction: float,
    weight: float,
    clip_val: float = 1.0,
) -> float:
    """Scale-free log-ratio hybrid formula floored at zero."""
    c = float(np.clip(correction, -clip_val, clip_val))
    val = (max(0.0, float(global_fcst)) + 1.0) * float(np.exp(float(weight) * c)) - 1.0
    return max(0.0, val)


def build_learning_table(
    retailer_id: str,
    mode: str = "general",
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build/refresh learning_table.parquet from historical backfill + matched actuals."""
    config = load_config(config_path)
    mode_cfg = config[mode]
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    models_dir = resolve_path(f"models/{mode}")

    weekly_sales = load_weekly_sales(retailer_id, config_path=config_path)
    if weekly_sales.empty:
        return pd.DataFrame()
    weekly_sales["week"] = pd.to_datetime(weekly_sales["week"])

    weekly_sent = load_weekly_sentiment(retailer_id, config_path=config_path)
    if weekly_sent.empty:
        weekly_sent = weekly_sales[["product_id", "week"]].copy()
        weekly_sent["sentiment_smoothed"] = 0.0
        weekly_sent["neg_share_smoothed"] = 0.0
        weekly_sent["review_count"] = 0
    else:
        weekly_sent["week"] = pd.to_datetime(weekly_sent["week"])

    feat_df = build_features(
        weekly_sales=weekly_sales,
        weekly_sentiment=weekly_sent,
        group_col="product_id",
        horizon_weeks=horizon_weeks,
    )

    # Load global forecasters (use no-sentiment when product has < 5 recent reviews)
    fcst_meta_path = models_dir / "forecast_meta.json"
    fcst_nosent_path = models_dir / "forecast_no_sent_meta.json"
    if not fcst_meta_path.exists():
        return pd.DataFrame()

    fcst_meta = json.loads(fcst_meta_path.read_text(encoding="utf-8"))
    fcst_nosent_meta = (
        json.loads(fcst_nosent_path.read_text(encoding="utf-8"))
        if fcst_nosent_path.exists()
        else fcst_meta
    )

    # Eligible backfill rows: at least 8 weeks of history at week t
    elig = feat_df[feat_df["product_age_weeks"] >= 8].copy()
    if elig.empty:
        return pd.DataFrame()

    # Rolling 8-week review count per row to route with/without sentiment cleanly
    elig["rev_8w"] = (
        elig.groupby("product_id")["review_count"]
        .rolling(8, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    has_sent_mask = elig["rev_8w"] >= 5

    rows_list: list[pd.DataFrame] = []
    for h in range(1, horizon_weeks + 1):
        target_col = f"target_h{h}"
        sub = elig.dropna(subset=[target_col]).copy()
        if sub.empty:
            continue

        reg_s = XGBRegressor()
        reg_s.load_model(models_dir / f"xgb_forecast_h{h}.json")
        reg_ns = XGBRegressor()
        ns_path = models_dir / f"xgb_forecast_no_sent_h{h}.json"
        reg_ns.load_model(ns_path if ns_path.exists() else models_dir / f"xgb_forecast_h{h}.json")

        sub["global_forecast"] = 0.0
        s_mask = sub["rev_8w"] >= 5
        if s_mask.any():
            m_s = fcst_meta[str(h)]
            X_s, _ = _prepare_X(sub.loc[s_mask], m_s["feature_cols"], m_s["category_levels"])
            p_s = reg_s.predict(X_s)
            if m_s["use_log1p"]:
                p_s = np.expm1(p_s)
            sub.loc[s_mask, "global_forecast"] = np.clip(p_s, 0.0, None)
        if (~s_mask).any():
            m_ns = fcst_nosent_meta[str(h)]
            X_ns, _ = _prepare_X(sub.loc[~s_mask], m_ns["feature_cols"], m_ns["category_levels"])
            p_ns = reg_ns.predict(X_ns)
            if m_ns["use_log1p"]:
                p_ns = np.expm1(p_ns)
            sub.loc[~s_mask, "global_forecast"] = np.clip(p_ns, 0.0, None)

        sub["horizon"] = h
        sub["prediction_week"] = sub["week"]
        sub["target_week"] = sub["week"] + pd.Timedelta(weeks=h)
        sub["actual_units"] = sub[target_col].astype(float)
        sub["source"] = "backfill"
        rows_list.append(sub)

    if not rows_list:
        return pd.DataFrame()

    learning_df = pd.concat(rows_list, ignore_index=True)

    # Also incorporate any matched prediction_log + actuals rows (overriding backfill for same key)
    log_df = load_prediction_log(retailer_id, config_path=config_path)
    act_df = load_actuals(retailer_id, config_path=config_path)
    if not log_df.empty and not act_df.empty:
        matched, _ = match_predictions_to_actuals(log_df, act_df, weekly_sales=weekly_sales)
        if not matched.empty:
            matched_keys = matched[["product_id", "prediction_week_dt", "horizon", "global_forecast", "actual_units"]].rename(
                columns={"prediction_week_dt": "prediction_week", "global_forecast": "log_gf", "actual_units": "log_act"}
            )
            learning_df = learning_df.merge(
                matched_keys, on=["product_id", "prediction_week", "horizon"], how="left"
            )
            has_log = learning_df["log_gf"].notna()
            learning_df.loc[has_log, "global_forecast"] = learning_df.loc[has_log, "log_gf"]
            learning_df.loc[has_log, "actual_units"] = learning_df.loc[has_log, "log_act"]
            learning_df.loc[has_log, "source"] = "matched_log"
            learning_df = learning_df.drop(columns=["log_gf", "log_act"])

    learning_df = learning_df.sort_values(["prediction_week", "product_id", "horizon"]).reset_index(drop=True)
    save_learning_table(retailer_id, learning_df, config_path=config_path)
    return learning_df


def get_learning_status(
    retailer_id: str, config_path: str | Path | None = None
) -> dict[str, Any]:
    """Check whether retailer workspace meets all three unlock thresholds."""
    cfg = load_config(config_path)
    l_cfg = cfg["retailer"]["learning"]
    req_weeks = int(l_cfg["unlock_weeks"])
    req_prods = int(l_cfg["unlock_products"])
    req_rows = int(l_cfg["unlock_rows_per_horizon"])

    ws = load_weekly_sales(retailer_id, config_path=config_path)
    lt = load_learning_table(retailer_id, config_path=config_path)

    total_weeks = int(ws["week"].nunique()) if not ws.empty else 0
    prods_26w = int((ws.groupby("product_id")["week"].nunique() >= req_weeks).sum()) if not ws.empty else 0
    min_rows_per_h = int(lt.groupby("horizon").size().min()) if not lt.empty else 0

    unlocked = (total_weeks >= req_weeks) and (prods_26w >= req_prods) and (min_rows_per_h >= req_rows)
    active_rec = get_active_model_record(retailer_id, config_path=config_path)

    return {
        "unlocked": unlocked,
        "status": "active" if active_rec else ("unlocked" if unlocked else "cold_start"),
        "weeks_of_history": total_weeks,
        "required_weeks": req_weeks,
        "products_with_min_weeks": prods_26w,
        "required_products": req_prods,
        "min_rows_per_horizon": min_rows_per_h,
        "required_rows_per_horizon": req_rows,
        "active_model": active_rec,
    }


def train_and_gate_retailer_model(
    retailer_id: str,
    learning_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
    force_unlocked: bool = False,
) -> dict[str, Any]:
    """Train/incrementally update River ARFRegressor per horizon, tune blend weights, and run gate."""
    cfg = load_config(config_path)
    l_cfg = cfg["retailer"]["learning"]
    clip_val = float(l_cfg["correction_clip"])
    holdout_weeks = int(l_cfg["holdout_weeks"])
    gap_weeks = int(l_cfg["holdout_gap_weeks"])
    weights_grid = [float(w) for w in l_cfg["blend_weights"]]
    min_rel_gain = float(l_cfg["gate_min_rel_wape_gain"])
    max_h_reg = float(l_cfg["gate_max_horizon_regression"])
    full_refit_every = int(l_cfg.get("full_refit_every", 5))

    if learning_df is None:
        learning_df = load_learning_table(retailer_id, config_path=config_path)
    if learning_df.empty:
        return {"promoted": False, "reason": "Learning table is empty."}

    if not force_unlocked:
        st = get_learning_status(retailer_id, config_path=config_path)
        if not st["unlocked"]:
            return {"promoted": False, "reason": f"Learning locked: {st}"}

    df = learning_df.copy()
    df["prediction_week"] = pd.to_datetime(df["prediction_week"])
    df["target_week"] = pd.to_datetime(df["target_week"])
    df["log_ratio_target"] = np.clip(
        np.log((df["actual_units"] + 1.0) / (df["global_forecast"] + 1.0)),
        -clip_val,
        clip_val,
    )

    max_target_w = df["target_week"].max()
    holdout_start = max_target_w - pd.Timedelta(weeks=holdout_weeks)
    train_target_cutoff = holdout_start - pd.Timedelta(weeks=gap_weeks)

    train_df = df[df["target_week"] <= train_target_cutoff].sort_values("prediction_week")
    holdout_df = df[df["target_week"] > holdout_start].sort_values("prediction_week")

    if train_df.empty or holdout_df.empty:
        return {"promoted": False, "reason": "Insufficient rows for time-based holdout split."}

    registry = load_model_registry(retailer_id, config_path=config_path)
    n_prev_updates = len(registry)
    do_full_refit = (n_prev_updates == 0) or ((n_prev_updates + 1) % full_refit_every == 0)

    active_rec = get_active_model_record(retailer_id, config_path=config_path)
    champ_bundle = None
    if active_rec and Path(active_rec["model_path"]).exists():
        with open(active_rec["model_path"], "rb") as f:
            champ_bundle = pickle.load(f)

    prev_bundle = champ_bundle if (champ_bundle and not do_full_refit) else None

    models_by_h: dict[int, ARFRegressor] = {}
    weights_by_h: dict[str, float] = {}
    last_trained_week = (
        pd.Timestamp(prev_bundle["last_trained_week"]) if prev_bundle else pd.Timestamp.min
    )

    holdout_global_preds: list[float] = []
    holdout_champ_preds: list[float] = []
    holdout_hybrid_preds: list[float] = []
    holdout_actuals: list[float] = []
    horizon_wape_champ: dict[int, float] = {}
    horizon_wape_hybrid: dict[int, float] = {}

    for h in sorted(df["horizon"].unique()):
        h = int(h)
        tr_h = train_df[train_df["horizon"] == h]
        ho_h = holdout_df[holdout_df["horizon"] == h]
        if tr_h.empty or ho_h.empty:
            continue

        if prev_bundle and h in prev_bundle["models"]:
            arf = pickle.loads(pickle.dumps(prev_bundle["models"][h]))
            tr_fit = tr_h[tr_h["prediction_week"] > last_trained_week]
        else:
            arf = ARFRegressor(n_models=10, seed=42)
            tr_fit = tr_h

        for _, row in tr_fit.iterrows():
            x_dict = _row_to_river_dict(row, RETAILER_FEATURE_COLS)
            arf.learn_one(x_dict, float(row["log_ratio_target"]))
        models_by_h[h] = arf

        # Predict corrections on holdout (never trained on holdout)
        ho_corrs = [
            float(arf.predict_one(_row_to_river_dict(r, RETAILER_FEATURE_COLS)) or 0.0)
            for _, r in ho_h.iterrows()
        ]
        ho_y = ho_h["actual_units"].to_numpy(dtype=float)
        ho_gf = ho_h["global_forecast"].to_numpy(dtype=float)

        # Evaluate current champion on the exact same holdout rows
        if champ_bundle and h in champ_bundle["models"]:
            cw = float(champ_bundle["weights"].get(str(h), 0.0))
            if cw > 0.0:
                c_arf = champ_bundle["models"][h]
                c_corrs = [
                    float(c_arf.predict_one(_row_to_river_dict(r, RETAILER_FEATURE_COLS)) or 0.0)
                    for _, r in ho_h.iterrows()
                ]
                ho_champ = np.array(
                    [compute_hybrid_forecast(g, c, cw, clip_val) for g, c in zip(ho_gf, c_corrs)]
                )
            else:
                ho_champ = ho_gf
        else:
            ho_champ = ho_gf

        best_w = 0.0
        best_wape = compute_forecast_metrics(ho_y, ho_gf)["wape"]
        best_preds = ho_gf

        for w in weights_grid:
            if w == 0.0:
                continue
            cand_preds = np.array(
                [compute_hybrid_forecast(g, c, w, clip_val) for g, c in zip(ho_gf, ho_corrs)]
            )
            cand_wape = compute_forecast_metrics(ho_y, cand_preds)["wape"]
            if cand_wape < best_wape:
                best_wape = cand_wape
                best_w = w
                best_preds = cand_preds

        weights_by_h[str(h)] = best_w
        horizon_wape_champ[h] = compute_forecast_metrics(ho_y, ho_champ)["wape"]
        horizon_wape_hybrid[h] = best_wape
        holdout_global_preds.extend(ho_gf.tolist())
        holdout_champ_preds.extend(ho_champ.tolist())
        holdout_hybrid_preds.extend(best_preds.tolist())
        holdout_actuals.extend(ho_y.tolist())

    overall_global_wape = compute_forecast_metrics(
        np.array(holdout_actuals), np.array(holdout_global_preds)
    )["wape"]
    overall_champ_wape = compute_forecast_metrics(
        np.array(holdout_actuals), np.array(holdout_champ_preds)
    )["wape"]
    overall_hybrid_wape = compute_forecast_metrics(
        np.array(holdout_actuals), np.array(holdout_hybrid_preds)
    )["wape"]

    rel_gain = (
        (overall_champ_wape - overall_hybrid_wape) / overall_champ_wape
        if overall_champ_wape > 0
        else 0.0
    )

    worst_h_reg = 0.0
    for h in horizon_wape_champ:
        c_w = horizon_wape_champ[h]
        h_w = horizon_wape_hybrid[h]
        if c_w > 0:
            worst_h_reg = max(worst_h_reg, (h_w - c_w) / c_w)

    has_nonzero_weight = any(w > 0.0 for w in weights_by_h.values())
    gate_passed = (
        has_nonzero_weight
        and (rel_gain >= min_rel_gain)
        and (overall_hybrid_wape <= overall_global_wape)
        and (worst_h_reg <= max_h_reg)
    )
    if gate_passed:
        gate_reason = (
            f"Promoted: holdout WAPE improved {rel_gain:.1%} vs champion "
            f"({overall_hybrid_wape:.3f} vs {overall_champ_wape:.3f}), max horizon regression {worst_h_reg:.1%}."
        )
        status = "active"
    else:
        gate_reason = (
            f"Rejected: relative gain {rel_gain:.1%} (< {min_rel_gain:.1%}) "
            f"or horizon regression {worst_h_reg:.1%} (> {max_h_reg:.1%})."
        )
        status = "rejected"

    version = f"arf_v{n_prev_updates + 1}_{uuid.uuid4().hex[:6]}"
    mdir = retailer_models_dir(retailer_id, config_path=config_path)
    model_path = mdir / f"{version}.pkl"
    bundle = {
        "version": version,
        "models": models_by_h,
        "weights": weights_by_h,
        "clip_val": clip_val,
        "feature_cols": RETAILER_FEATURE_COLS,
        "last_trained_week": train_df["prediction_week"].max().date().isoformat(),
    }
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    register_model_version(
        retailer_id=retailer_id,
        version=version,
        status=status,
        train_rows=len(train_df),
        holdout_wape_global=overall_global_wape,
        holdout_wape_hybrid=overall_hybrid_wape,
        weights=weights_by_h,
        gate_passed=gate_passed,
        gate_reason=gate_reason,
        model_path=str(model_path),
        config_path=config_path,
    )

    return {
        "promoted": gate_passed,
        "version": version,
        "status": status,
        "reason": gate_reason,
        "holdout_wape_global": overall_global_wape,
        "holdout_wape_hybrid": overall_hybrid_wape,
        "weights": weights_by_h,
    }


def rollback_model_version(
    retailer_id: str, target_version: str, config_path: str | Path | None = None
) -> None:
    """Restore an earlier registered retailer model version to active."""
    set_model_status(retailer_id, target_version, "active", config_path=config_path)


def apply_local_correction(
    latest_row: pd.Series,
    global_forecasts: list[float],
    retailer_id: str | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply the active River ARF correction if present; otherwise fall back to global."""
    if retailer_id is None:
        return {"active": False}
    rec = get_active_model_record(retailer_id, config_path=config_path)
    if rec is None or not Path(rec["model_path"]).exists():
        return {"active": False}

    with open(rec["model_path"], "rb") as f:
        bundle = pickle.load(f)

    clip_val = float(bundle.get("clip_val", 1.0))
    weights = bundle.get("weights", {})
    models = bundle.get("models", {})

    final_fcsts: list[float] = []
    corrs: list[float] = []
    used_weights: list[float] = []

    for h, gf in enumerate(global_forecasts, start=1):
        w = float(weights.get(str(h), 0.0))
        arf = models.get(h)
        if arf is None or w == 0.0:
            corrs.append(0.0)
            used_weights.append(0.0)
            final_fcsts.append(float(gf))
        else:
            row_copy = latest_row.copy()
            row_copy["global_forecast"] = float(gf)
            x_dict = _row_to_river_dict(row_copy, bundle["feature_cols"])
            c = float(np.clip(arf.predict_one(x_dict) or 0.0, -clip_val, clip_val))
            corrs.append(c)
            used_weights.append(w)
            final_fcsts.append(compute_hybrid_forecast(gf, c, w, clip_val))

    return {
        "active": any(w > 0.0 for w in used_weights),
        "final_forecasts": final_fcsts,
        "local_corrections": corrs,
        "local_weights": used_weights,
        "local_model_version": rec["version"],
    }
