"""Single-command offline pipeline runner and dashboard data precomputation (Phase 8)."""

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.data_prep import run_data_prep
from src.evaluate import format_risk_reason, run_evaluation
from src.features import run_feature_engineering
from src.forecast import _prepare_X, run_baselines, run_forecast_training
from src.modes.general import RISK_CLASSES, load_data
from src.risk_model import add_inventory_features, run_risk_experiment, simulate_stock
from src.sentiment import run_sentiment_pipeline
from src.utils import load_config, resolve_path


def prepare_dashboard_data(config_path: str | None = None) -> None:
    """Precompute latest product-level predictions and review table for Streamlit."""
    config = load_config(config_path)
    mode = config["product_type"]
    mode_cfg = config[mode]
    processed_dir = resolve_path(mode_cfg["processed_dir"])
    models_dir = resolve_path(f"models/{mode}")
    group_col = mode_cfg["product_selection"]["level"]
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    seed = int(config["simulation"]["seeds"][0])
    mult_range = tuple(
        mode_cfg.get("stock_multiplier_weeks", config["simulation"]["stock_multiplier_weeks"])
    )

    features_df = pd.read_parquet(processed_dir / "features.parquet")
    fcst_meta = json.loads((models_dir / "forecast_meta.json").read_text(encoding="utf-8"))
    risk_meta = json.loads((models_dir / "risk_meta.json").read_text(encoding="utf-8"))

    # Simulate stock consistently across the series, then take latest week per product
    work = features_df.sort_values([group_col, "week"]).copy()
    work["simulated_stock"] = simulate_stock(
        work, seed=seed, multiplier_range=mult_range, group_col=group_col
    )
    latest = work.groupby(group_col, as_index=False).tail(1).reset_index(drop=True)

    # Predict +1w..+4w using saved per-horizon XGBoost forecasters
    for h in range(1, horizon_weeks + 1):
        m_info = fcst_meta[str(h)]
        reg = XGBRegressor()
        reg.load_model(models_dir / f"xgb_forecast_h{h}.json")
        X_reg, _ = _prepare_X(latest, m_info["feature_cols"], m_info["category_levels"])
        pred = reg.predict(X_reg)
        if m_info["use_log1p"]:
            pred = np.expm1(pred)
        latest[f"forecast_h{h}"] = np.clip(pred, 0.0, None)

    latest = add_inventory_features(latest, config)

    # Predict risk class & class probabilities using saved XGBoost classifier
    clf = XGBClassifier()
    clf.load_model(models_dir / "xgb_risk_classifier.json")
    X_clf, _ = _prepare_X(latest, risk_meta["feature_cols"], risk_meta["category_levels"])
    probs = clf.predict_proba(X_clf)
    idx_to_cls = {int(k): v for k, v in risk_meta["idx_to_cls"].items()}
    pred_idx = probs.argmax(axis=1)
    latest["predicted_risk"] = [idx_to_cls[int(i)] for i in pred_idx]

    for i, cls_name in idx_to_cls.items():
        slug = cls_name.lower().replace(" ", "_")
        latest[f"risk_prob_{slug}"] = probs[:, i]
    for cls_name in RISK_CLASSES:
        slug = cls_name.lower().replace(" ", "_")
        if f"risk_prob_{slug}" not in latest.columns:
            latest[f"risk_prob_{slug}"] = 0.0

    latest["reason"] = latest.apply(format_risk_reason, axis=1)

    keep_cols = [
        group_col,
        "category",
        "week",
        "units_sold",
        "roll_mean_4w",
        "pct_change_4w",
        "peak_4w_sales",
        "avg_price",
        "simulated_stock",
        "backward_cover_weeks",
        "forecast_h1",
        "forecast_h2",
        "forecast_h3",
        "forecast_h4",
        "forecast_lead_sum",
        "forecast_4w_sum",
        "forecast_cover_weeks",
        "sentiment_smoothed",
        "neg_share_smoothed",
        "review_count",
        "sentiment_change_4w",
        "predicted_risk",
        "risk_prob_healthy",
        "risk_prob_understock_risk",
        "risk_prob_overstock_risk",
        "risk_prob_obsolescence_risk",
        "reason",
    ]
    latest[keep_cols].to_parquet(processed_dir / "dashboard_predictions.parquet", index=False)

    # Precompute product-linked review insights table
    cache_path = processed_dir / "review_sentiment_cache.parquet"
    if cache_path.exists():
        tables = load_data(config)
        selected_keys = set(latest[group_col].unique())
        links = tables["order_items"][["order_id", group_col]].drop_duplicates()
        links = links[links[group_col].isin(selected_keys)]
        rev_cache = pd.read_parquet(cache_path)
        dash_reviews = rev_cache.merge(links, on="order_id", how="inner")
        dash_reviews = dash_reviews[
            [
                group_col,
                "review_id",
                "review_score",
                "review_creation_date",
                "clean_text",
                "sentiment_score",
                "is_negative",
            ]
        ].sort_values(["review_creation_date", "sentiment_score"], ascending=[False, True])
        dash_reviews.to_parquet(processed_dir / "dashboard_reviews.parquet", index=False)

    print(
        f"Precomputed dashboard_predictions.parquet ({len(latest)} products) "
        f"in {processed_dir}"
    )


def run_all(config_path: str | None = None) -> None:
    """Run the full offline pipeline from Phase 2 through dashboard precomputation."""
    run_data_prep(config_path)
    run_sentiment_pipeline(config_path)
    run_feature_engineering(config_path)
    run_baselines(config_path)
    run_forecast_training(config_path)
    run_risk_experiment(config_path)
    run_evaluation(config_path)
    prepare_dashboard_data(config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline pipeline and precompute dashboard data.")
    parser.add_argument("--all", action="store_true", help="Run all phases end-to-end.")
    parser.add_argument(
        "--dashboard-only",
        action="store_true",
        help="Only precompute dashboard Parquet files from saved models.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.all:
        run_all(args.config)
    elif args.dashboard_only:
        prepare_dashboard_data(args.config)
    else:
        prepare_dashboard_data(args.config)
