"""Phase 7: Evaluation, feature importance explanations, slice breakdowns, and sanity checks."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.forecast import _prepare_X, compute_forecast_metrics, make_time_splits
from src.modes.general import RISK_CLASSES, make_labels
from src.risk_model import add_inventory_features, simulate_stock
from src.utils import load_config, resolve_path


def format_risk_reason(row: pd.Series) -> str:
    """Generate a concise human-readable explanation for a product's predicted risk."""
    risk = str(row.get("predicted_risk", row.get("risk_label", "Healthy")))
    cover = float(row.get("forecast_cover_weeks", row.get("backward_cover_weeks", 0.0)))
    pct_chg = float(row.get("pct_change_4w", 0.0)) * 100.0
    sent = float(row.get("sentiment_smoothed", 0.0))
    sent_chg = float(row.get("sentiment_change_4w", 0.0))

    trend_txt = (
        f"demand rising {pct_chg:+.0f}%"
        if pct_chg > 5
        else f"demand falling {pct_chg:.0f}%"
        if pct_chg < -5
        else "demand steady"
    )
    sent_txt = (
        "negative reviews rising"
        if sent_chg < -0.05 or sent < -0.2
        else "sentiment positive"
        if sent > 0.2
        else "sentiment neutral"
    )
    return f"{risk}: {cover:.1f} weeks of forecast cover, {trend_txt}, {sent_txt}."


def plot_feature_importance(
    model_path: Path,
    feature_cols: list[str],
    title: str,
    out_path: Path,
    top_k: int = 12,
    is_classifier: bool = False,
) -> Path:
    """Load a saved XGBoost model and plot its top_k feature importances."""
    model = XGBClassifier() if is_classifier else XGBRegressor()
    model.load_model(model_path)
    importances = model.feature_importances_
    s = pd.Series(importances, index=feature_cols).sort_values(ascending=True).tail(top_k)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    s.plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title(title)
    ax.set_xlabel("XGBoost Gain/Importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def compute_slice_breakdowns(
    df_fcst: pd.DataFrame,
    config: dict[str, Any],
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Break down +1w forecast MAE and WAPE on test by product category and sales volume."""
    mode = config["product_type"]
    models_dir = resolve_path(f"models/{mode}")
    meta = json.loads((models_dir / "forecast_meta.json").read_text(encoding="utf-8"))["1"]

    model = XGBRegressor()
    model.load_model(models_dir / "xgb_forecast_h1.json")

    tr_s, tr_e = splits["train"]
    te_s, te_e = splits["test"]
    group_col = config[mode]["product_selection"]["level"]

    train_vol = (
        df_fcst[(df_fcst["week"] >= tr_s) & (df_fcst["week"] <= tr_e)]
        .groupby(group_col)["units_sold"]
        .mean()
        .rename("train_mean_weekly_sales")
    )

    test_df = df_fcst[(df_fcst["week"] >= te_s) & (df_fcst["week"] <= te_e)].dropna(
        subset=["target_h1"]
    ).copy()
    X_te, _ = _prepare_X(test_df, meta["feature_cols"], meta["category_levels"])
    pred = model.predict(X_te)
    if meta["use_log1p"]:
        pred = np.expm1(pred)
    test_df["pred_h1"] = np.clip(pred, 0.0, None)
    test_df = test_df.merge(train_vol, on=group_col, how="left")
    test_df["train_mean_weekly_sales"] = test_df["train_mean_weekly_sales"].fillna(0.0)

    # 1. Category breakdown (top 8 categories by test volume)
    cat_rows = []
    for cat, grp in test_df.groupby("category"):
        m = compute_forecast_metrics(grp["target_h1"].to_numpy(), grp["pred_h1"].to_numpy())
        cat_rows.append(
            {
                "category": cat,
                "n_rows": len(grp),
                "total_actual_units": float(grp["target_h1"].sum()),
                **m,
            }
        )
    cat_df = pd.DataFrame(cat_rows).sort_values("total_actual_units", ascending=False).head(8)

    # 2. Volume bucket breakdown (Low / Medium / High based on training mean weekly sales)
    test_df["volume_bucket"] = pd.qcut(
        test_df["train_mean_weekly_sales"].rank(method="first"),
        q=3,
        labels=["Low volume", "Medium volume", "High volume"],
    )
    vol_rows = []
    for bucket, grp in test_df.groupby("volume_bucket", observed=False):
        m = compute_forecast_metrics(grp["target_h1"].to_numpy(), grp["pred_h1"].to_numpy())
        vol_rows.append(
            {
                "volume_bucket": str(bucket),
                "n_rows": len(grp),
                "mean_actual_units": float(grp["target_h1"].mean()),
                **m,
            }
        )
    vol_df = pd.DataFrame(vol_rows)
    return cat_df, vol_df


def build_example_explanations(
    df_fcst: pd.DataFrame,
    config: dict[str, Any],
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    """Select up to 4 representative test products (one per predicted risk class) with reasons."""
    mode = config["product_type"]
    mode_cfg = config[mode]
    group_col = mode_cfg["product_selection"]["level"]
    seed = int(config["simulation"]["seeds"][0])
    mult_range = tuple(
        mode_cfg.get("stock_multiplier_weeks", config["simulation"]["stock_multiplier_weeks"])
    )

    models_dir = resolve_path(f"models/{mode}")
    risk_meta = json.loads((models_dir / "risk_meta.json").read_text(encoding="utf-8"))
    clf = XGBClassifier()
    clf.load_model(models_dir / "xgb_risk_classifier.json")

    work = df_fcst.copy()
    work["simulated_stock"] = simulate_stock(work, seed=seed, multiplier_range=mult_range, group_col=group_col)
    work = add_inventory_features(work, config)
    work["actual_risk_label"] = make_labels(work, config)

    te_s, te_e = splits["test"]
    test_latest = (
        work[(work["week"] >= te_s) & (work["week"] <= te_e)]
        .sort_values("week")
        .groupby(group_col, as_index=False)
        .tail(1)
        .copy()
    )

    X_te, _ = _prepare_X(test_latest, risk_meta["feature_cols"], risk_meta["category_levels"])
    idx_to_cls = {int(k): v for k, v in risk_meta["idx_to_cls"].items()}
    test_latest["predicted_risk"] = [idx_to_cls[int(i)] for i in clf.predict(X_te)]
    test_latest["reason"] = test_latest.apply(format_risk_reason, axis=1)

    examples = []
    for cls in RISK_CLASSES:
        sub = test_latest[test_latest["predicted_risk"] == cls]
        if not sub.empty:
            examples.append(sub.sort_values("forecast_4w_sum", ascending=False).iloc[0])
    ex_df = pd.DataFrame(examples)[
        [
            group_col,
            "category",
            "week",
            "simulated_stock",
            "forecast_4w_sum",
            "forecast_cover_weeks",
            "sentiment_smoothed",
            "predicted_risk",
            "actual_risk_label",
            "reason",
        ]
    ]
    return ex_df.reset_index(drop=True)


def run_evaluation(config_path: str | None = None) -> None:
    """Run all Phase 7 evaluation plots, slice breakdowns, examples, and report."""
    config = load_config(config_path)
    mode = config["product_type"]
    processed_dir = resolve_path(config[mode]["processed_dir"])
    models_dir = resolve_path(f"models/{mode}")
    eda_dir = resolve_path("docs/eda")
    gap_weeks = int(config["split"]["gap_weeks"])

    df_fcst = pd.read_parquet(processed_dir / "expanding_forecasts.parquet")
    splits = make_time_splits(df_fcst["week"], gap_weeks=gap_weeks)

    # 1. Feature importance plots (Forecaster h1 + Risk Classifier)
    fcst_meta = json.loads((models_dir / "forecast_meta.json").read_text(encoding="utf-8"))["1"]
    plot_feature_importance(
        models_dir / "xgb_forecast_h1.json",
        fcst_meta["feature_cols"],
        "XGBoost Demand Forecaster (+1w) Feature Importance",
        eda_dir / "forecast_feature_importance.png",
        is_classifier=False,
    )

    risk_meta = json.loads((models_dir / "risk_meta.json").read_text(encoding="utf-8"))
    plot_feature_importance(
        models_dir / "xgb_risk_classifier.json",
        risk_meta["feature_cols"],
        "XGBoost Risk Classifier Feature Importance (Simulated PoC)",
        eda_dir / "risk_feature_importance.png",
        is_classifier=True,
    )

    # 2. Category & volume breakdowns
    cat_df, vol_df = compute_slice_breakdowns(df_fcst, config, splits)
    cat_df.to_csv(processed_dir / "category_error_breakdown.csv", index=False)
    vol_df.to_csv(processed_dir / "volume_error_breakdown.csv", index=False)

    # 3. Example product explanations
    ex_df = build_example_explanations(df_fcst, config, splits)
    ex_df.to_csv(processed_dir / "example_product_explanations.csv", index=False)

    # 4. Consolidated evaluation markdown report
    lines = [
        "# Phase 7: Evaluation & Explanation Report",
        "",
        "> **Note:** Demand forecasting and sentiment signals are validated on real Olist sales and reviews. Risk classification results are a **proof of concept on simulated inventory**.",
        "",
        "## Forecast Error by Category (Test Split, +1w Horizon)",
        "",
        "| Category | Rows | Actual Units | MAE | RMSE | WAPE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in cat_df.iterrows():
        lines.append(
            f"| {r['category']} | {int(r['n_rows'])} | {int(r['total_actual_units'])} "
            f"| {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape']:.3%} |"
        )

    lines.extend(
        [
            "",
            "## Forecast Error by Training Volume Bucket (Test Split, +1w Horizon)",
            "",
            "| Volume Bucket | Rows | Mean Actual Units | MAE | RMSE | WAPE |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in vol_df.iterrows():
        lines.append(
            f"| {r['volume_bucket']} | {int(r['n_rows'])} | {r['mean_actual_units']:.2f} "
            f"| {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape']:.3%} |"
        )

    lines.extend(
        [
            "",
            "## Example Product Risk Explanations (Test Split)",
            "",
            "| Product ID | Category | Predicted Risk | Explanation |",
            "|---|---|---|---|",
        ]
    )
    for _, r in ex_df.iterrows():
        lines.append(
            f"| `{str(r.iloc[0])[:12]}...` | {r['category']} | **{r['predicted_risk']}** | {r['reason']} |"
        )

    report_path = resolve_path("docs/evaluation_report.md")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("=== Category Error Breakdown (+1w Test) ===")
    print(cat_df.to_string(index=False))
    print("\n=== Volume Bucket Breakdown (+1w Test) ===")
    print(vol_df.to_string(index=False))
    print("\n=== Example Product Explanations ===")
    for _, r in ex_df.iterrows():
        print(f"- [{r.iloc[0][:10]} | {r['category']}] {r['reason']}")
    print(f"\nSaved report to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 7 evaluation and explanations.")
    parser.add_argument("--run", action="store_true", help="Generate Phase 7 evaluation artifacts.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.run:
        run_evaluation(args.config)
