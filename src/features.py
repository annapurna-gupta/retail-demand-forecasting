"""Shared lag, rolling, trend, calendar, product, and sentiment feature engineering (Phase 4)."""

import argparse
from typing import Any

import numpy as np
import pandas as pd

from src.utils import load_config, resolve_path

BASE_NUMERIC_FEATURES: list[str] = [
    "sales_t",
    "sales_lag_1",
    "sales_lag_2",
    "sales_lag_4",
    "sales_lag_8",
    "is_spike",
    "roll_mean_4w",
    "roll_std_4w",
    "roll_min_4w",
    "roll_max_4w",
    "roll_mean_8w",
    "roll_std_8w",
    "roll_min_8w",
    "roll_max_8w",
    "trend_slope_8w",
    "pct_change_4w",
    "peak_4w_sales",
    "weeks_since_peak",
    "week_of_year",
    "month",
    "is_holiday_week",
    "avg_price",
    "product_age_weeks",
]

SENTIMENT_FEATURES: list[str] = [
    "sentiment_smoothed",
    "neg_share_smoothed",
    "review_count",
    "sentiment_change_4w",
]


def get_feature_columns(include_sentiment: bool = True) -> list[str]:
    """Return the ordered list of model feature columns."""
    cols = list(BASE_NUMERIC_FEATURES)
    if include_sentiment:
        cols.extend(SENTIMENT_FEATURES)
    return cols


def _ols_slope(arr: np.ndarray) -> float:
    """Compute ordinary least-squares slope over a 1D array of observations."""
    n = len(arr)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x_mean = (n - 1) / 2.0
    dx = x - x_mean
    denom = float(np.dot(dx, dx))
    if denom == 0.0:
        return 0.0
    return float(np.dot(dx, arr - arr.mean()) / denom)


def _weeks_since_running_peak(roll_sum_4w: pd.Series) -> pd.Series:
    """Compute weeks elapsed since the running maximum 4-week sales total (<= t)."""
    running_max = roll_sum_4w.cummax()
    is_peak = roll_sum_4w >= running_max
    idx = np.arange(len(roll_sum_4w))
    last_peak_idx = pd.Series(np.where(is_peak, idx, np.nan), index=roll_sum_4w.index).ffill()
    return (idx - last_peak_idx).astype(int)


def _is_brazil_holiday_week(week_start: pd.Series) -> pd.Series:
    """Flag major Brazilian retail peak weeks (Black Friday, Christmas, Mother's/Valentine's Day)."""
    m = week_start.dt.month
    d = week_start.dt.day
    cond = (
        ((m == 11) & (d >= 20) & (d <= 27))  # Black Friday week
        | ((m == 12) & (d >= 11) & (d <= 24))  # Pre-Christmas / Christmas
        | ((m == 5) & (d >= 4) & (d <= 12))  # Mother's Day week
        | ((m == 6) & (d >= 5) & (d <= 12))  # Dia dos Namorados
    )
    return cond.astype(int)


def build_features(
    weekly_sales: pd.DataFrame,
    weekly_sentiment: pd.DataFrame,
    group_col: str = "product_id",
    horizon_weeks: int = 4,
) -> pd.DataFrame:
    """Build strictly past-only features at week t and future targets t+1..t+horizon_weeks."""
    df = weekly_sales.merge(
        weekly_sentiment[
            [
                group_col,
                "week",
                "sentiment_smoothed",
                "neg_share_smoothed",
                "review_count",
            ]
        ],
        on=[group_col, "week"],
        how="left",
    ).copy()

    df["week"] = pd.to_datetime(df["week"])
    df = df.sort_values([group_col, "week"]).reset_index(drop=True)

    df["sentiment_smoothed"] = df["sentiment_smoothed"].fillna(0.0)
    df["neg_share_smoothed"] = df["neg_share_smoothed"].fillna(0.0)
    df["review_count"] = df["review_count"].fillna(0).astype(int)

    grp = df.groupby(group_col, group_keys=False)

    # 1. Lag features (all <= t)
    df["sales_t"] = df["units_sold"].astype(float)
    for lag in (1, 2, 4, 8, 52):
        df[f"sales_lag_{lag}"] = grp["sales_t"].shift(lag)

    # 2. Rolling features over [t-w+1 .. t] (strictly <= t relative to targets t+1..t+h)
    for w in (4, 8):
        roll = grp["sales_t"].rolling(window=w, min_periods=1)
        df[f"roll_mean_{w}w"] = roll.mean().reset_index(level=0, drop=True)
        df[f"roll_std_{w}w"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
        df[f"roll_min_{w}w"] = roll.min().reset_index(level=0, drop=True)
        df[f"roll_max_{w}w"] = roll.max().reset_index(level=0, drop=True)

    roll_sum_4w = (
        grp["sales_t"].rolling(window=4, min_periods=1).sum().reset_index(level=0, drop=True)
    )

    # 3. Trend features (all <= t)
    df["trend_slope_8w"] = (
        grp["sales_t"]
        .rolling(window=8, min_periods=2)
        .apply(_ols_slope, raw=True)
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    df["pct_change_4w"] = (
        (df["sales_t"] - df["sales_lag_4"]) / (df["sales_lag_4"] + 1.0)
    ).fillna(0.0)
    df["peak_4w_sales"] = roll_sum_4w.groupby(df[group_col]).cummax()
    df["weeks_since_peak"] = (
        roll_sum_4w.groupby(df[group_col])
        .apply(_weeks_since_running_peak)
        .reset_index(level=0, drop=True)
    )

    # 4. Calendar features
    df["week_of_year"] = df["week"].dt.isocalendar().week.astype(int)
    df["month"] = df["week"].dt.month.astype(int)
    df["is_holiday_week"] = _is_brazil_holiday_week(df["week"])

    # 5. Product features
    df["product_age_weeks"] = grp.cumcount()
    if "product_category_name_english" in df.columns:
        df["category"] = df["product_category_name_english"].fillna("unknown")
    elif "product_category_name" in df.columns:
        df["category"] = df["product_category_name"].fillna("unknown")
    else:
        df["category"] = "unknown"

    # 6. Sentiment features (all <= t)
    df["sentiment_change_4w"] = (
        df["sentiment_smoothed"] - grp["sentiment_smoothed"].shift(4)
    ).fillna(0.0)

    # Future targets for forecasting: t+1 .. t+horizon_weeks (never used as features)
    for h in range(1, horizon_weeks + 1):
        df[f"target_h{h}"] = grp["sales_t"].shift(-h)

    return df


def run_feature_engineering(config_path: str | None = None) -> pd.DataFrame:
    """Load weekly_sales and weekly_sentiment, build features.parquet."""
    config = load_config(config_path)
    mode = config["product_type"]
    mode_cfg = config[mode]
    processed_dir = resolve_path(mode_cfg["processed_dir"])
    group_col = mode_cfg["product_selection"]["level"]
    horizon_weeks = int(mode_cfg["horizon_weeks"])

    sales_path = processed_dir / "weekly_sales.parquet"
    sent_path = processed_dir / "weekly_sentiment.parquet"
    if not sales_path.exists() or not sent_path.exists():
        raise FileNotFoundError(
            f"Missing {sales_path} or {sent_path}. Run Phases 2 and 3 first."
        )

    weekly_sales = pd.read_parquet(sales_path)
    weekly_sentiment = pd.read_parquet(sent_path)

    features_df = build_features(
        weekly_sales=weekly_sales,
        weekly_sentiment=weekly_sentiment,
        group_col=group_col,
        horizon_weeks=horizon_weeks,
    )
    out_path = processed_dir / "features.parquet"
    features_df.to_parquet(out_path, index=False)
    print(
        f"Saved features.parquet: {len(features_df)} rows, "
        f"{features_df.shape[1]} columns -> {out_path}"
    )
    return features_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 feature engineering.")
    parser.add_argument("--run", action="store_true", help="Build features.parquet.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.run:
        run_feature_engineering(args.config)
