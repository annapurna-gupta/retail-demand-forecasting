"""Data cleaning, weekly sales aggregation, zero-filling, spike flagging, and EDA (Phase 2)."""

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.modes.general import load_data, select_products
from src.utils import load_config, resolve_path


def _last_complete_week_start(max_ts: pd.Timestamp) -> pd.Timestamp:
    """Return the Monday start of the last complete Mon-Sun week covered by max_ts."""
    week_start = max_ts.to_period("W-SUN").start_time
    # day_of_week == 6 means Sunday (full 7 days covered); otherwise step back 1 week.
    if max_ts.day_of_week < 6:
        week_start = week_start - pd.Timedelta(days=7)
    return week_start


def flag_spikes_past_only(
    df: pd.DataFrame,
    group_col: str,
    window: int = 8,
    min_periods: int = 4,
    std_mult: float = 2.5,
    min_units: int = 3,
) -> pd.Series:
    """Flag demand spikes using strictly past weeks (shifted rolling mean + std_mult * std)."""
    shifted = df.groupby(group_col)["units_sold"].shift(1)
    roll_mean = (
        shifted.groupby(df[group_col])
        .rolling(window=window, min_periods=min_periods)
        .mean()
        .reset_index(level=0, drop=True)
    )
    roll_std = (
        shifted.groupby(df[group_col])
        .rolling(window=window, min_periods=min_periods)
        .std()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    threshold = roll_mean + std_mult * roll_std
    is_spike = (
        roll_mean.notna()
        & (df["units_sold"] >= min_units)
        & (df["units_sold"] > threshold)
    )
    return is_spike.astype(int)


def to_weekly(
    sales_df: pd.DataFrame,
    group_col: str = "product_id",
    date_col: str = "date",
    units_col: str = "units_sold",
    price_col: str = "price",
    max_complete_week: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Canonical weekly aggregation, incomplete-last-week trimming, and zero-filling."""
    df = sales_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.dropna(subset=[date_col])

    if max_complete_week is None:
        max_complete_week = _last_complete_week_start(df[date_col].max())
    df["week"] = df[date_col].dt.to_period("W-SUN").dt.start_time
    df = df[df["week"] <= max_complete_week]

    if price_col not in df.columns:
        df[price_col] = np.nan
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df["_rev"] = df[units_col].astype(float) * df[price_col].fillna(0.0)

    agg = (
        df.groupby([group_col, "week"], as_index=False)
        .agg(
            units_sold=(units_col, "sum"),
            revenue=("_rev", "sum"),
            num_orders=(date_col, "count"),
            avg_price=(price_col, "mean"),
        )
    )

    grid_parts = []
    for key, grp in agg.groupby(group_col):
        first_week = grp["week"].min()
        weeks = pd.date_range(first_week, max_complete_week, freq="W-MON")
        grid_parts.append(pd.DataFrame({group_col: key, "week": weeks}))
    if not grid_parts:
        return pd.DataFrame(
            columns=[group_col, "week", "units_sold", "revenue", "num_orders", "avg_price"]
        )
    grid = pd.concat(grid_parts, ignore_index=True)

    weekly = grid.merge(agg, on=[group_col, "week"], how="left")
    weekly["units_sold"] = weekly["units_sold"].fillna(0).astype(int)
    weekly["revenue"] = weekly["revenue"].fillna(0.0).astype(float)
    weekly["num_orders"] = weekly["num_orders"].fillna(0).astype(int)
    weekly = weekly.sort_values([group_col, "week"]).reset_index(drop=True)
    weekly["avg_price"] = (
        weekly.groupby(group_col)["avg_price"].ffill().bfill().astype(float)
    )
    return weekly


def build_weekly_sales(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    selected_products: pd.DataFrame,
    category_translation: pd.DataFrame | None = None,
    group_col: str = "product_id",
) -> pd.DataFrame:
    """Clean delivered orders, aggregate to product x week, fill zero weeks, and flag spikes."""
    delivered = orders.loc[
        orders["order_status"] == "delivered",
        ["order_id", "order_purchase_timestamp"],
    ].copy()
    delivered["order_purchase_timestamp"] = pd.to_datetime(
        delivered["order_purchase_timestamp"]
    )
    delivered = delivered.dropna(subset=["order_purchase_timestamp"])

    selected_ids = set(selected_products[group_col].tolist())
    items = order_items[["order_id", "product_id", "price"]].copy()
    items["price"] = pd.to_numeric(items["price"], errors="coerce")

    if group_col == "product_category_name":
        items = items.merge(
            products[["product_id", "product_category_name"]],
            on="product_id",
            how="left",
        )
        items["product_category_name"] = items["product_category_name"].fillna("unknown")

    items = items[items[group_col].isin(selected_ids)]
    merged = items.merge(
        delivered[["order_id", "order_purchase_timestamp"]], on="order_id", how="inner"
    )
    merged["units_sold"] = 1
    merged = merged.rename(columns={"order_purchase_timestamp": "date"})

    weekly = to_weekly(merged, group_col=group_col, date_col="date", units_col="units_sold", price_col="price")
    # Preserve exact num_orders (distinct order_id per product-week)
    max_w = weekly["week"].max()
    merged["week"] = merged["date"].dt.to_period("W-SUN").dt.start_time
    merged = merged[merged["week"] <= max_w]
    distinct_orders = (
        merged.groupby([group_col, "week"], as_index=False)["order_id"]
        .nunique()
        .rename(columns={"order_id": "_n_ord"})
    )
    weekly = weekly.merge(distinct_orders, on=[group_col, "week"], how="left")
    weekly["num_orders"] = weekly["_n_ord"].fillna(0).astype(int)
    weekly = weekly.drop(columns=["_n_ord"])

    # Attach category metadata
    if group_col == "product_id":
        prod_meta = products[["product_id", "product_category_name"]].drop_duplicates()
        prod_meta["product_category_name"] = prod_meta["product_category_name"].fillna(
            "unknown"
        )
        weekly = weekly.merge(prod_meta, on="product_id", how="left")

    if category_translation is not None and "product_category_name" in weekly.columns:
        weekly = weekly.merge(
            category_translation[
                ["product_category_name", "product_category_name_english"]
            ].drop_duplicates(),
            on="product_category_name",
            how="left",
        )
        weekly["product_category_name_english"] = weekly[
            "product_category_name_english"
        ].fillna(weekly["product_category_name"])

    weekly["is_spike"] = flag_spikes_past_only(weekly, group_col=group_col)
    return weekly


def generate_eda_plots(
    weekly_sales: pd.DataFrame,
    out_dir: Path,
    group_col: str = "product_id",
) -> list[Path]:
    """Generate and save Phase 2 EDA plots (trend, sample products, distribution)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Total weekly demand across selected products
    totals = weekly_sales.groupby("week", as_index=False)["units_sold"].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(totals["week"], totals["units_sold"], linewidth=1.8, color="#1f77b4")
    ax.set_title("Total Weekly Units Sold (Selected Olist Products)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Units Sold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = out_dir / "total_weekly_demand.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Top 4 products weekly series with spike flags
    top_keys = (
        weekly_sales.groupby(group_col)["units_sold"]
        .sum()
        .sort_values(ascending=False)
        .head(4)
        .index.tolist()
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for ax, key in zip(axes.flat, top_keys):
        sub = weekly_sales[weekly_sales[group_col] == key]
        ax.plot(sub["week"], sub["units_sold"], linewidth=1.4, label="Units sold")
        spikes = sub[sub["is_spike"] == 1]
        if not spikes.empty:
            ax.scatter(
                spikes["week"],
                spikes["units_sold"],
                color="red",
                zorder=5,
                s=30,
                label="Spike",
            )
        ax.set_title(f"{str(key)[:18]}...")
        ax.set_ylabel("Units")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Top 4 Products: Weekly Demand & Past-Only Spike Flags")
    fig.tight_layout()
    p2 = out_dir / "sample_products_series.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Distribution of weekly units sold & zero-week share
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    clipped = weekly_sales["units_sold"].clip(upper=weekly_sales["units_sold"].quantile(0.99))
    ax1.hist(clipped, bins=25, color="#2ca02c", edgecolor="white")
    ax1.set_title("Distribution of Weekly Units Sold (clipped at 99th pct)")
    ax1.set_xlabel("Units Sold per Week")
    ax1.set_ylabel("Product-Weeks")

    zero_share = weekly_sales.groupby(group_col)["units_sold"].apply(lambda s: (s == 0).mean())
    ax2.hist(zero_share * 100, bins=20, color="#ff7f0e", edgecolor="white")
    ax2.set_title("Zero-Demand Week Share per Product")
    ax2.set_xlabel("% Weeks with Zero Sales")
    ax2.set_ylabel("Products")
    fig.tight_layout()
    p3 = out_dir / "sales_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def run_data_prep(config_path: str | None = None) -> pd.DataFrame:
    """Execute Phase 2 cleaning, weekly aggregation, and EDA plot generation."""
    config = load_config(config_path)
    tables = load_data(config)
    sel_cfg = config["general"]["product_selection"]
    group_col = sel_cfg["level"]

    processed_dir = resolve_path(config["general"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    selected_path = processed_dir / "selected_products.parquet"

    if selected_path.exists():
        selected = pd.read_parquet(selected_path)
    else:
        selected = select_products(
            tables["orders"], tables["order_items"], tables["products"], config
        )
        selected.to_parquet(selected_path, index=False)

    weekly_sales = build_weekly_sales(
        orders=tables["orders"],
        order_items=tables["order_items"],
        products=tables["products"],
        selected_products=selected,
        category_translation=tables.get("category_translation"),
        group_col=group_col,
    )

    out_path = processed_dir / "weekly_sales.parquet"
    weekly_sales.to_parquet(out_path, index=False)

    eda_dir = resolve_path("docs/eda")
    plots = generate_eda_plots(weekly_sales, eda_dir, group_col=group_col)

    zero_pct = (weekly_sales["units_sold"] == 0).mean() * 100
    spike_count = int(weekly_sales["is_spike"].sum())
    print(f"Saved weekly_sales.parquet: {len(weekly_sales)} rows, "
          f"{weekly_sales[group_col].nunique()} products, "
          f"{weekly_sales['week'].min().date()} to {weekly_sales['week'].max().date()}")
    print(f"Zero-demand weeks: {zero_pct:.1f}% | Flagged spikes: {spike_count}")
    print(f"Saved {len(plots)} EDA plots to: {eda_dir}")
    return weekly_sales


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 2 weekly sales preparation.")
    parser.add_argument("--run", action="store_true", help="Build weekly_sales.parquet and EDA plots.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.run:
        run_data_prep(args.config)
