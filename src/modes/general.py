"""Mode A (General Retail / Olist) data acquisition, understanding, and mode interface."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import load_config, resolve_path

OLIST_KAGGLE_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"

REQUIRED_FILES: dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
}

OPTIONAL_FILES: dict[str, str] = {
    "category_translation": "product_category_name_translation.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}

DATE_COLUMNS: dict[str, list[str]] = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}

EXCLUDED_ORDER_STATUSES = {"canceled", "unavailable"}


def check_raw_files(raw_dir: Path) -> tuple[list[str], list[str]]:
    """Return (missing_required, missing_optional) filenames in raw_dir."""
    missing_req = [
        fname for fname in REQUIRED_FILES.values() if not (raw_dir / fname).exists()
    ]
    missing_opt = [
        fname for fname in OPTIONAL_FILES.values() if not (raw_dir / fname).exists()
    ]
    return missing_req, missing_opt


def load_data(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load all available Olist CSV tables from the configured raw_dir."""
    raw_dir = resolve_path(config["general"]["raw_dir"])
    missing_req, _ = check_raw_files(raw_dir)
    if missing_req:
        missing_list = "\n  - ".join(missing_req)
        raise FileNotFoundError(
            f"Missing required Olist dataset file(s) in '{raw_dir}':\n"
            f"  - {missing_list}\n\n"
            f"Download the Olist Brazilian E-Commerce dataset from:\n"
            f"  {OLIST_KAGGLE_URL}\n"
            f"and extract all CSV files into:\n"
            f"  {raw_dir}"
        )

    tables: dict[str, pd.DataFrame] = {}
    for name, fname in {**REQUIRED_FILES, **OPTIONAL_FILES}.items():
        fpath = raw_dir / fname
        if fpath.exists():
            parse_dates = [c for c in DATE_COLUMNS.get(name, [])]
            tables[name] = pd.read_csv(fpath, parse_dates=parse_dates or False)

    return tables


def summarize_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute row counts, missing values, duplicates, and date ranges per table."""
    rows = []
    for name, df in tables.items():
        min_date, max_date = None, None
        date_cols = [c for c in DATE_COLUMNS.get(name, []) if c in df.columns]
        if date_cols:
            primary_col = date_cols[0]
            valid_dates = pd.to_datetime(df[primary_col], errors="coerce").dropna()
            if not valid_dates.empty:
                min_date = valid_dates.min().strftime("%Y-%m-%d")
                max_date = valid_dates.max().strftime("%Y-%m-%d")

        rows.append(
            {
                "table": name,
                "rows": len(df),
                "columns": df.shape[1],
                "missing_cells": int(df.isna().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
                "date_min": min_date,
                "date_max": max_date,
            }
        )
    return pd.DataFrame(rows)


def select_products(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Filter delivered orders and select products meeting history & volume thresholds."""
    sel_cfg = config["general"]["product_selection"]
    level = sel_cfg["level"]
    min_weeks = int(sel_cfg["min_active_weeks"])
    min_sales = int(sel_cfg["min_total_sales"])
    top_n = int(sel_cfg["top_n_products"])

    # Exclude cancelled and undelivered orders from demand
    delivered = orders.loc[orders["order_status"] == "delivered", ["order_id", "order_purchase_timestamp"]].copy()
    delivered["order_purchase_timestamp"] = pd.to_datetime(delivered["order_purchase_timestamp"])
    delivered["week"] = delivered["order_purchase_timestamp"].dt.to_period("W-MON").dt.start_time

    merged = order_items[["order_id", "product_id", "price"]].merge(
        delivered, on="order_id", how="inner"
    )
    if level == "product_category_name":
        merged = merged.merge(
            products[["product_id", "product_category_name"]], on="product_id", how="left"
        )
        merged["product_category_name"] = merged["product_category_name"].fillna("unknown")

    group_col = level
    stats = (
        merged.groupby(group_col, as_index=False)
        .agg(
            total_sales=("order_id", "count"),
            active_weeks=("week", "nunique"),
            first_sale=("week", "min"),
            last_sale=("week", "max"),
            avg_price=("price", "mean"),
        )
    )

    filtered = stats[
        (stats["active_weeks"] >= min_weeks) & (stats["total_sales"] >= min_sales)
    ].sort_values("total_sales", ascending=False)

    if top_n > 0:
        filtered = filtered.head(top_n)

    return filtered.reset_index(drop=True)


def build_extra_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Mode A has no extra mode-specific features beyond the shared feature set."""
    return df


RISK_CLASSES: list[str] = [
    "Healthy",
    "Understock Risk",
    "Overstock Risk",
    "Obsolescence Risk",
]


def make_labels(df: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """Create future-based inventory risk labels from actual future sales and simulated stock.

    Evaluation order: Obsolescence -> Understock -> Overstock -> Healthy.
    Rows whose 8-week outcome window (t+1..t+8) is incomplete return NaN.
    Sentiment is NEVER used in label creation.
    """
    gen_cfg = config["general"]
    rules = gen_cfg["label_rules"]
    lead_time = int(rules["understock_lead_time_weeks"])
    overstock_mult = float(rules["overstock_multiplier"])
    overstock_h = int(rules["overstock_horizon_weeks"])
    obs_cfg = rules["obsolescence"]
    peak_ratio = float(obs_cfg["peak_ratio"])
    w1, w2 = int(obs_cfg["outcome_windows_weeks"][0]), int(obs_cfg["outcome_windows_weeks"][1])
    min_peak = float(obs_cfg["min_peak_units_4w"])
    total_outcome_weeks = w1 + w2

    group_col = gen_cfg["product_selection"]["level"]
    work = df[[group_col, "week", "units_sold", "simulated_stock", "peak_4w_sales"]].copy()
    work = work.sort_values([group_col, "week"])

    grp = work.groupby(group_col)["units_sold"]
    future_cols = {k: grp.shift(-k) for k in range(1, total_outcome_weeks + 1)}

    # Sum future actual sales over required windows; NaN if any week in window is missing
    lead_sales = sum(future_cols[k] for k in range(1, lead_time + 1))
    next_4w_sales = sum(future_cols[k] for k in range(1, overstock_h + 1))
    win1_sales = sum(future_cols[k] for k in range(1, w1 + 1))
    win2_sales = sum(future_cols[k] for k in range(w1 + 1, w1 + w2 + 1))

    valid_mask = win1_sales.notna() & win2_sales.notna() & lead_sales.notna() & next_4w_sales.notna()

    stock = work["simulated_stock"]
    peak = work["peak_4w_sales"]

    is_obsolete = (
        (stock > 0)
        & (peak >= min_peak)
        & (win1_sales < peak_ratio * peak)
        & (win2_sales < peak_ratio * peak)
    )
    is_understock = stock < lead_sales
    is_overstock = ((stock > overstock_mult * next_4w_sales) | ((next_4w_sales == 0) & (stock > 0)))

    labels = pd.Series(index=work.index, dtype="object")
    labels.loc[valid_mask] = "Healthy"
    labels.loc[valid_mask & is_overstock] = "Overstock Risk"
    labels.loc[valid_mask & is_understock] = "Understock Risk"
    labels.loc[valid_mask & is_obsolete] = "Obsolescence Risk"

    return labels.reindex(df.index)


def get_metrics(config: dict[str, Any]) -> dict[str, list[str]]:
    """Return evaluation metric names for Mode A."""
    return {
        "forecast": ["mae", "rmse", "wape"],
        "classification": ["macro_f1", "precision_per_class", "recall_per_class"],
    }


def run_inspection(config_path: str | None = None, save_selected: bool = True) -> None:
    """Load Olist tables, print data understanding summary, and save selected products."""
    config = load_config(config_path)
    tables = load_data(config)

    print("=== Olist Table Summary ===")
    summary = summarize_tables(tables)
    print(summary.to_string(index=False))

    print("\n=== Order Status Breakdown ===")
    status_counts = tables["orders"]["order_status"].value_counts()
    print(status_counts.to_string())

    selected = select_products(
        tables["orders"], tables["order_items"], tables["products"], config
    )
    sel_cfg = config["general"]["product_selection"]
    print(
        f"\n=== Selected Products (level={sel_cfg['level']}, "
        f"min_weeks>={sel_cfg['min_active_weeks']}, "
        f"min_sales>={sel_cfg['min_total_sales']}, top_n={sel_cfg['top_n_products']}) ==="
    )
    print(f"Selected count: {len(selected)}")
    if not selected.empty:
        print(selected.head(10).to_string(index=False))

    if save_selected:
        out_dir = resolve_path(config["general"]["processed_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "selected_products.parquet"
        selected.to_parquet(out_path, index=False)
        print(f"\nSaved selected products to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect Olist dataset (Phase 1).")
    parser.add_argument("--inspect", action="store_true", help="Run Phase 1 inspection.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.inspect:
        run_inspection(args.config)
