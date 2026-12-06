"""Phase 8b: Upload CSV reading, auto-column mapping, and data-quality validation."""

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_REVIEWS = 50_000
MAX_PRODUCTS = 500


def _norm_header(name: str) -> str:
    return re.sub(r"[\s_]+", "", str(name).strip().lower())


def read_csv_with_fallback(
    source: Any,
    nrows: int | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Read a CSV from path, bytes, or UploadedFile with UTF-8 -> Latin-1 fallback."""
    warnings: list[str] = []
    errors: list[str] = []

    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    elif hasattr(source, "getvalue"):
        raw_bytes = source.getvalue()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = source.read()

    if len(raw_bytes) > MAX_FILE_BYTES:
        errors.append(
            f"File exceeds the 50 MB limit ({len(raw_bytes) / (1024 * 1024):.1f} MB)."
        )
        return pd.DataFrame(), warnings, errors

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8", nrows=nrows)
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1", nrows=nrows)
        warnings.append("File re-read as Latin-1; check special characters.")

    return df, warnings, errors


def auto_suggest_mapping(
    columns: list[str],
    synonyms: dict[str, list[str]],
) -> dict[str, str | None]:
    """Match uploaded CSV headers against configured synonym lists."""
    norm_to_orig = {_norm_header(c): c for c in columns}
    suggestions: dict[str, str | None] = {}
    used: set[str] = set()

    for field, syn_list in synonyms.items():
        match = None
        for syn in [field] + list(syn_list):
            cand = norm_to_orig.get(_norm_header(syn))
            if cand and cand not in used:
                match = cand
                used.add(cand)
                break
        suggestions[field] = match
    return suggestions


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> pd.DataFrame:
    """Rename user-mapped columns to canonical internal names."""
    rename_map = {
        user_col: internal
        for internal, user_col in mapping.items()
        if user_col and user_col != "Not available" and user_col in df.columns
    }
    keep_cols = list(rename_map.keys())
    return df[keep_cols].rename(columns=rename_map).copy()


def validate_and_clean(
    sales_df: pd.DataFrame,
    reviews_df: pd.DataFrame | None = None,
    stock_df: pd.DataFrame | None = None,
    dayfirst: bool = False,
    negative_policy: str = "drop",
) -> dict[str, Any]:
    """Validate and clean uploaded sales, reviews, and stock DataFrames."""
    warnings: list[str] = []
    errors: list[str] = []
    quality_rows: list[dict[str, Any]] = []

    def _log_quality(file_name: str, check: str, count: int, action: str) -> None:
        if count > 0:
            quality_rows.append(
                {"file": file_name, "issue": check, "rows_affected": int(count), "action": action}
            )

    # 1. Required columns in sales
    df = sales_df.copy()
    for req in ("date", "product_id", "units_sold"):
        if req not in df.columns:
            errors.append(f"Missing column: {req}. Please map it above.")
    if errors:
        return {
            "sales": pd.DataFrame(),
            "reviews": None,
            "stock": None,
            "quality_report": pd.DataFrame(quality_rows),
            "warnings": warnings,
            "errors": errors,
        }

    # Drop missing product_id
    missing_pid = int(df["product_id"].isna().sum())
    if missing_pid > 0:
        _log_quality("sales", "Missing product_id", missing_pid, "Dropped")
        warnings.append(f"{missing_pid} sales rows had missing product_id and were dropped.")
        df = df.dropna(subset=["product_id"])
    df["product_id"] = df["product_id"].astype(str).str.strip()

    # Parse dates
    parsed_dates = pd.to_datetime(df["date"], dayfirst=dayfirst, errors="coerce")
    bad_dates = parsed_dates.isna()
    n_bad_dates = int(bad_dates.sum())
    if n_bad_dates > 0:
        first_bad = int(df.index[bad_dates][0]) + 1
        _log_quality("sales", "Invalid or missing dates", n_bad_dates, "Dropped")
        warnings.append(f"{n_bad_dates} rows have invalid dates (first at row {first_bad}) and were dropped.")
        df = df.loc[~bad_dates].copy()
        parsed_dates = parsed_dates.loc[~bad_dates]
    df["date"] = parsed_dates

    if df.empty:
        errors.append("No valid sales rows remain after date and product_id validation.")
        return {
            "sales": df,
            "reviews": None,
            "stock": None,
            "quality_report": pd.DataFrame(quality_rows),
            "warnings": warnings,
            "errors": errors,
        }

    # Granularity check (monthly data rejection)
    gaps = []
    for _, grp in df.groupby("product_id"):
        u_dates = np.sort(grp["date"].unique())
        if len(u_dates) >= 2:
            diffs = np.diff(u_dates).astype("timedelta64[D]").astype(int)
            positive_diffs = diffs[diffs > 0]
            if len(positive_diffs) > 0:
                gaps.append(float(np.median(positive_diffs)))
    if gaps and float(np.median(gaps)) >= 25.0:
        errors.append("Data looks monthly; this app needs daily or weekly data.")
        return {
            "sales": pd.DataFrame(),
            "reviews": None,
            "stock": None,
            "quality_report": pd.DataFrame(quality_rows),
            "warnings": warnings,
            "errors": errors,
        }

    # Numeric units_sold
    num_units = pd.to_numeric(df["units_sold"], errors="coerce")
    bad_units = num_units.isna()
    n_bad_units = int(bad_units.sum())
    if n_bad_units > 0:
        _log_quality("sales", "Missing or non-numeric units_sold", n_bad_units, "Dropped")
        warnings.append(f"{n_bad_units} rows had missing/non-numeric units_sold and were dropped.")
        df = df.loc[~bad_units].copy()
        num_units = num_units.loc[~bad_units]
    df["units_sold"] = num_units.astype(float)

    # Negative units_sold
    neg_mask = df["units_sold"] < 0
    n_neg = int(neg_mask.sum())
    if n_neg > 0:
        if negative_policy == "drop":
            _log_quality("sales", "Negative units_sold", n_neg, "Dropped")
            warnings.append(f"{n_neg} rows have negative units and were dropped.")
            df = df.loc[~neg_mask].copy()
        else:
            _log_quality("sales", "Negative units_sold", n_neg, "Netted against same week")
            warnings.append(f"{n_neg} rows have negative units (treated as returns netted per week).")

    # Duplicate (date, product_id) rows
    dup_mask = df.duplicated(subset=["date", "product_id"], keep=False)
    n_dups = int(df.duplicated(subset=["date", "product_id"], keep="first").sum())
    if n_dups > 0:
        _log_quality("sales", "Duplicate (date, product_id) rows", n_dups, "Summed units")
        warnings.append(f"{n_dups} duplicate rows were combined by summing units.")
        agg_dict: dict[str, Any] = {"units_sold": "sum"}
        if "price" in df.columns:
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
            agg_dict["price"] = "mean"
        if "category" in df.columns:
            agg_dict["category"] = "first"
        df = df.groupby(["date", "product_id"], as_index=False).agg(agg_dict)

    # Size limit: max 500 products
    n_prods = df["product_id"].nunique()
    if n_prods > MAX_PRODUCTS:
        top_pids = (
            df.groupby("product_id")["units_sold"]
            .sum()
            .sort_values(ascending=False)
            .head(MAX_PRODUCTS)
            .index
        )
        dropped_prods = n_prods - MAX_PRODUCTS
        _log_quality("sales", "Exceeds 500 products limit", dropped_prods, "Kept top 500 by volume")
        warnings.append(f"Uploaded {n_prods} products; kept top {MAX_PRODUCTS} by total units.")
        df = df[df["product_id"].isin(top_pids)].copy()

    # Forward-fill missing price within product
    if "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df = df.sort_values(["product_id", "date"])
        df["price"] = df.groupby("product_id")["price"].ffill().bfill()
        no_price_prods = int(df.groupby("product_id")["price"].apply(lambda s: s.isna().all()).sum())
        if no_price_prods > 0:
            warnings.append(f"{no_price_prods} products have no price values (left missing for XGBoost).")
    else:
        df["price"] = np.nan

    if "category" not in df.columns:
        df["category"] = "unknown"
    else:
        df["category"] = df["category"].fillna("unknown").astype(str)

    sales_pids = set(df["product_id"].unique())

    # 2. Optional Reviews
    clean_rev: pd.DataFrame | None = None
    if reviews_df is not None and not reviews_df.empty:
        rev = reviews_df.copy()
        for req in ("date", "product_id", "review_text"):
            if req not in rev.columns:
                errors.append(f"Reviews file missing column: {req}.")
        if not errors:
            if len(rev) > MAX_REVIEWS:
                _log_quality("reviews", "Exceeds 50,000 reviews limit", len(rev) - MAX_REVIEWS, "Truncated")
                warnings.append("Only the first 50,000 reviews will be scored.")
                rev = rev.head(MAX_REVIEWS).copy()
            rev["date"] = pd.to_datetime(rev["date"], dayfirst=dayfirst, errors="coerce")
            rev["product_id"] = rev["product_id"].astype(str).str.strip()
            rev["review_text"] = rev["review_text"].fillna("").astype(str).str.strip()
            bad_rev = rev["date"].isna() | (rev["review_text"] == "")
            n_bad_rev = int(bad_rev.sum())
            if n_bad_rev > 0:
                _log_quality("reviews", "Empty text or invalid date", n_bad_rev, "Skipped")
                rev = rev.loc[~bad_rev].copy()
            unmatched_rev = int((~rev["product_id"].isin(sales_pids)).sum())
            if unmatched_rev > 0:
                _log_quality("reviews", "Product IDs not in sales", unmatched_rev, "Ignored")
                warnings.append(f"{unmatched_rev} review rows have product_ids with no sales history.")
                rev = rev[rev["product_id"].isin(sales_pids)].copy()
            clean_rev = rev.reset_index(drop=True)

    # 3. Optional Stock
    clean_stock: pd.DataFrame | None = None
    if stock_df is not None and not stock_df.empty:
        stk = stock_df.copy()
        for req in ("date", "product_id", "stock_units"):
            if req not in stk.columns:
                errors.append(f"Stock file missing column: {req}.")
        if not errors:
            stk["date"] = pd.to_datetime(stk["date"], dayfirst=dayfirst, errors="coerce")
            stk["product_id"] = stk["product_id"].astype(str).str.strip()
            stk["stock_units"] = pd.to_numeric(stk["stock_units"], errors="coerce")
            bad_stk = stk["date"].isna() | stk["stock_units"].isna() | (stk["stock_units"] < 0)
            if int(bad_stk.sum()) > 0:
                _log_quality("stock", "Invalid date or stock_units", int(bad_stk.sum()), "Dropped")
                stk = stk.loc[~bad_stk].copy()
            unmatched_stk = int((~stk["product_id"].isin(sales_pids)).sum())
            if unmatched_stk > 0:
                _log_quality("stock", "Product IDs not in sales", unmatched_stk, "Ignored")
                warnings.append(f"{unmatched_stk} stock rows have product_ids with no sales history.")
                stk = stk[stk["product_id"].isin(sales_pids)].copy()
            # Keep latest stock row per product
            clean_stock = (
                stk.sort_values("date")
                .groupby("product_id", as_index=False)
                .tail(1)
                .reset_index(drop=True)
            )

    return {
        "sales": df.reset_index(drop=True),
        "reviews": clean_rev,
        "stock": clean_stock,
        "quality_report": pd.DataFrame(quality_rows),
        "warnings": warnings,
        "errors": errors,
    }
