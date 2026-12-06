"""Time-series baselines, XGBoost per-horizon forecaster, ablation, and evaluation (Phases 4 & 5)."""

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.features import get_feature_columns
from src.utils import load_config, resolve_path


def make_time_splits(
    weeks: pd.Series,
    gap_weeks: int = 8,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Split sorted unique weeks into train, val, and test with an exact gap_weeks buffer."""
    unique_weeks = np.sort(pd.to_datetime(weeks).unique())
    n_total = len(unique_weeks)
    usable = n_total - 2 * gap_weeks
    if usable < 6:
        raise ValueError(
            f"Not enough unique weeks ({n_total}) for two {gap_weeks}-week gaps."
        )

    n_train = max(1, int(round(usable * train_frac)))
    n_val = max(1, int(round(usable * val_frac)))

    train_start, train_end = 0, n_train - 1
    val_start = train_end + 1 + gap_weeks
    val_end = min(n_total - gap_weeks - 2, val_start + n_val - 1)
    test_start = val_end + 1 + gap_weeks
    test_end = n_total - 1

    return {
        "train": (pd.Timestamp(unique_weeks[train_start]), pd.Timestamp(unique_weeks[train_end])),
        "val": (pd.Timestamp(unique_weeks[val_start]), pd.Timestamp(unique_weeks[val_end])),
        "test": (pd.Timestamp(unique_weeks[test_start]), pd.Timestamp(unique_weeks[test_end])),
    }


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and WAPE (Weighted Absolute Percentage Error)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_t - y_p
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(y_t)))
    wape = float(np.sum(np.abs(err)) / denom) if denom > 0 else 0.0
    return {"mae": mae, "rmse": rmse, "wape": wape}


def _holt_winters_predict(history: np.ndarray, horizon: int, fallback: float) -> float:
    """Fit damped-trend ExponentialSmoothing on past-only history and forecast h steps."""
    if len(history) < 8 or np.all(history == history[0]):
        return float(fallback)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(
                history,
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="heuristic",
            ).fit(optimized=True)
            pred = float(fit.forecast(horizon)[-1])
            return max(0.0, pred) if np.isfinite(pred) else float(fallback)
    except Exception:
        return float(fallback)


def evaluate_baselines(
    features_df: pd.DataFrame,
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    group_col: str = "product_id",
    horizon_weeks: int = 4,
    eval_split: str = "test",
) -> pd.DataFrame:
    """Evaluate Naive, Seasonal Naive, 4w Moving Avg, and Holt-Winters per horizon."""
    start_w, end_w = splits[eval_split]
    df = features_df.sort_values([group_col, "week"]).reset_index(drop=True)

    grp = df.groupby(group_col)["sales_t"]
    for h in range(1, horizon_weeks + 1):
        shift_k = 52 - h
        df[f"_snaive_h{h}"] = grp.shift(shift_k).fillna(df["sales_t"])

    eval_mask = (df["week"] >= start_w) & (df["week"] <= end_w)
    hw_preds: dict[int, list[float]] = {h: [] for h in range(1, horizon_weeks + 1)}
    eval_indices = df.index[eval_mask].tolist()

    prod_histories = {
        key: sub[["week", "sales_t"]].reset_index(drop=True)
        for key, sub in df.groupby(group_col)
    }

    for idx in eval_indices:
        row = df.loc[idx]
        hist_df = prod_histories[row[group_col]]
        past = hist_df.loc[hist_df["week"] <= row["week"], "sales_t"].to_numpy(dtype=float)
        fallback = float(row["roll_mean_4w"])
        for h in range(1, horizon_weeks + 1):
            hw_preds[h].append(_holt_winters_predict(past, h, fallback))

    eval_df = df.loc[eval_mask].copy()
    for h in range(1, horizon_weeks + 1):
        eval_df[f"_hw_h{h}"] = hw_preds[h]

    results = []
    for h in range(1, horizon_weeks + 1):
        target_col = f"target_h{h}"
        valid = eval_df.dropna(subset=[target_col])
        y_true = valid[target_col].to_numpy(dtype=float)

        baselines = {
            "naive": valid["sales_t"].to_numpy(dtype=float),
            "seasonal_naive": valid[f"_snaive_h{h}"].to_numpy(dtype=float),
            "moving_avg_4w": valid["roll_mean_4w"].to_numpy(dtype=float),
            "holt_winters": valid[f"_hw_h{h}"].to_numpy(dtype=float),
        }

        for model_name, y_pred in baselines.items():
            metrics = compute_forecast_metrics(y_true, y_pred)
            results.append(
                {
                    "split": eval_split,
                    "horizon": h,
                    "model": model_name,
                    "n_samples": len(valid),
                    **metrics,
                }
            )

    return pd.DataFrame(results)


def _prepare_X(
    df: pd.DataFrame,
    feature_cols: list[str],
    category_levels: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build feature matrix with consistent categorical dtype for 'category'."""
    X = df[feature_cols].copy()
    if "category" in df.columns:
        cats = category_levels or sorted(
            set(df["category"].astype(str).unique().tolist()) | {"unknown"}
        )
        if "unknown" not in cats:
            cats = cats + ["unknown"]
        cat_vals = df["category"].astype(str).where(df["category"].astype(str).isin(cats), "unknown")
        X["category"] = pd.Categorical(cat_vals, categories=cats)
        return X, cats
    return X, []


def _tune_xgb_horizon(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    category_levels: list[str],
    gap_weeks: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Lightly tune shallow XGBRegressor hyperparameters using TimeSeriesSplit with gap."""
    from xgboost import XGBRegressor

    unique_weeks = np.sort(train_df["week"].unique())
    n_splits = min(3, max(2, (len(unique_weeks) - gap_weeks) // 8))
    if len(unique_weeks) <= gap_weeks + 6:
        return {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 5, "use_log1p": True}

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap_weeks)
    candidates = [
        {"max_depth": 2, "learning_rate": 0.03, "min_child_weight": 10, "objective": "reg:absoluteerror", "use_log1p": False},
        {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 10, "objective": "reg:absoluteerror", "use_log1p": False},
        {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5, "objective": "count:poisson", "use_log1p": False},
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 10, "objective": "count:poisson", "use_log1p": False},
    ]

    best_cfg = candidates[0]
    best_wape = float("inf")

    for cfg in candidates:
        fold_wapes = []
        for tr_idx, va_idx in tscv.split(unique_weeks):
            tr_weeks = set(unique_weeks[tr_idx])
            va_weeks = set(unique_weeks[va_idx])
            tr_sub = train_df[train_df["week"].isin(tr_weeks)]
            va_sub = train_df[train_df["week"].isin(va_weeks)]
            if tr_sub.empty or va_sub.empty:
                continue

            X_tr, _ = _prepare_X(tr_sub, feature_cols, category_levels)
            X_va, _ = _prepare_X(va_sub, feature_cols, category_levels)
            y_tr_raw = tr_sub[target_col].to_numpy(dtype=float)
            y_va_raw = va_sub[target_col].to_numpy(dtype=float)

            y_tr = np.log1p(y_tr_raw) if cfg["use_log1p"] else y_tr_raw
            model = XGBRegressor(
                n_estimators=250,
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                min_child_weight=cfg["min_child_weight"],
                objective=cfg["objective"],
                reg_alpha=1.0,
                reg_lambda=5.0,
                subsample=0.8,
                colsample_bytree=0.8,
                enable_categorical=True,
                random_state=seed,
                n_jobs=4,
            )
            model.fit(X_tr, y_tr, verbose=False)
            pred = model.predict(X_va)
            if cfg["use_log1p"]:
                pred = np.expm1(pred)
            pred = np.clip(pred, 0.0, None)
            fold_wapes.append(compute_forecast_metrics(y_va_raw, pred)["wape"])

        if fold_wapes and float(np.mean(fold_wapes)) < best_wape:
            best_wape = float(np.mean(fold_wapes))
            best_cfg = cfg

    return best_cfg


def train_per_horizon_xgb(
    features_df: pd.DataFrame,
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    horizon_weeks: int = 4,
    include_sentiment: bool = True,
    gap_weeks: int = 8,
    seed: int = 42,
    tune: bool = True,
) -> tuple[dict[int, dict[str, Any]], pd.DataFrame]:
    """Train one XGBRegressor per horizon with early stopping and return models + scores."""
    from xgboost import XGBRegressor

    feature_cols = get_feature_columns(include_sentiment=include_sentiment)
    tr_s, tr_e = splits["train"]
    va_s, va_e = splits["val"]
    te_s, te_e = splits["test"]

    train_base = features_df[(features_df["week"] >= tr_s) & (features_df["week"] <= tr_e)]
    val_base = features_df[(features_df["week"] >= va_s) & (features_df["week"] <= va_e)]
    test_base = features_df[(features_df["week"] >= te_s) & (features_df["week"] <= te_e)]

    category_levels = (
        sorted(train_base["category"].astype(str).unique().tolist())
        if "category" in train_base.columns
        else []
    )

    models: dict[int, dict[str, Any]] = {}
    score_rows: list[dict[str, Any]] = []
    model_label = "xgb_with_sentiment" if include_sentiment else "xgb_no_sentiment"

    for h in range(1, horizon_weeks + 1):
        target_col = f"target_h{h}"
        tr_df = train_base.dropna(subset=[target_col])
        va_df = val_base.dropna(subset=[target_col])
        te_df = test_base.dropna(subset=[target_col])

        if tune:
            best_cfg = _tune_xgb_horizon(
                tr_df, feature_cols, target_col, category_levels, gap_weeks=gap_weeks, seed=seed
            )
        else:
            best_cfg = {
                "max_depth": 3,
                "learning_rate": 0.03,
                "min_child_weight": 10,
                "objective": "reg:absoluteerror",
                "use_log1p": False,
            }

        X_tr, _ = _prepare_X(tr_df, feature_cols, category_levels)
        X_va, _ = _prepare_X(va_df, feature_cols, category_levels)
        X_te, _ = _prepare_X(te_df, feature_cols, category_levels)

        y_tr_raw = tr_df[target_col].to_numpy(dtype=float)
        y_va_raw = va_df[target_col].to_numpy(dtype=float)
        y_te_raw = te_df[target_col].to_numpy(dtype=float)

        use_log1p = best_cfg["use_log1p"]
        y_tr = np.log1p(y_tr_raw) if use_log1p else y_tr_raw
        y_va = np.log1p(y_va_raw) if use_log1p else y_va_raw

        model = XGBRegressor(
            n_estimators=500,
            max_depth=best_cfg["max_depth"],
            learning_rate=best_cfg["learning_rate"],
            min_child_weight=best_cfg["min_child_weight"],
            objective=best_cfg.get("objective", "reg:absoluteerror"),
            reg_alpha=1.0,
            reg_lambda=5.0,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=30,
            enable_categorical=True,
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        models[h] = {
            "model": model,
            "use_log1p": use_log1p,
            "params": best_cfg,
            "feature_cols": list(X_tr.columns),
            "category_levels": category_levels,
        }

        for split_name, X_s, y_raw in [
            ("train", X_tr, y_tr_raw),
            ("val", X_va, y_va_raw),
            ("test", X_te, y_te_raw),
        ]:
            pred = model.predict(X_s)
            if use_log1p:
                pred = np.expm1(pred)
            pred = np.clip(pred, 0.0, None)
            metrics = compute_forecast_metrics(y_raw, pred)
            score_rows.append(
                {
                    "split": split_name,
                    "horizon": h,
                    "model": model_label,
                    "n_samples": len(y_raw),
                    **metrics,
                }
            )

    return models, pd.DataFrame(score_rows)


def plot_error_by_horizon(
    comparison_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot test WAPE against forecast horizon for XGBoost (with/without sentiment) and best baseline."""
    test_df = comparison_df[comparison_df["split"] == "test"].copy()
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for model_name, label, style in [
        ("moving_avg_4w", "Baseline: 4w Moving Avg", "--o"),
        ("naive", "Baseline: Naive", ":s"),
        ("xgb_no_sentiment", "XGBoost (No Sentiment)", "-.^"),
        ("xgb_with_sentiment", "XGBoost (With Sentiment)", "-o"),
    ]:
        sub = test_df[test_df["model"] == model_name].sort_values("horizon")
        if not sub.empty:
            ax.plot(sub["horizon"], sub["wape"] * 100, style, linewidth=2, label=label)

    ax.set_title("Test Forecast WAPE by Horizon (+1 to +4 Weeks)")
    ax.set_xlabel("Forecast Horizon (Weeks Ahead)")
    ax.set_ylabel("WAPE (%)")
    ax.set_xticks(sorted(test_df["horizon"].unique()))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_forecast_report(
    all_scores: pd.DataFrame,
    ablation_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Write Phase 5 forecast & ablation results markdown report."""
    test_df = all_scores[all_scores["split"] == "test"].copy()
    lines = [
        "# Phase 5: XGBoost Demand Forecasting & Sentiment Ablation",
        "",
        "## Test Set Comparison (XGBoost vs. Best Baselines)",
        "",
        "| Horizon | Model | MAE | RMSE | WAPE |",
        "|---:|---|---:|---:|---:|",
    ]
    for _, r in test_df.sort_values(["horizon", "wape"]).iterrows():
        lines.append(
            f"| +{int(r['horizon'])}w | {r['model']} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape']:.3%} |"
        )

    lines.extend(
        [
            "",
            "## Sentiment Ablation Summary (Test Split)",
            "",
            "| Horizon | WAPE (No Sentiment) | WAPE (With Sentiment) | Delta WAPE (pp) |",
            "|---:|---:|---:|---:|",
        ]
    )
    for _, r in ablation_df.iterrows():
        lines.append(
            f"| +{int(r['horizon'])}w | {r['wape_no_sentiment']:.3%} | "
            f"{r['wape_with_sentiment']:.3%} | {r['delta_wape_pp']:+.2f} pp |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_baselines(config_path: str | None = None) -> pd.DataFrame:
    """Evaluate all Phase 4 baselines on val and test splits and save results."""
    config = load_config(config_path)
    mode = config["product_type"]
    mode_cfg = config[mode]
    processed_dir = resolve_path(mode_cfg["processed_dir"])
    group_col = mode_cfg["product_selection"]["level"]
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    gap_weeks = int(config["split"]["gap_weeks"])

    features_path = processed_dir / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"Missing {features_path}. Run `python -m src.features --run` first."
        )
    features_df = pd.read_parquet(features_path)

    splits = make_time_splits(features_df["week"], gap_weeks=gap_weeks)
    val_scores = evaluate_baselines(
        features_df, splits, group_col=group_col, horizon_weeks=horizon_weeks, eval_split="val"
    )
    test_scores = evaluate_baselines(
        features_df, splits, group_col=group_col, horizon_weeks=horizon_weeks, eval_split="test"
    )
    all_scores = pd.concat([val_scores, test_scores], ignore_index=True)

    csv_path = processed_dir / "baseline_scores.csv"
    all_scores.to_csv(csv_path, index=False)

    md_path = resolve_path("docs/baseline_scores.md")
    lines = [
        "# Phase 4: Time-Series Baseline Scores",
        "",
        f"- **Train:** `{splits['train'][0].date()}` to `{splits['train'][1].date()}`",
        f"- **Val:** `{splits['val'][0].date()}` to `{splits['val'][1].date()}`",
        f"- **Test:** `{splits['test'][0].date()}` to `{splits['test'][1].date()}`",
        "",
        "| Split | Horizon | Model | Samples | MAE | RMSE | WAPE |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in all_scores.iterrows():
        lines.append(
            f"| {r['split']} | +{int(r['horizon'])}w | {r['model']} | {int(r['n_samples'])} "
            f"| {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape']:.3%} |"
        )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("=== Test Split Baseline Scores ===")
    print(test_scores.to_string(index=False))
    return all_scores


def run_forecast_training(config_path: str | None = None) -> pd.DataFrame:
    """Train Phase 5 per-horizon XGBoost forecasters, run ablation, and save models & reports."""
    config = load_config(config_path)
    mode = config["product_type"]
    mode_cfg = config[mode]
    processed_dir = resolve_path(mode_cfg["processed_dir"])
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    gap_weeks = int(config["split"]["gap_weeks"])
    seed = int(config["simulation"]["seeds"][0])

    features_path = processed_dir / "features.parquet"
    features_df = pd.read_parquet(features_path)
    splits = make_time_splits(features_df["week"], gap_weeks=gap_weeks)

    # Train without sentiment & with sentiment (ablation)
    models_no_sent, scores_no_sent = train_per_horizon_xgb(
        features_df, splits, horizon_weeks=horizon_weeks, include_sentiment=False, gap_weeks=gap_weeks, seed=seed
    )
    models_with_sent, scores_with_sent = train_per_horizon_xgb(
        features_df, splits, horizon_weeks=horizon_weeks, include_sentiment=True, gap_weeks=gap_weeks, seed=seed
    )

    # Compute training weekly-units percentiles for Phase 8b scale routing
    tr_s, tr_e = splits["train"]
    train_units = features_df.loc[
        (features_df["week"] >= tr_s) & (features_df["week"] <= tr_e), "units_sold"
    ].to_numpy(dtype=float)
    scale_stats = {
        "train_scale_p05": float(np.percentile(train_units, 5)),
        "train_scale_p50": float(np.percentile(train_units, 50)),
        "train_scale_p95": float(np.percentile(train_units, 95)),
    }

    # Save trained models (with sentiment and without sentiment)
    models_dir = resolve_path(f"models/{mode}")
    models_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    meta_no_sent: dict[str, Any] = {}
    for h, bundle in models_with_sent.items():
        model_path = models_dir / f"xgb_forecast_h{h}.json"
        bundle["model"].save_model(model_path)
        meta[str(h)] = {
            "use_log1p": bundle["use_log1p"],
            "params": bundle["params"],
            "feature_cols": bundle["feature_cols"],
            "category_levels": bundle["category_levels"],
            **scale_stats,
        }
    for h, bundle in models_no_sent.items():
        model_path = models_dir / f"xgb_forecast_no_sent_h{h}.json"
        bundle["model"].save_model(model_path)
        meta_no_sent[str(h)] = {
            "use_log1p": bundle["use_log1p"],
            "params": bundle["params"],
            "feature_cols": bundle["feature_cols"],
            "category_levels": bundle["category_levels"],
            **scale_stats,
        }
    (models_dir / "forecast_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (models_dir / "forecast_no_sent_meta.json").write_text(
        json.dumps(meta_no_sent, indent=2), encoding="utf-8"
    )

    # Combine with baselines if available
    baseline_path = processed_dir / "baseline_scores.csv"
    parts = [scores_no_sent, scores_with_sent]
    if baseline_path.exists():
        parts.append(pd.read_csv(baseline_path))
    all_scores = pd.concat(parts, ignore_index=True)
    all_scores.to_csv(processed_dir / "forecast_scores.csv", index=False)

    # Build ablation table on test split
    t_no = scores_no_sent[scores_no_sent["split"] == "test"].set_index("horizon")
    t_yes = scores_with_sent[scores_with_sent["split"] == "test"].set_index("horizon")
    ablation = pd.DataFrame(
        {
            "horizon": t_yes.index,
            "wape_no_sentiment": t_no["wape"].values,
            "wape_with_sentiment": t_yes["wape"].values,
            "delta_wape_pp": (t_yes["wape"].values - t_no["wape"].values) * 100.0,
            "mae_no_sentiment": t_no["mae"].values,
            "mae_with_sentiment": t_yes["mae"].values,
        }
    )
    ablation.to_csv(processed_dir / "forecast_ablation.csv", index=False)

    plot_error_by_horizon(all_scores, resolve_path("docs/eda/forecast_error_by_horizon.png"))
    write_forecast_report(all_scores, ablation, resolve_path("docs/forecast_results.md"))

    print("=== Test Split XGBoost vs Baselines ===")
    print(all_scores[all_scores["split"] == "test"].sort_values(["horizon", "wape"]).to_string(index=False))
    print("\n=== Sentiment Ablation (Test Split) ===")
    print(ablation.to_string(index=False))
    return all_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 baselines or Phase 5 XGBoost forecasting.")
    parser.add_argument("--baselines", action="store_true", help="Evaluate Phase 4 baselines.")
    parser.add_argument("--train", action="store_true", help="Train Phase 5 XGBoost forecasters and ablation.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.baselines:
        run_baselines(args.config)
    if args.train:
        run_forecast_training(args.config)
