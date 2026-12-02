"""Time-series baselines, time-based splitting with gap, and forecast evaluation (Phase 4)."""

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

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

    # Precompute Seasonal Naive lag (D(t + h - 52)) per product
    grp = df.groupby(group_col)["sales_t"]
    for h in range(1, horizon_weeks + 1):
        shift_k = 52 - h
        df[f"_snaive_h{h}"] = grp.shift(shift_k).fillna(df["sales_t"])

    # Precompute Holt-Winters forecasts only on rows in eval_split with valid targets
    eval_mask = (df["week"] >= start_w) & (df["week"] <= end_w)
    hw_preds: dict[int, list[float]] = {h: [] for h in range(1, horizon_weeks + 1)}
    eval_indices = df.index[eval_mask].tolist()

    # Group history once per product for fast lookup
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


def write_baseline_report(
    scores_df: pd.DataFrame,
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    out_path: Path,
) -> None:
    """Save a markdown summary of time splits and baseline error scores."""
    lines = [
        "# Phase 4: Time-Series Baseline Scores",
        "",
        "## Time-Based Splits (8-Week Gap Enforced)",
        "",
        f"- **Train:** `{splits['train'][0].date()}` to `{splits['train'][1].date()}`",
        f"- **Val:** `{splits['val'][0].date()}` to `{splits['val'][1].date()}`",
        f"- **Test:** `{splits['test'][0].date()}` to `{splits['test'][1].date()}`",
        "",
        "## Baseline Error Scores by Horizon",
        "",
        "| Split | Horizon | Model | Samples | MAE | RMSE | WAPE |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in scores_df.iterrows():
        lines.append(
            f"| {r['split']} | +{int(r['horizon'])}w | {r['model']} | {int(r['n_samples'])} "
            f"| {r['mae']:.3f} | {r['rmse']:.3f} | {r['wape']:.3%} |"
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
    write_baseline_report(all_scores, splits, md_path)

    print("=== Test Split Baseline Scores ===")
    print(test_scores.to_string(index=False))
    print(f"\nSaved baseline scores to: {csv_path} and {md_path}")
    return all_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 baseline evaluation.")
    parser.add_argument("--baselines", action="store_true", help="Evaluate time-series baselines.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.baselines:
        run_baselines(args.config)
