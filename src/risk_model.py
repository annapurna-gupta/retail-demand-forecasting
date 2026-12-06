"""Inventory stock simulation, expanding-window forecasts, and risk classification (Phase 6)."""

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_sample_weight

from src.features import BASE_NUMERIC_FEATURES, SENTIMENT_FEATURES, get_feature_columns
from src.forecast import _prepare_X, make_time_splits
from src.modes.general import RISK_CLASSES
from src.utils import load_config, resolve_path


def simulate_stock(
    df: pd.DataFrame,
    seed: int,
    multiplier_range: tuple[float, float] = (1.0, 24.0),
    group_col: str = "product_id",
) -> pd.Series:
    """Simulate stock S at week t from past-only roll_mean_4w and a random seed.

    Never reads reviews, ratings, sentiment, labels, or any sales after week t.
    """
    rng = np.random.default_rng(seed)
    low, high = float(multiplier_range[0]), float(multiplier_range[1])
    log_low, log_high = np.log(low), np.log(high)

    products = sorted(df[group_col].unique().tolist())
    prod_mult = {
        p: float(np.exp(rng.uniform(log_low, log_high))) for p in products
    }

    mult_series = df[group_col].map(prod_mult).to_numpy(dtype=float)
    noise = np.clip(rng.normal(loc=1.0, scale=0.08, size=len(df)), 0.75, 1.25)
    base_rate = df["roll_mean_4w"].to_numpy(dtype=float)
    stock = np.clip(base_rate * mult_series * noise, 0.0, None)
    return pd.Series(stock, index=df.index, name="simulated_stock")


def generate_expanding_forecasts(
    features_df: pd.DataFrame,
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    horizon_weeks: int = 4,
    seed: int = 42,
    n_train_blocks: int = 4,
) -> pd.DataFrame:
    """Produce past-only expanding-window forecasts for weeks t+1..t+horizon_weeks."""
    from xgboost import XGBRegressor

    df = features_df.sort_values(["week"]).copy()
    feature_cols = get_feature_columns(include_sentiment=True)
    category_levels = (
        sorted(df["category"].astype(str).unique().tolist())
        if "category" in df.columns
        else []
    )

    tr_s, tr_e = splits["train"]
    va_s, va_e = splits["val"]

    train_weeks = np.sort(df.loc[(df["week"] >= tr_s) & (df["week"] <= tr_e), "week"].unique())
    block_edges = np.array_split(train_weeks, n_train_blocks)

    out = features_df.copy()
    for h in range(1, horizon_weeks + 1):
        out[f"forecast_h{h}"] = out["roll_mean_4w"].astype(float)

    def _fit_predict(tr_sub: pd.DataFrame, pred_mask: pd.Series, h: int) -> None:
        target_col = f"target_h{h}"
        tr_clean = tr_sub.dropna(subset=[target_col])
        if len(tr_clean) < 30 or not pred_mask.any():
            return
        X_tr, _ = _prepare_X(tr_clean, feature_cols, category_levels)
        y_tr = tr_clean[target_col].to_numpy(dtype=float)
        X_pr, _ = _prepare_X(out.loc[pred_mask], feature_cols, category_levels)

        model = XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=10,
            objective="reg:absoluteerror",
            reg_alpha=1.0,
            reg_lambda=5.0,
            subsample=0.8,
            colsample_bytree=0.8,
            enable_categorical=True,
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X_tr, y_tr, verbose=False)
        preds = np.clip(model.predict(X_pr), 0.0, None)
        out.loc[pred_mask, f"forecast_h{h}"] = preds

    # Expanding-window blocks inside train (block 0 keeps roll_mean_4w fallback)
    for b_idx in range(1, len(block_edges)):
        block_weeks = set(block_edges[b_idx])
        block_start = pd.Timestamp(min(block_weeks))
        cutoff = block_start - pd.Timedelta(weeks=horizon_weeks)
        tr_sub = out[out["week"] <= cutoff]
        pred_mask = out["week"].isin(block_weeks)
        for h in range(1, horizon_weeks + 1):
            _fit_predict(tr_sub, pred_mask, h)

    # Predict val (and train->val gap) using forecaster trained strictly on train
    val_and_gap1_mask = (out["week"] > tr_e) & (out["week"] <= va_e)
    tr_only = out[out["week"] <= tr_e]
    for h in range(1, horizon_weeks + 1):
        _fit_predict(tr_only, val_and_gap1_mask, h)

    # Predict test (and val->test gap) using forecaster trained on train + val
    test_and_gap2_mask = out["week"] > va_e
    tr_val = out[out["week"] <= va_e]
    for h in range(1, horizon_weeks + 1):
        _fit_predict(tr_val, test_and_gap2_mask, h)

    return out


def add_inventory_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Compute backward-looking cover and forecast-based cover features at date t."""
    mode = config["product_type"]
    mode_cfg = config[mode]
    lead_time = int(mode_cfg["lead_time_weeks"])
    horizon_weeks = int(mode_cfg["horizon_weeks"])

    out = df.copy()
    out["backward_cover_weeks"] = np.where(
        out["roll_mean_4w"] > 0,
        out["simulated_stock"] / out["roll_mean_4w"],
        0.0,
    )
    out["forecast_lead_sum"] = sum(out[f"forecast_h{h}"] for h in range(1, lead_time + 1))
    out["forecast_4w_sum"] = sum(out[f"forecast_h{h}"] for h in range(1, horizon_weeks + 1))
    avg_fcst_weekly = out["forecast_4w_sum"] / float(horizon_weeks)
    out["forecast_cover_weeks"] = np.where(
        avg_fcst_weekly > 0.05,
        out["simulated_stock"] / avg_fcst_weekly,
        out["simulated_stock"] / 0.05,
    )
    return out


def get_classifier_feature_columns(
    horizon_weeks: int = 4,
    include_sentiment: bool = True,
) -> list[str]:
    """Return strictly past/current features allowed for the risk classifier (Section 6.4)."""
    cols = (
        list(BASE_NUMERIC_FEATURES)
        + ["simulated_stock", "backward_cover_weeks", "forecast_lead_sum", "forecast_4w_sum", "forecast_cover_weeks"]
        + [f"forecast_h{h}" for h in range(1, horizon_weeks + 1)]
    )
    if include_sentiment:
        cols.extend(SENTIMENT_FEATURES)
    return cols


def rule_only_baseline(df: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """Apply Section 6.3 risk label rules directly to forecasts instead of actual future sales."""
    mode = config["product_type"]
    rules = config[mode]["label_rules"]
    overstock_mult = float(rules["overstock_multiplier"])
    obs_cfg = rules["obsolescence"]
    peak_ratio = float(obs_cfg["peak_ratio"])
    min_peak = float(obs_cfg.get("min_peak_units_4w", 20))

    stock = df["simulated_stock"]
    peak = df["peak_4w_sales"]
    fcst_lead = df["forecast_lead_sum"]
    fcst_4w = df["forecast_4w_sum"]

    is_obsolete = (stock > 0) & (peak >= min_peak) & (fcst_4w < peak_ratio * peak)
    is_understock = stock < fcst_lead
    is_overstock = (stock > overstock_mult * fcst_4w) | ((fcst_4w <= 0) & (stock > 0))

    preds = pd.Series("Healthy", index=df.index, dtype="object")
    preds.loc[is_overstock] = "Overstock Risk"
    preds.loc[is_understock] = "Understock Risk"
    preds.loc[is_obsolete] = "Obsolescence Risk"
    return preds


def _evaluate_predictions(
    y_true: pd.Series,
    y_pred: pd.Series,
    seed: int,
    model_name: str,
) -> dict[str, Any]:
    """Compute macro-F1 and per-class precision/recall/F1 across all RISK_CLASSES."""
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=RISK_CLASSES, average="macro", zero_division=0)
    )
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=RISK_CLASSES, zero_division=0
    )
    row: dict[str, Any] = {
        "seed": seed,
        "model": model_name,
        "n_test": len(y_true),
        "macro_f1": macro_f1,
    }
    for cls, p, r, f in zip(RISK_CLASSES, prec, rec, f1):
        slug = cls.lower().replace(" ", "_")
        row[f"recall_{slug}"] = float(r)
        row[f"precision_{slug}"] = float(p)
        row[f"f1_{slug}"] = float(f)
    return row


def train_and_eval_seed(
    df_with_forecasts: pd.DataFrame,
    config: dict[str, Any],
    seed: int,
    splits: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    include_sentiment: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.Series, pd.Series]:
    """Simulate stock, generate labels, train XGBClassifier, and evaluate on test for one seed."""
    from xgboost import XGBClassifier

    mode = config["product_type"]
    mode_cfg = config[mode]
    group_col = mode_cfg["product_selection"]["level"]
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    mult_range = tuple(
        mode_cfg.get("stock_multiplier_weeks", config["simulation"]["stock_multiplier_weeks"])
    )

    mode_mod = importlib.import_module(f"src.modes.{mode}")
    work = df_with_forecasts.copy()
    work["simulated_stock"] = simulate_stock(work, seed=seed, multiplier_range=mult_range, group_col=group_col)
    work = add_inventory_features(work, config)
    work["risk_label"] = mode_mod.make_labels(work, config)

    labelled = work.dropna(subset=["risk_label"]).copy()
    tr_s, tr_e = splits["train"]
    va_s, va_e = splits["val"]
    te_s, te_e = splits["test"]

    train_df = labelled[(labelled["week"] >= tr_s) & (labelled["week"] <= tr_e)]
    val_df = labelled[(labelled["week"] >= va_s) & (labelled["week"] <= va_e)]
    test_df = labelled[(labelled["week"] >= te_s) & (labelled["week"] <= te_e)]

    feat_cols = get_classifier_feature_columns(
        horizon_weeks=horizon_weeks, include_sentiment=include_sentiment
    )
    if "category" in labelled.columns:
        feat_cols = feat_cols + ["category"]
    cat_levels = (
        sorted(train_df["category"].astype(str).unique().tolist())
        if "category" in train_df.columns
        else []
    )

    X_tr, _ = _prepare_X(train_df, feat_cols, cat_levels)
    X_va, _ = _prepare_X(val_df, feat_cols, cat_levels)
    X_te, _ = _prepare_X(test_df, feat_cols, cat_levels)

    present_classes = [c for c in RISK_CLASSES if c in set(train_df["risk_label"])]
    cls_to_idx = {c: i for i, c in enumerate(present_classes)}
    idx_to_cls = {i: c for c, i in cls_to_idx.items()}

    y_tr = train_df["risk_label"].map(cls_to_idx).to_numpy(dtype=int)
    sample_weights = compute_sample_weight("balanced", y_tr)

    # Filter val to classes seen in train for early stopping
    val_valid_mask = val_df["risk_label"].isin(cls_to_idx)
    X_va_fit = X_va.loc[val_valid_mask]
    y_va_fit = val_df.loc[val_valid_mask, "risk_label"].map(cls_to_idx).to_numpy(dtype=int)

    if len(present_classes) == 1:
        y_pred_xgb = pd.Series(present_classes[0], index=test_df.index)
    else:
        clf = XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            objective="multi:softprob",
            num_class=len(present_classes),
            eval_metric="mlogloss",
            early_stopping_rounds=30 if not X_va_fit.empty else None,
            enable_categorical=True,
            random_state=seed,
            n_jobs=4,
        )
        fit_kwargs: dict[str, Any] = {"sample_weight": sample_weights, "verbose": False}
        if not X_va_fit.empty:
            fit_kwargs["eval_set"] = [(X_va_fit, y_va_fit)]
        clf.fit(X_tr, y_tr, **fit_kwargs)

        y_pred_idx = clf.predict_proba(X_te).argmax(axis=1)
        y_pred_xgb = pd.Series([idx_to_cls[int(i)] for i in y_pred_idx], index=test_df.index)
    y_true_test = test_df["risk_label"]

    y_pred_rule = rule_only_baseline(test_df, config)
    majority_cls = str(train_df["risk_label"].mode().iloc[0])
    y_pred_maj = pd.Series(majority_cls, index=test_df.index)

    model_label = "xgb_classifier" if include_sentiment else "xgb_classifier_no_sentiment"
    rows = [
        _evaluate_predictions(y_true_test, y_pred_xgb, seed, model_label),
        _evaluate_predictions(y_true_test, y_pred_rule, seed, "rule_only_baseline"),
        _evaluate_predictions(y_true_test, y_pred_maj, seed, "majority_baseline"),
    ]
    bundle = {
        "model": clf,
        "feature_cols": list(X_tr.columns),
        "category_levels": cat_levels,
        "idx_to_cls": idx_to_cls,
        "class_balance_train": train_df["risk_label"].value_counts().to_dict(),
    }
    return bundle, rows, y_true_test, y_pred_xgb


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    out_path: Path,
) -> Path:
    """Plot and save normalised + count confusion matrix for the risk classifier."""
    cm = confusion_matrix(y_true, y_pred, labels=RISK_CLASSES)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(RISK_CLASSES)))
    ax.set_yticks(range(len(RISK_CLASSES)))
    ax.set_xticklabels(RISK_CLASSES, rotation=25, ha="right")
    ax.set_yticklabels(RISK_CLASSES)
    ax.set_xlabel("Predicted Risk (Simulated Inventory PoC)")
    ax.set_ylabel("Actual Future-Based Risk")
    ax.set_title("Risk Classifier Confusion Matrix (Test Split)")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_risk_experiment(config_path: str | None = None) -> pd.DataFrame:
    """Run the full 5-seed inventory simulation and risk classification experiment."""
    config = load_config(config_path)
    assert config["simulation"]["uses_sentiment"] is False, "Simulation must not use sentiment."

    mode = config["product_type"]
    mode_cfg = config[mode]
    processed_dir = resolve_path(mode_cfg["processed_dir"])
    horizon_weeks = int(mode_cfg["horizon_weeks"])
    gap_weeks = int(config["split"]["gap_weeks"])
    seeds = [int(s) for s in config["simulation"]["seeds"]]

    features_path = processed_dir / "features.parquet"
    features_df = pd.read_parquet(features_path)
    splits = make_time_splits(features_df["week"], gap_weeks=gap_weeks)

    fcst_cache = processed_dir / "expanding_forecasts.parquet"
    if fcst_cache.exists():
        df_fcst = pd.read_parquet(fcst_cache)
    else:
        print("Generating expanding-window forecasts for classifier...")
        df_fcst = generate_expanding_forecasts(
            features_df, splits, horizon_weeks=horizon_weeks, seed=seeds[0]
        )
        df_fcst.to_parquet(fcst_cache, index=False)

    all_rows: list[dict[str, Any]] = []
    last_bundle: dict[str, Any] = {}
    last_bundle_nosent: dict[str, Any] = {}
    all_y_true: list[pd.Series] = []
    all_y_pred: list[pd.Series] = []

    for seed in seeds:
        bundle, rows, y_true, y_pred = train_and_eval_seed(
            df_fcst, config, seed=seed, splits=splits, include_sentiment=True
        )
        all_rows.extend(rows)
        last_bundle = bundle
        all_y_true.append(y_true)
        all_y_pred.append(y_pred)

        # Also run classifier without sentiment for Phase 6/7 ablation & Phase 8b routing
        bundle_nosent, rows_nosent, _, _ = train_and_eval_seed(
            df_fcst, config, seed=seed, splits=splits, include_sentiment=False
        )
        last_bundle_nosent = bundle_nosent
        all_rows.extend([r for r in rows_nosent if r["model"] == "xgb_classifier_no_sentiment"])

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(processed_dir / "risk_results_by_seed.csv", index=False)

    # Aggregate mean, std, min, max across seeds
    metric_cols = [c for c in results_df.columns if c not in ("seed", "model", "n_test")]
    summary_rows = []
    for model_name, grp in results_df.groupby("model"):
        s_row: dict[str, Any] = {"model": model_name, "n_seeds": len(grp)}
        for col in metric_cols:
            s_row[f"{col}_mean"] = float(grp[col].mean())
            s_row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            s_row[f"{col}_min"] = float(grp[col].min())
            s_row[f"{col}_max"] = float(grp[col].max())
        summary_rows.append(s_row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(processed_dir / "risk_summary.csv", index=False)

    # Save representative risk models (with & without sentiment) & metadata
    models_dir = resolve_path(f"models/{mode}")
    models_dir.mkdir(parents=True, exist_ok=True)
    last_bundle["model"].save_model(models_dir / "xgb_risk_classifier.json")
    (models_dir / "risk_meta.json").write_text(
        json.dumps(
            {
                "feature_cols": last_bundle["feature_cols"],
                "category_levels": last_bundle["category_levels"],
                "idx_to_cls": last_bundle["idx_to_cls"],
                "class_balance_last_seed_train": last_bundle["class_balance_train"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    last_bundle_nosent["model"].save_model(models_dir / "xgb_risk_classifier_no_sent.json")
    (models_dir / "risk_no_sent_meta.json").write_text(
        json.dumps(
            {
                "feature_cols": last_bundle_nosent["feature_cols"],
                "category_levels": last_bundle_nosent["category_levels"],
                "idx_to_cls": last_bundle_nosent["idx_to_cls"],
                "class_balance_last_seed_train": last_bundle_nosent["class_balance_train"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Pooled confusion matrix across seeds
    cm_path = plot_confusion_matrix(
        pd.concat(all_y_true),
        pd.concat(all_y_pred),
        resolve_path("docs/eda/risk_confusion_matrix.png"),
    )

    # Write honest markdown summary
    md_lines = [
        "# Phase 6: Inventory Risk Classification Results",
        "",
        "> **Proof of Concept on Simulated Inventory:** Stock levels and risk labels are simulated from past sales and future actual sales; these results measure how well the pipeline anticipates simulated stock outcomes, not accuracy validated on a real retailer's inventory.",
        "",
        f"- **Simulation seeds:** `{seeds}`",
        f"- **Train class balance (last seed):** `{last_bundle['class_balance_train']}`",
        "",
        "## Mean and Spread Across 5 Seeds (Test Split)",
        "",
        "| Model | Macro-F1 (mean ± std) | Macro-F1 (min–max) | Understock Recall | Overstock Recall | Obsolescence Recall | Healthy Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in summary_df.iterrows():
        md_lines.append(
            f"| {r['model']} "
            f"| {r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} "
            f"| {r['macro_f1_min']:.3f}–{r['macro_f1_max']:.3f} "
            f"| {r['recall_understock_risk_mean']:.3f} ± {r['recall_understock_risk_std']:.3f} "
            f"| {r['recall_overstock_risk_mean']:.3f} ± {r['recall_overstock_risk_std']:.3f} "
            f"| {r['recall_obsolescence_risk_mean']:.3f} ± {r['recall_obsolescence_risk_std']:.3f} "
            f"| {r['recall_healthy_mean']:.3f} ± {r['recall_healthy_std']:.3f} |"
        )
    md_path = resolve_path("docs/risk_results.md")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("=== Risk Classification Summary (5 Seeds, Proof of Concept on Simulated Inventory) ===")
    cols_show = [
        "model",
        "macro_f1_mean",
        "macro_f1_std",
        "recall_understock_risk_mean",
        "recall_overstock_risk_mean",
        "recall_obsolescence_risk_mean",
    ]
    print(summary_df[cols_show].to_string(index=False))
    print(f"\nSaved confusion matrix to: {cm_path}")
    print(f"Saved report to: {md_path}")
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 6 inventory simulation and risk classifier.")
    parser.add_argument("--run", action="store_true", help="Run 5-seed risk experiment.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.run:
        run_risk_experiment(args.config)
