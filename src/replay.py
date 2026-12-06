"""Phase 9.2: Unseen test-retailer replay experiment for hybrid continuous learning."""

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any
import yaml

import numpy as np
import pandas as pd

from src.actuals import compute_group_metrics, upload_actuals_and_evaluate
from src.forecast import make_time_splits, train_per_horizon_xgb
from src.predict import predict
from src.retailer_model import build_learning_table, get_learning_status, train_and_gate_retailer_model
from src.storage import create_workspace, delete_workspace
from src.utils import load_config, resolve_path

TEST_RETAILERS: dict[str, list[str]] = {
    "retailer_tech_gifts": ["computers_accessories", "watches_gifts", "telephony"],
    "retailer_home_garden": ["garden_tools", "furniture_decor", "bed_bath_table"],
    "retailer_health_beauty": ["health_beauty", "perfumery"],
}


def run_replay_experiment(config_path: str | None = None) -> pd.DataFrame:
    """Hold out test retailers, train global models without them, and replay 4-week cycles."""
    base_cfg = load_config(config_path)
    processed_dir = resolve_path(base_cfg["general"]["processed_dir"])
    features_df = pd.read_parquet(processed_dir / "features.parquet")
    weekly_sales = pd.read_parquet(processed_dir / "weekly_sales.parquet")

    held_out_cats = {c for cats in TEST_RETAILERS.values() for c in cats}
    train_feat = features_df[~features_df["category"].isin(held_out_cats)].copy()
    splits = make_time_splits(train_feat["week"], gap_weeks=int(base_cfg["split"]["gap_weeks"]))

    summary_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        # Train held-out-clean global models (no-sentiment & with-sentiment)
        models_ns, _ = train_per_horizon_xgb(train_feat, splits, horizon_weeks=4, include_sentiment=False, tune=False)
        models_ws, _ = train_per_horizon_xgb(train_feat, splits, horizon_weeks=4, include_sentiment=True, tune=False)

        # Save into a temporary models dir and point a temp config to it
        tmp_models = tmp_path / "models" / "general"
        tmp_models.mkdir(parents=True, exist_ok=True)
        tr_s, tr_e = splits["train"]
        tr_units = train_feat.loc[(train_feat["week"] >= tr_s) & (train_feat["week"] <= tr_e), "units_sold"].to_numpy(dtype=float)
        scale_stats = {
            "train_scale_p05": float(np.percentile(tr_units, 5)),
            "train_scale_p50": float(np.percentile(tr_units, 50)),
            "train_scale_p95": float(np.percentile(tr_units, 95)),
        }

        meta_ws, meta_ns = {}, {}
        for h in range(1, 5):
            models_ws[h]["model"].save_model(tmp_models / f"xgb_forecast_h{h}.json")
            meta_ws[str(h)] = {
                "use_log1p": models_ws[h]["use_log1p"],
                "params": models_ws[h]["params"],
                "feature_cols": models_ws[h]["feature_cols"],
                "category_levels": models_ws[h]["category_levels"],
                **scale_stats,
            }
            models_ns[h]["model"].save_model(tmp_models / f"xgb_forecast_no_sent_h{h}.json")
            meta_ns[str(h)] = {
                "use_log1p": models_ns[h]["use_log1p"],
                "params": models_ns[h]["params"],
                "feature_cols": models_ns[h]["feature_cols"],
                "category_levels": models_ns[h]["category_levels"],
                **scale_stats,
            }
        (tmp_models / "forecast_meta.json").write_text(json.dumps(meta_ws), encoding="utf-8")
        (tmp_models / "forecast_no_sent_meta.json").write_text(json.dumps(meta_ns), encoding="utf-8")

        # Point temp config workspaces to tmp_path/workspaces, and temporarily use held-out models
        cfg_tmp = load_config(config_path)
        cfg_tmp["retailer"]["workspaces_dir"] = str(tmp_path / "workspaces")
        # Relax unlock_products slightly if a small test retailer has <10 products, while keeping 26w
        cfg_tmp["retailer"]["learning"]["unlock_products"] = 3
        cfg_tmp["retailer"]["learning"]["unlock_rows_per_horizon"] = 60
        tmp_cfg_path = tmp_path / "config.yaml"
        tmp_cfg_path.write_text(yaml.safe_dump(cfg_tmp), encoding="utf-8")

        for r_name, cats in TEST_RETAILERS.items():
            sub_ws = weekly_sales[weekly_sales["product_category_name_english"].isin(cats)].copy()
            sub_ws = sub_ws.rename(columns={"week": "date", "product_category_name_english": "category"})
            # Add Sunday end-of-week timestamp so to_weekly treats every week as complete
            sub_ws["date"] = pd.to_datetime(sub_ws["date"]) + pd.Timedelta(days=6)

            all_weeks = sorted(sub_ws["date"].unique())
            if len(all_weeks) < 40:
                continue

            cutoff_idx = max(30, len(all_weeks) - 16)
            init_weeks = set(all_weeks[:cutoff_idx])
            init_df = sub_ws[sub_ws["date"].isin(init_weeks)][["date", "product_id", "units_sold", "avg_price", "category"]].rename(
                columns={"avg_price": "price"}
            )

            create_workspace(r_name, retailer_id=r_name, config_path=tmp_cfg_path)
            predict(init_df, mode="general", retailer_id=r_name, config_path=tmp_cfg_path)
            build_learning_table(r_name, mode="general", config_path=tmp_cfg_path)

            promoted_cnt, rejected_cnt = 0, 0
            gate_res = train_and_gate_retailer_model(r_name, config_path=tmp_cfg_path)
            if gate_res.get("promoted"):
                promoted_cnt += 1
            else:
                rejected_cnt += 1

            # Step forward in 4-week actuals steps
            forward_matched_all: list[pd.DataFrame] = []
            step_start = cutoff_idx
            while step_start < len(all_weeks):
                step_weeks = set(all_weeks[step_start : step_start + 4])
                step_df = sub_ws[sub_ws["date"].isin(step_weeks)][["date", "product_id", "units_sold", "avg_price", "category"]].rename(
                    columns={"avg_price": "price"}
                )
                # Predict before seeing actuals, then upload actuals
                predict(step_df, mode="general", retailer_id=r_name, config_path=tmp_cfg_path)
                eval_res = upload_actuals_and_evaluate(r_name, step_df, config_path=tmp_cfg_path)
                if not eval_res.get("errors") and not eval_res["matched"].empty:
                    forward_matched_all.append(eval_res["matched"])

                build_learning_table(r_name, mode="general", config_path=tmp_cfg_path)
                g2 = train_and_gate_retailer_model(r_name, config_path=tmp_cfg_path)
                if g2.get("promoted"):
                    promoted_cnt += 1
                elif "Rejected" in g2.get("reason", ""):
                    rejected_cnt += 1

                step_start += 4

            if forward_matched_all:
                full_m = pd.concat(forward_matched_all, ignore_index=True)
                wape_global = compute_group_metrics(full_m, pred_col="global_forecast")["wape"]
                wape_hybrid = compute_group_metrics(full_m, pred_col="final_forecast")["wape"]
            else:
                wape_global, wape_hybrid = 0.0, 0.0

            summary_rows.append(
                {
                    "test_retailer": r_name,
                    "n_products": int(sub_ws["product_id"].nunique()),
                    "updates_promoted": promoted_cnt,
                    "updates_rejected": rejected_cnt,
                    "forward_wape_global": wape_global,
                    "forward_wape_hybrid": wape_hybrid,
                    "delta_wape_pp": (wape_hybrid - wape_global) * 100.0,
                }
            )
            delete_workspace(r_name, config_path=tmp_cfg_path)

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(processed_dir / "replay_results.csv", index=False)

    lines = [
        "# Phase 9.2: Unseen Test-Retailer Replay Experiment",
        "",
        "| Test Retailer | Products | Promoted | Rejected | Forward WAPE (Global) | Forward WAPE (Hybrid ARF) | Delta (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| {r['test_retailer']} | {int(r['n_products'])} | {int(r['updates_promoted'])} | {int(r['updates_rejected'])} "
            f"| {r['forward_wape_global']:.2%} | {r['forward_wape_hybrid']:.2%} | {r['delta_wape_pp']:+.2f} pp |"
        )
    resolve_path("docs/replay_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("=== Replay Experiment Summary ===")
    print(res_df.to_string(index=False))
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 9.2 unseen test-retailer replay experiment.")
    parser.add_argument("--run", action="store_true", help="Run replay experiment.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.run:
        run_replay_experiment(args.config)
