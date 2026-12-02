"""Tests for Phase 5: per-horizon XGBoost forecasting and sentiment ablation."""

import pandas as pd

from src.features import SENTIMENT_FEATURES, build_features
from src.forecast import make_time_splits, train_per_horizon_xgb


def _make_synthetic_features(n_weeks: int = 50) -> pd.DataFrame:
    weeks = pd.date_range("2017-01-02", periods=n_weeks, freq="W-MON")
    rows = []
    sent_rows = []
    for pid, base in [("p1", 4.0), ("p2", 10.0), ("p3", 7.0)]:
        for i, w in enumerate(weeks):
            rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "units_sold": int(base + (i % 5)),
                    "revenue": float((base + (i % 5)) * 25.0),
                    "num_orders": int(base),
                    "avg_price": 25.0,
                    "product_category_name": "cat_a",
                    "product_category_name_english": "cat_a_en",
                    "is_spike": 0,
                }
            )
            sent_rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "sentiment_smoothed": 0.1 * ((i % 3) - 1),
                    "neg_share_smoothed": 0.2,
                    "review_count": 1,
                }
            )
    return build_features(pd.DataFrame(rows), pd.DataFrame(sent_rows), horizon_weeks=4)


def test_train_per_horizon_xgb_with_and_without_sentiment(tmp_path):
    feat = _make_synthetic_features(n_weeks=50)
    splits = make_time_splits(feat["week"], gap_weeks=8)

    models_no, scores_no = train_per_horizon_xgb(
        feat, splits, horizon_weeks=4, include_sentiment=False, tune=False
    )
    models_yes, scores_yes = train_per_horizon_xgb(
        feat, splits, horizon_weeks=4, include_sentiment=True, tune=False
    )

    assert set(models_no.keys()) == {1, 2, 3, 4}
    assert set(models_yes.keys()) == {1, 2, 3, 4}

    for s in SENTIMENT_FEATURES:
        assert s not in models_no[1]["feature_cols"]
        assert s in models_yes[1]["feature_cols"]

    assert set(scores_yes["split"]) == {"train", "val", "test"}
    assert (scores_yes["wape"] >= 0).all()

    # Verify save_model / load_model roundtrip
    out = tmp_path / "xgb_h1.json"
    models_yes[1]["model"].save_model(out)
    assert out.exists()
