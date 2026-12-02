"""Tests for Phase 7: shuffled-label leakage check and human-readable explanations."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from src.evaluate import format_risk_reason
from src.features import build_features
from src.forecast import _prepare_X, make_time_splits
from src.modes.general import RISK_CLASSES, make_labels
from src.risk_model import (
    add_inventory_features,
    get_classifier_feature_columns,
    simulate_stock,
)
from src.utils import load_config


def test_format_risk_reason_produces_readable_string():
    row = pd.Series(
        {
            "predicted_risk": "Overstock Risk",
            "forecast_cover_weeks": 18.2,
            "pct_change_4w": -0.25,
            "sentiment_smoothed": -0.35,
            "sentiment_change_4w": -0.10,
        }
    )
    reason = format_risk_reason(row)
    assert "Overstock Risk" in reason
    assert "18.2 weeks" in reason
    assert "demand falling -25%" in reason
    assert "negative reviews rising" in reason


def test_shuffled_labels_drop_classifier_to_chance_level():
    """Section 6.6 leakage check: training on shuffled labels scores near chance (~0.25)."""
    config = load_config()
    weeks = pd.date_range("2017-01-02", periods=45, freq="W-MON")
    rows, sent_rows = [], []
    rng = np.random.default_rng(7)
    for pid, base in [("p1", 4), ("p2", 10), ("p3", 7), ("p4", 15)]:
        for i, w in enumerate(weeks):
            u = int(max(0, base + rng.integers(-2, 4)))
            rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "units_sold": u,
                    "revenue": float(u * 20),
                    "num_orders": u,
                    "avg_price": 20.0,
                    "product_category_name": "cat_a",
                    "product_category_name_english": "cat_a_en",
                    "is_spike": 0,
                }
            )
            sent_rows.append(
                {
                    "product_id": pid,
                    "week": w,
                    "sentiment_smoothed": 0.1,
                    "neg_share_smoothed": 0.1,
                    "review_count": 1,
                }
            )
    feat = build_features(pd.DataFrame(rows), pd.DataFrame(sent_rows), horizon_weeks=4)
    for h in range(1, 5):
        feat[f"forecast_h{h}"] = feat["roll_mean_4w"]
    feat["simulated_stock"] = simulate_stock(feat, seed=11)
    feat = add_inventory_features(feat, config)
    feat["risk_label"] = make_labels(feat, config)
    labelled = feat.dropna(subset=["risk_label"]).copy()

    splits = make_time_splits(labelled["week"], gap_weeks=8)
    tr_s, tr_e = splits["train"]
    te_s, te_e = splits["test"]
    train_df = labelled[(labelled["week"] >= tr_s) & (labelled["week"] <= tr_e)]
    test_df = labelled[(labelled["week"] >= te_s) & (labelled["week"] <= te_e)]

    feat_cols = get_classifier_feature_columns(horizon_weeks=4, include_sentiment=True)
    X_tr, _ = _prepare_X(train_df, feat_cols)
    X_te, _ = _prepare_X(test_df, feat_cols)

    classes = sorted(train_df["risk_label"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_tr = train_df["risk_label"].map(cls_to_idx).to_numpy()
    y_tr_shuffled = np.random.default_rng(123).permutation(y_tr)
    y_te = test_df["risk_label"].map(cls_to_idx).fillna(-1).to_numpy()

    clf = XGBClassifier(
        n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=2
    )
    clf.fit(X_tr, y_tr_shuffled, verbose=False)
    preds = clf.predict(X_te)

    valid = y_te >= 0
    shuffled_macro_f1 = f1_score(y_te[valid], preds[valid], average="macro", zero_division=0)
    # Chance level for 3-4 classes is ~0.25-0.33; certainly well below 0.55
    assert shuffled_macro_f1 < 0.55
