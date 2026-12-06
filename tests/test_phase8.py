"""Smoke tests for Phase 8: Streamlit app helpers and precomputed dashboard Parquet schema."""

from pathlib import Path
import pandas as pd

from app.app import RISK_COLORS, extract_complaint_words, risk_badge_html
from app.retailer_ui import render_retailer_page, render_retailer_sidebar


def test_app_helpers_and_colors():
    assert set(RISK_COLORS.keys()) == {
        "Understock Risk",
        "Overstock Risk",
        "Obsolescence Risk",
        "Healthy",
    }
    badge = risk_badge_html("Understock Risk")
    assert "#d62728" in badge
    assert "Understock Risk" in badge

    words = extract_complaint_words(
        pd.Series(["entrega atrasada entrega atrasada defeito"]), top_n=5
    )
    assert words.iloc[0]["word"] == "entrega"
    assert words.iloc[0]["count"] == 2


def test_precomputed_dashboard_parquets_have_expected_columns():
    root = Path(__file__).resolve().parent.parent
    pred_path = root / "data/processed/general/dashboard_predictions.parquet"
    if not pred_path.exists():
        return
    preds = pd.read_parquet(pred_path)
    required = {
        "product_id",
        "category",
        "simulated_stock",
        "forecast_h1",
        "forecast_h2",
        "forecast_h3",
        "forecast_h4",
        "forecast_4w_sum",
        "forecast_cover_weeks",
        "sentiment_smoothed",
        "predicted_risk",
        "reason",
    }
    assert required.issubset(set(preds.columns))
    assert len(preds) > 0
