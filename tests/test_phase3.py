"""Tests for Phase 3: review text cleaning, weekly sentiment aggregation, and leakage checks."""

import pandas as pd

from src.sentiment import (
    aggregate_weekly_sentiment,
    clean_review_text,
    write_validation_note,
)


def test_clean_review_text_preserves_accents_and_strips_urls():
    raw = "  Ótimo produto!! Veja https://example.com/item   recomendo muito.  "
    cleaned = clean_review_text(raw)
    assert cleaned == "ótimo produto!! veja recomendo muito."
    assert clean_review_text(None) == ""
    assert clean_review_text(float("nan")) == ""


def test_aggregate_weekly_sentiment_carry_forward_and_no_future_leakage():
    weeks = pd.date_range("2018-01-01", periods=6, freq="W-MON")
    weekly_sales = pd.DataFrame({"product_id": ["p1"] * 6, "week": weeks})
    order_items = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "product_id": ["p1", "p1", "p1"],
        }
    )
    reviews_orig = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3"],
            "order_id": ["o1", "o2", "o3"],
            "review_creation_date": pd.to_datetime(
                [
                    "2018-01-10",  # week 1 (2018-01-08)
                    "2018-01-17",  # week 2 (2018-01-15)
                    "2018-02-07",  # week 5 (2018-02-05)
                ]
            ),
            "sentiment_score": [0.8, 0.4, -0.9],
            "is_negative": [0, 0, 1],
        }
    )

    agg_orig = aggregate_weekly_sentiment(reviews_orig, order_items, weekly_sales)

    # Week 0 (before any review) -> neutral 0.0, review_count=0
    assert agg_orig.loc[0, "review_count"] == 0
    assert agg_orig.loc[0, "sentiment_smoothed"] == 0.0

    # Week 1 -> 0.8; Week 2 -> mean(0.8, 0.4) = 0.6
    assert agg_orig.loc[1, "review_count"] == 1
    assert abs(agg_orig.loc[1, "sentiment_smoothed"] - 0.8) < 1e-6
    assert abs(agg_orig.loc[2, "sentiment_smoothed"] - 0.6) < 1e-6

    # Week 3 & 4 have no reviews -> rolling 4w mean over [w1, w2] = 0.6 (carried forward)
    assert agg_orig.loc[3, "review_count"] == 0
    assert abs(agg_orig.loc[3, "sentiment_smoothed"] - 0.6) < 1e-6

    # Leakage check: alter week 5 review and verify weeks 0..4 are unchanged
    reviews_alt = reviews_orig.copy()
    reviews_alt.loc[2, "sentiment_score"] = 1.0
    reviews_alt.loc[2, "is_negative"] = 0
    agg_alt = aggregate_weekly_sentiment(reviews_alt, order_items, weekly_sales)

    pd.testing.assert_frame_equal(agg_orig.iloc[:5], agg_alt.iloc[:5])


def test_write_validation_note_creates_markdown(tmp_path):
    df = pd.DataFrame(
        {
            "review_id": ["r1", "r2", "r3", "r4"],
            "review_score": [1, 2, 4, 5],
            "sentiment_score": [-0.9, -0.4, 0.5, 0.9],
            "is_negative": [1, 1, 0, 0],
            "clean_text": ["péssimo", "ruim", "bom", "excelente"],
        }
    )
    out = tmp_path / "val.md"
    metrics = write_validation_note(df, out_path=out, model_name="test-bert", n_samples=4)
    assert out.exists()
    assert metrics["pearson"] > 0.9
    assert "Sentiment Validation Note" in out.read_text(encoding="utf-8")
