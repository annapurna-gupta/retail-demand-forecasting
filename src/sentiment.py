"""NLP text cleaning, BERT sentiment scoring with disk caching, and weekly aggregation (Phase 3)."""

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.modes.general import load_data
from src.utils import load_config, resolve_path

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_review_text(text: Any) -> str:
    """Lowercase, strip URLs and extra whitespace while preserving punctuation and accents."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def combine_review_text(title: pd.Series, message: pd.Series) -> pd.Series:
    """Combine optional review title and comment message, then clean."""
    t = title.fillna("").astype(str)
    m = message.fillna("").astype(str)
    combined = (t + " " + m).map(clean_review_text)
    return combined


def score_reviews_bert(
    texts: list[str],
    model_name: str,
    batch_size: int = 32,
    max_length: int = 128,
) -> pd.DataFrame:
    """Run batched BERT sentiment inference on CPU/GPU with max_length truncation."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    all_scores: list[float] = []
    all_neg_probs: list[float] = []
    all_is_neg: list[int] = []

    total = len(texts)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            num_labels = probs.shape[1]

            if num_labels == 5:
                # 5-star models (e.g. nlptown): map expected stars [1..5] -> [-1..1]
                stars = np.arange(1, 6, dtype=float)
                expected_stars = (probs * stars).sum(axis=1)
                scores = (expected_stars - 3.0) / 2.0
                neg_probs = probs[:, 0] + probs[:, 1]
                is_neg = (probs.argmax(axis=1) <= 1).astype(int)
            else:
                # 2- or 3-class sentiment models: [neg, (neu), pos]
                scores = probs[:, -1] - probs[:, 0]
                neg_probs = probs[:, 0]
                is_neg = (probs.argmax(axis=1) == 0).astype(int)

            all_scores.extend(scores.tolist())
            all_neg_probs.extend(neg_probs.tolist())
            all_is_neg.extend(is_neg.tolist())
            done = min(start + batch_size, total)
            if done % (batch_size * 10) == 0 or done == total:
                print(f"  Scored {done}/{total} reviews", flush=True)

    return pd.DataFrame(
        {
            "sentiment_score": all_scores,
            "neg_prob": all_neg_probs,
            "is_negative": all_is_neg,
        }
    )


def load_or_score_reviews(
    reviews_df: pd.DataFrame,
    cache_path: Path,
    model_name: str,
    batch_size: int = 32,
    max_length: int = 128,
) -> pd.DataFrame:
    """Clean reviews, score non-empty texts with BERT, and cache results to Parquet."""
    df = reviews_df.copy()
    df["clean_text"] = combine_review_text(
        df.get("review_comment_title", pd.Series("", index=df.index)),
        df.get("review_comment_message", pd.Series("", index=df.index)),
    )
    df = df[df["clean_text"] != ""].drop_duplicates(subset=["review_id"]).reset_index(drop=True)

    cached = pd.DataFrame()
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        cached_ids = set(cached["review_id"].tolist())
        to_score = df[~df["review_id"].isin(cached_ids)].reset_index(drop=True)
    else:
        to_score = df

    if not to_score.empty:
        print(f"Scoring {len(to_score)} reviews with '{model_name}'...")
        preds = score_reviews_bert(
            to_score["clean_text"].tolist(),
            model_name=model_name,
            batch_size=batch_size,
            max_length=max_length,
        )
        scored_new = pd.concat(
            [
                to_score[
                    ["review_id", "order_id", "review_score", "review_creation_date", "clean_text"]
                ].reset_index(drop=True),
                preds,
            ],
            axis=1,
        )
        all_scored = (
            pd.concat([cached, scored_new], ignore_index=True)
            if not cached.empty
            else scored_new
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        all_scored.to_parquet(cache_path, index=False)
    else:
        all_scored = cached
        print(f"Loaded {len(all_scored)} cached review scores from {cache_path}")

    return all_scored


def aggregate_weekly_sentiment(
    reviews_scored: pd.DataFrame,
    order_items: pd.DataFrame,
    weekly_sales: pd.DataFrame,
    group_col: str = "product_id",
    window: int = 4,
) -> pd.DataFrame:
    """Align reviews by review_creation_date, aggregate per product x week, and smooth."""
    selected_keys = set(weekly_sales[group_col].unique())
    links = (
        order_items[["order_id", group_col]]
        .drop_duplicates()
        .loc[lambda d: d[group_col].isin(selected_keys)]
    )

    rev = reviews_scored.merge(links, on="order_id", how="inner").copy()
    rev["review_creation_date"] = pd.to_datetime(rev["review_creation_date"])
    rev["week"] = rev["review_creation_date"].dt.to_period("W-SUN").dt.start_time

    weekly_raw = (
        rev.groupby([group_col, "week"], as_index=False)
        .agg(
            raw_sentiment_mean=("sentiment_score", "mean"),
            raw_neg_share=("is_negative", "mean"),
            review_count=("review_id", "count"),
        )
    )

    grid = weekly_sales[[group_col, "week"]].drop_duplicates().sort_values([group_col, "week"])
    merged = grid.merge(weekly_raw, on=[group_col, "week"], how="left")
    merged["review_count"] = merged["review_count"].fillna(0).astype(int)

    # Past-only 4-week rolling smoothing (ignores NaNs, so only uses observed reviews in t-3..t)
    merged["sentiment_smoothed"] = (
        merged.groupby(group_col)["raw_sentiment_mean"]
        .rolling(window=window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    merged["neg_share_smoothed"] = (
        merged.groupby(group_col)["raw_neg_share"]
        .rolling(window=window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Carry forward last smoothed value for sparse weeks; fill pre-review weeks with neutral 0.0
    merged["sentiment_smoothed"] = (
        merged.groupby(group_col)["sentiment_smoothed"].ffill().fillna(0.0)
    )
    merged["neg_share_smoothed"] = (
        merged.groupby(group_col)["neg_share_smoothed"].ffill().fillna(0.0)
    )

    return merged.reset_index(drop=True)


def write_validation_note(
    reviews_scored: pd.DataFrame,
    out_path: Path,
    model_name: str,
    n_samples: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    """Compare BERT sentiment scores against 1-5 star ratings and write validation note."""
    pearson = float(reviews_scored["sentiment_score"].corr(reviews_scored["review_score"], method="pearson"))
    spearman = float(
        reviews_scored["sentiment_score"]
        .rank()
        .corr(reviews_scored["review_score"].rank(), method="pearson")
    )

    by_star = (
        reviews_scored.groupby("review_score", as_index=False)
        .agg(
            count=("review_id", "count"),
            mean_sentiment=("sentiment_score", "mean"),
            neg_rate=("is_negative", "mean"),
        )
    )

    sample = reviews_scored.sample(min(n_samples, len(reviews_scored)), random_state=seed)

    lines = [
        "# Sentiment Validation Note (Phase 3)",
        "",
        f"- **Model:** `{model_name}`",
        f"- **Scored non-empty reviews (selected products):** {len(reviews_scored):,}",
        f"- **Pearson correlation (BERT score vs. star rating):** `{pearson:.4f}`",
        f"- **Spearman correlation (BERT score vs. star rating):** `{spearman:.4f}`",
        "",
        "## Mean BERT Sentiment by Star Rating",
        "",
        "| Star Rating | Review Count | Mean BERT Score [-1, 1] | Predicted Negative Share |",
        "|---:|---:|---:|---:|",
    ]
    for _, row in by_star.iterrows():
        lines.append(
            f"| {int(row['review_score'])} | {int(row['count'])} | {row['mean_sentiment']:.3f} | {row['neg_rate']:.1%} |"
        )

    lines.extend(
        [
            "",
            f"## Random Sanity-Check Sample ({len(sample)} Reviews)",
            "",
            "| Stars | BERT Score | Neg? | Cleaned Review Text (truncated) |",
            "|---:|---:|:---:|---|",
        ]
    )
    for _, row in sample.iterrows():
        txt = str(row["clean_text"]).replace("|", "/").replace("\n", " ")[:100]
        neg_flag = "Yes" if row["is_negative"] == 1 else "No"
        lines.append(
            f"| {int(row['review_score'])} | {row['sentiment_score']:.2f} | {neg_flag} | {txt} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"pearson": pearson, "spearman": spearman}


def run_sentiment_pipeline(config_path: str | None = None) -> pd.DataFrame:
    """Execute Phase 3: score Olist reviews with BERT, validate, and build weekly_sentiment.parquet."""
    config = load_config(config_path)
    tables = load_data(config)
    gen_cfg = config["general"]
    group_col = gen_cfg["product_selection"]["level"]
    model_name = gen_cfg["sentiment_model"]
    processed_dir = resolve_path(gen_cfg["processed_dir"])

    weekly_sales_path = processed_dir / "weekly_sales.parquet"
    if not weekly_sales_path.exists():
        raise FileNotFoundError(
            f"Missing {weekly_sales_path}. Run Phase 2 (`python -m src.data_prep --run`) first."
        )
    weekly_sales = pd.read_parquet(weekly_sales_path)
    selected_keys = set(weekly_sales[group_col].unique())

    # Filter reviews to orders containing selected products before running BERT
    relevant_orders = set(
        tables["order_items"].loc[
            tables["order_items"][group_col].isin(selected_keys), "order_id"
        ]
    )
    reviews_sub = tables["order_reviews"][
        tables["order_reviews"]["order_id"].isin(relevant_orders)
    ].copy()

    cache_path = processed_dir / "review_sentiment_cache.parquet"
    scored = load_or_score_reviews(reviews_sub, cache_path=cache_path, model_name=model_name)

    val_path = resolve_path("docs/sentiment_validation.md")
    metrics = write_validation_note(scored, out_path=val_path, model_name=model_name)

    weekly_sentiment = aggregate_weekly_sentiment(
        reviews_scored=scored,
        order_items=tables["order_items"],
        weekly_sales=weekly_sales,
        group_col=group_col,
    )
    out_path = processed_dir / "weekly_sentiment.parquet"
    weekly_sentiment.to_parquet(out_path, index=False)

    print(
        f"Saved weekly_sentiment.parquet: {len(weekly_sentiment)} rows | "
        f"Pearson={metrics['pearson']:.3f}, Spearman={metrics['spearman']:.3f}"
    )
    print(f"Saved validation note to: {val_path}")
    return weekly_sentiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 3 BERT sentiment pipeline.")
    parser.add_argument("--run", action="store_true", help="Score reviews and build weekly_sentiment.parquet.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml.")
    args = parser.parse_args()
    if args.run:
        run_sentiment_pipeline(args.config)
