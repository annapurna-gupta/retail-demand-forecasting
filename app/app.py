"""Streamlit dashboard for Retail Demand Forecasting & Inventory Risk Prediction (Phase 8)."""

from collections import Counter
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from app.retailer_ui import (
        RETAILER_PAGES,
        render_retailer_page,
        render_retailer_sidebar,
    )
except ModuleNotFoundError:
    from retailer_ui import (
        RETAILER_PAGES,
        render_retailer_page,
        render_retailer_sidebar,
    )
from src.evaluate import format_risk_reason
from src.forecast import _prepare_X
from src.utils import load_config, resolve_path

RISK_COLORS = {
    "Understock Risk": "#d62728",   # red
    "Overstock Risk": "#ff7f0e",    # orange
    "Obsolescence Risk": "#7f7f7f", # grey
    "Healthy": "#2ca02c",           # green
}

PT_STOPWORDS = {
    "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com", "não", "nao",
    "uma", "os", "no", "se", "na", "por", "mais", "as", "dos", "como", "mas", "ao",
    "ele", "das", "à", "seu", "sua", "ou", "quando", "muito", "nos", "já", "eu",
    "também", "só", "pelo", "pela", "até", "isso", "ela", "entre", "depois", "sem",
    "mesmo", "aos", "ter", "seus", "quem", "nas", "me", "esse", "eles", "você",
    "voce", "foi", "é", "era", "são", "produto", "compra", "chegou", "veio",
}

st.set_page_config(
    page_title="RetailControl — AI Demand & Inventory Risk",
    page_icon="📦",
    layout="wide",
)

BENTO_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top left, #1C261F 0%, #131A15 60%);
        color: #F4F6F4;
    }
    section[data-testid="stSidebar"] {
        background-color: #161E18;
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }
    /* Bento metric cards */
    div[data-testid="stMetric"] {
        background-color: #1F2922;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricValue"] {
        color: #F4F6F4;
        font-weight: 600;
    }
    div[data-testid="stMetricLabel"] {
        color: #9AA89D;
    }
    /* Bento containers & expanders */
    .bento-card {
        background-color: #1F2922;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .bento-pill {
        display: inline-block;
        background-color: #26332A;
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #E8EDE9;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
        margin-right: 6px;
    }
    .bento-pill-accent {
        background-color: #F3D34A;
        color: #131A15;
        font-weight: 600;
        border-color: #F3D34A;
    }
    /* Pill-style tabs */
    div[data-baseweb="tab-list"] {
        background-color: #1E2720;
        border-radius: 999px;
        padding: 4px;
        gap: 4px;
        border: 1px solid rgba(255, 255, 255, 0.07);
    }
    button[data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 6px 16px !important;
        color: #9AA89D !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #F4F6F4 !important;
        color: #131A15 !important;
        font-weight: 600 !important;
    }
</style>
"""


@st.cache_data
def load_dashboard_tables(processed_dir_str: str):
    pdir = Path(processed_dir_str)
    preds = pd.read_parquet(pdir / "dashboard_predictions.parquet")
    sales = pd.read_parquet(pdir / "weekly_sales.parquet")
    sent = pd.read_parquet(pdir / "weekly_sentiment.parquet")
    rev_path = pdir / "dashboard_reviews.parquet"
    reviews = pd.read_parquet(rev_path) if rev_path.exists() else pd.DataFrame()
    return preds, sales, sent, reviews


@st.cache_resource
def load_risk_classifier(models_dir_str: str):
    mdir = Path(models_dir_str)
    meta = json.loads((mdir / "risk_meta.json").read_text(encoding="utf-8"))
    clf = XGBClassifier()
    clf.load_model(mdir / "xgb_risk_classifier.json")
    return clf, meta


def risk_badge_html(risk: str) -> str:
    color = RISK_COLORS.get(risk, "#555555")
    return (
        f'<span style="background-color:{color};color:white;padding:4px 10px;'
        f'border-radius:12px;font-weight:600;font-size:0.9rem;">{risk}</span>'
    )


def extract_complaint_words(texts: pd.Series, top_n: int = 12) -> pd.DataFrame:
    tokens: list[str] = []
    for t in texts.dropna().astype(str):
        for w in re.findall(r"[a-zà-ú]{3,}", t.lower()):
            if w not in PT_STOPWORDS:
                tokens.append(w)
    counts = Counter(tokens).most_common(top_n)
    return pd.DataFrame(counts, columns=["word", "count"])


def main() -> None:
    st.markdown(BENTO_CSS, unsafe_allow_html=True)
    config = load_config()
    mode = config["product_type"]
    mode_cfg = config[mode]
    processed_dir = resolve_path(mode_cfg["processed_dir"])
    models_dir = resolve_path(f"models/{mode}")
    group_col = mode_cfg["product_selection"]["level"]

    retailer_id, status_label, snap = render_retailer_sidebar(config)

    # Top sleek header bar
    ws_title = snap["meta"]["retailer_name"] if snap else "No Workspace Selected"
    badge_txt = status_label or "XGBoost only"
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
            <div style="font-size:1.45rem;font-weight:700;color:#F4F6F4;">
                📦 RetailControl <span style="font-size:0.9rem;font-weight:400;color:#9AA89D;">| Hybrid AI Forecasting</span>
            </div>
            <div>
                <span class="bento-pill">Workspace: {ws_title}</span>
                <span class="bento-pill bento-pill-accent">{badge_txt}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.divider()
        nav_group = st.radio(
            "Navigation Group",
            ["Retailer Workspace", "Demo / Research"],
            index=0,
            key="nav_group",
        )
        if nav_group == "Retailer Workspace":
            selected_page = st.radio(
                "Retailer Pages",
                RETAILER_PAGES,
                index=0,
                key="retailer_page",
            )
        else:
            st.caption("Read-only research view (Trained on public Olist data)")

    if nav_group == "Retailer Workspace":
        render_retailer_page(
            page_name=selected_page,
            retailer_id=retailer_id,
            status_label=status_label,
            snap=snap,
            config=config,
            risk_colors=RISK_COLORS,
            risk_badge_fn=risk_badge_html,
        )
        return

    st.info(
        "**Demo / Research — Trained on public Olist data (Read-Only).** "
        "Risk labels are a proof of concept on simulated inventory. "
        "Demand forecasts and BERT sentiment signals are validated on real Olist sales and reviews."
    )

    pred_file = processed_dir / "dashboard_predictions.parquet"
    if not pred_file.exists():
        st.error(
            f"Missing `{pred_file}`. Run `.venv\\Scripts\\python.exe run_pipeline.py --dashboard-only` first."
        )
        return

    preds, sales, sent, reviews = load_dashboard_tables(str(processed_dir))

    tab_overview, tab_detail, tab_reviews, tab_whatif = st.tabs(
        [
            "Overview",
            "Product Detail",
            "Review Insights",
            "What-If Stock Simulator",
        ]
    )

    # ------------------------------------------------------------------
    # 1. Overview
    # ------------------------------------------------------------------
    with tab_overview:
        st.caption("Risk labels are a proof of concept on simulated inventory.")
        counts = preds["predicted_risk"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Understock Risk (Red)", int(counts.get("Understock Risk", 0)))
        c2.metric("Overstock Risk (Orange)", int(counts.get("Overstock Risk", 0)))
        c3.metric("Obsolescence Risk (Grey)", int(counts.get("Obsolescence Risk", 0)))
        c4.metric("Healthy (Green)", int(counts.get("Healthy", 0)))

        chart_df = counts.rename_axis("Risk Category").reset_index(name="Products")
        fig_bar = px.bar(
            chart_df,
            x="Risk Category",
            y="Products",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
            title="Product Counts by Predicted Risk Category",
        )
        fig_bar.update_layout(showlegend=False, height=340)
        st.plotly_chart(fig_bar, use_container_width=True)

        f1, f2 = st.columns(2)
        cats = ["All"] + sorted(preds["category"].astype(str).unique().tolist())
        sel_cat = f1.selectbox("Filter by Category", cats)
        risk_opts = ["All"] + list(RISK_COLORS.keys())
        sel_risk = f2.selectbox("Filter by Risk Type", risk_opts)

        filtered = preds.copy()
        if sel_cat != "All":
            filtered = filtered[filtered["category"] == sel_cat]
        if sel_risk != "All":
            filtered = filtered[filtered["predicted_risk"] == sel_risk]

        show_cols = [
            group_col,
            "category",
            "predicted_risk",
            "simulated_stock",
            "forecast_4w_sum",
            "forecast_cover_weeks",
            "sentiment_smoothed",
            "reason",
        ]
        st.dataframe(
            filtered[show_cols].sort_values("forecast_4w_sum", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # Shared product selector for tabs 2, 3, 4
    # ------------------------------------------------------------------
    product_options = (
        preds.sort_values("forecast_4w_sum", ascending=False)
        .apply(lambda r: f"{r[group_col]} ({r['category']} — {r['predicted_risk']})", axis=1)
        .tolist()
    )
    id_map = dict(
        zip(
            product_options,
            preds.sort_values("forecast_4w_sum", ascending=False)[group_col].tolist(),
        )
    )

    # ------------------------------------------------------------------
    # 2. Product Detail
    # ------------------------------------------------------------------
    with tab_detail:
        st.caption("Risk labels are a proof of concept on simulated inventory.")
        chosen_label = st.selectbox("Select Product", product_options, key="detail_prod")
        pid = id_map[chosen_label]
        prow = preds[preds[group_col] == pid].iloc[0]

        st.markdown(
            f"**Category:** `{prow['category']}` &nbsp;|&nbsp; "
            f"**Latest Week:** `{pd.Timestamp(prow['week']).date()}` &nbsp;|&nbsp; "
            f"{risk_badge_html(prow['predicted_risk'])}",
            unsafe_allow_html=True,
        )
        st.write(f"**Explanation:** {prow['reason']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Stock", f"{prow['simulated_stock']:.1f} units")
        m2.metric("4-Week Forecast", f"{prow['forecast_4w_sum']:.1f} units")
        m3.metric("Forecast Cover", f"{prow['forecast_cover_weeks']:.1f} weeks")
        m4.metric("Smoothed Sentiment", f"{prow['sentiment_smoothed']:+.2f}")

        # Sales history + 4-week forecast line
        p_sales = sales[sales[group_col] == pid].sort_values("week")
        last_week = pd.Timestamp(prow["week"])
        fcst_weeks = [last_week + pd.Timedelta(weeks=h) for h in range(1, 5)]
        fcst_vals = [prow[f"forecast_h{h}"] for h in range(1, 5)]

        fig_sales = go.Figure()
        fig_sales.add_trace(
            go.Scatter(
                x=p_sales["week"],
                y=p_sales["units_sold"],
                mode="lines+markers",
                name="Actual Weekly Sales",
                line=dict(color="#1f77b4"),
            )
        )
        fig_sales.add_trace(
            go.Scatter(
                x=[last_week] + fcst_weeks,
                y=[prow["units_sold"]] + fcst_vals,
                mode="lines+markers",
                name="4-Week Forecast (+1w to +4w)",
                line=dict(color="#d62728", dash="dash"),
            )
        )
        fig_sales.update_layout(
            title="Weekly Sales History & 4-Week Demand Forecast",
            xaxis_title="Week",
            yaxis_title="Units Sold",
            height=380,
        )
        st.plotly_chart(fig_sales, use_container_width=True)

        # Sentiment trend chart
        p_sent = sent[sent[group_col] == pid].sort_values("week")
        fig_sent = px.line(
            p_sent,
            x="week",
            y="sentiment_smoothed",
            title="Smoothed BERT Customer Sentiment Trend [-1, +1]",
            labels={"week": "Week", "sentiment_smoothed": "Smoothed Sentiment"},
        )
        fig_sent.add_hline(y=0.0, line_dash="dot", line_color="grey")
        fig_sent.update_layout(height=300)
        st.plotly_chart(fig_sent, use_container_width=True)

    # ------------------------------------------------------------------
    # 3. Review Insights
    # ------------------------------------------------------------------
    with tab_reviews:
        chosen_rev_label = st.selectbox("Select Product", product_options, key="rev_prod")
        rpid = id_map[chosen_rev_label]
        if reviews.empty:
            st.warning("No precomputed review table found.")
        else:
            prev = reviews[reviews[group_col] == rpid].copy()
            st.write(f"Total scored text reviews for this product: **{len(prev)}**")
            neg_rev = prev[prev["is_negative"] == 1].sort_values(
                ["review_creation_date", "sentiment_score"], ascending=[False, True]
            )
            col_l, col_r = st.columns([1.4, 1.0])
            with col_l:
                st.subheader("Most Negative Recent Reviews")
                if neg_rev.empty:
                    st.success("No negative text reviews recorded for this product.")
                else:
                    st.dataframe(
                        neg_rev[["review_creation_date", "review_score", "sentiment_score", "clean_text"]].head(15),
                        use_container_width=True,
                        hide_index=True,
                    )
            with col_r:
                st.subheader("Common Complaint Words")
                words_df = extract_complaint_words(neg_rev["clean_text"])
                if words_df.empty:
                    st.info("Not enough negative review text for word counts.")
                else:
                    fig_w = px.bar(
                        words_df.sort_values("count"),
                        x="count",
                        y="word",
                        orientation="h",
                        title="Top Words in Negative Reviews",
                    )
                    fig_w.update_layout(height=360)
                    st.plotly_chart(fig_w, use_container_width=True)

    # ------------------------------------------------------------------
    # 4. What-If Stock Simulator
    # ------------------------------------------------------------------
    with tab_whatif:
        st.caption("Risk labels are a proof of concept on simulated inventory.")
        chosen_wi_label = st.selectbox("Select Product", product_options, key="wi_prod")
        wpid = id_map[chosen_wi_label]
        wrow = preds[preds[group_col] == wpid].iloc[0].copy()

        max_stock = max(50.0, float(wrow["simulated_stock"]) * 2.5, float(wrow["forecast_4w_sum"]) * 5.0)
        new_stock = st.slider(
            "Adjust Simulated Stock On Hand (units)",
            min_value=0.0,
            max_value=float(round(max_stock, 0)),
            value=float(round(wrow["simulated_stock"], 1)),
            step=1.0,
        )

        # Recompute cover features and score with saved XGBClassifier
        features_df = pd.read_parquet(processed_dir / "features.parquet")
        latest_full = (
            features_df[features_df[group_col] == wpid]
            .sort_values("week")
            .tail(1)
            .copy()
        )
        for h in range(1, 5):
            latest_full[f"forecast_h{h}"] = float(wrow[f"forecast_h{h}"])
        latest_full["simulated_stock"] = new_stock
        latest_full["backward_cover_weeks"] = (
            new_stock / float(wrow["roll_mean_4w"]) if float(wrow["roll_mean_4w"]) > 0 else 0.0
        )
        latest_full["forecast_lead_sum"] = float(wrow["forecast_lead_sum"])
        latest_full["forecast_4w_sum"] = float(wrow["forecast_4w_sum"])
        avg_fcst = float(wrow["forecast_4w_sum"]) / 4.0
        latest_full["forecast_cover_weeks"] = (
            new_stock / avg_fcst if avg_fcst > 0.05 else new_stock / 0.05
        )

        clf, risk_meta = load_risk_classifier(str(models_dir))
        X_wi, _ = _prepare_X(latest_full, risk_meta["feature_cols"], risk_meta["category_levels"])
        idx_to_cls = {int(k): v for k, v in risk_meta["idx_to_cls"].items()}
        new_risk = idx_to_cls[int(clf.predict(X_wi)[0])]
        latest_full["predicted_risk"] = new_risk
        new_reason = format_risk_reason(latest_full.iloc[0])

        st.markdown(f"**Updated Risk Prediction:** {risk_badge_html(new_risk)}", unsafe_allow_html=True)
        st.write(f"**Updated Reason:** {new_reason}")


if __name__ == '__main__':
    main()
