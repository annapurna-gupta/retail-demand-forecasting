"""Retailer Workspace UI (Primary Application): 8 pages with unified hybrid XGBoost + River ARF view."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.actuals import (
    compute_flags_and_alerts,
    compute_group_metrics,
    compute_segment_breakdowns,
    evaluate_real_risk_outcomes,
    match_predictions_to_actuals,
    upload_actuals_and_evaluate,
)
from src.data_prep import flag_spikes_past_only
from src.predict import predict
from src.retailer_model import (
    build_learning_table,
    get_learning_status,
    rollback_model_version,
    train_and_gate_retailer_model,
)
from src.storage import (
    create_workspace,
    delete_workspace,
    export_workspace_zip,
    get_workspace_meta,
    list_workspaces,
    load_actuals,
    load_audit_trail,
    load_evaluation_results,
    load_model_registry,
    load_prediction_log,
    load_weekly_sales,
    set_auto_update,
)
from src.utils import resolve_path
from src.validate import apply_column_mapping, auto_suggest_mapping, read_csv_with_fallback

RETAILER_PAGES: list[str] = [
    "1. Dashboard Overview",
    "2. Upload Sales Data",
    "3. Demand Forecasts",
    "4. Predicted vs Actual",
    "5. Inventory Risk Analysis",
    "6. Model Performance",
    "7. Continuous Learning",
    "8. Model Versions & Logs",
]


def resolve_model_status_label(
    l_status: dict[str, Any],
    registry: pd.DataFrame,
) -> tuple[str, dict[str, Any] | None]:
    """Return (status_label, latest_rejected_row_or_none) using strict precedence."""
    latest_rejected = None
    if not registry.empty:
        latest_row = registry.iloc[-1]
        if str(latest_row.get("status", "")) == "rejected":
            latest_rejected = latest_row.to_dict()
        else:
            rej_rows = registry[registry["status"] == "rejected"]
            if not rej_rows.empty:
                latest_rejected = rej_rows.iloc[-1].to_dict()

    active = l_status.get("active_model")
    if active is not None:
        return f"River approved (version {active['version']})", latest_rejected
    if not registry.empty and str(registry.iloc[-1].get("status", "")) == "rejected":
        return "River: rejected by gate", latest_rejected
    if not l_status.get("unlocked", False):
        return "River: not enough data yet", latest_rejected
    return "XGBoost only", latest_rejected


def compute_performance_tables(matched_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Sections A (Global XGBoost), B (Final Hybrid), and C (River Contribution) on identical rows."""
    if matched_df.empty:
        return {"empty": True}

    overall_global = compute_group_metrics(matched_df, pred_col="global_forecast")
    overall_hybrid = compute_group_metrics(matched_df, pred_col="final_forecast")

    horizon_rows_global = []
    horizon_rows_hybrid = []
    for h in sorted(matched_df["horizon"].unique()):
        grp = matched_df[matched_df["horizon"] == h]
        mg = compute_group_metrics(grp, pred_col="global_forecast")
        mh = compute_group_metrics(grp, pred_col="final_forecast")
        horizon_rows_global.append(
            {"horizon": f"+{int(h)}w", "matched_observations": mg["n_rows"], "wape": mg["wape"], "mae": mg["mae"]}
        )
        horizon_rows_hybrid.append(
            {"horizon": f"+{int(h)}w", "matched_observations": mh["n_rows"], "wape": mh["wape"], "mae": mh["mae"]}
        )

    # Section C: rows where River correction was actually applied (local_correction present & local_weight > 0)
    has_corr = (
        matched_df["local_correction"].notna()
        & (pd.to_numeric(matched_df["local_weight"], errors="coerce").fillna(0.0) > 0.0)
    )
    corr_df = matched_df.loc[has_corr].copy()
    river_section: dict[str, Any] = {"has_contribution": False}

    if not corr_df.empty:
        c_global = compute_group_metrics(corr_df, pred_col="global_forecast")
        c_hybrid = compute_group_metrics(corr_df, pred_col="final_forecast")
        pp_red = (c_global["wape"] - c_hybrid["wape"]) * 100.0
        rel_red = (
            ((c_global["wape"] - c_hybrid["wape"]) / c_global["wape"]) * 100.0
            if c_global["wape"] > 0
            else 0.0
        )
        actual_corr_target = np.clip(
            np.log((corr_df["actual_units"].to_numpy(dtype=float) + 1.0) / (corr_df["global_forecast"].to_numpy(dtype=float) + 1.0)),
            -1.0,
            1.0,
        )
        pred_corr = corr_df["local_correction"].to_numpy(dtype=float)
        corr_mae = float(np.mean(np.abs(pred_corr - actual_corr_target)))
        corr_rmse = float(np.sqrt(np.mean((pred_corr - actual_corr_target) ** 2)))

        per_row_df = corr_df[
            [
                "product_id",
                "prediction_week",
                "horizon",
                "target_week",
                "global_forecast",
                "local_correction",
                "local_weight",
                "final_forecast",
                "actual_units",
                "local_model_version",
            ]
        ].copy()
        per_row_df["actual_correction_target"] = np.round(actual_corr_target, 4)
        per_row_df["correction_abs_error"] = np.round(np.abs(pred_corr - actual_corr_target), 4)

        river_section = {
            "has_contribution": True,
            "n_corrected_rows": len(corr_df),
            "global_wape_on_corrected": c_global["wape"],
            "hybrid_wape_on_corrected": c_hybrid["wape"],
            "pp_reduction": pp_red,
            "rel_reduction_pct": rel_red,
            "correction_mae": corr_mae,
            "correction_rmse": corr_rmse,
            "per_row": per_row_df,
        }

    return {
        "empty": False,
        "overall_global": overall_global,
        "overall_hybrid": overall_hybrid,
        "global_by_horizon": pd.DataFrame(horizon_rows_global),
        "hybrid_by_horizon": pd.DataFrame(horizon_rows_hybrid),
        "river": river_section,
    }


@st.cache_data(ttl=30)
def _load_retailer_snapshot(retailer_id: str, cache_nonce: int) -> dict[str, Any]:
    """Load all workspace tables scoped explicitly by retailer_id and cache_nonce."""
    meta = get_workspace_meta(retailer_id)
    l_status = get_learning_status(retailer_id)
    ws_sales = load_weekly_sales(retailer_id)
    pred_log = load_prediction_log(retailer_id)
    actuals_df = load_actuals(retailer_id)
    eval_hist = load_evaluation_results(retailer_id)
    registry = load_model_registry(retailer_id)
    audit = load_audit_trail(retailer_id)
    return {
        "meta": meta,
        "l_status": l_status,
        "ws_sales": ws_sales,
        "pred_log": pred_log,
        "actuals_df": actuals_df,
        "eval_hist": eval_hist,
        "registry": registry,
        "audit": audit,
    }


def _bump_cache(retailer_id: str) -> None:
    key = f"ws_nonce_{retailer_id}"
    st.session_state[key] = int(st.session_state.get(key, 0)) + 1


def _latest_logged_forecasts(pred_log: pd.DataFrame) -> pd.DataFrame:
    """Pivot latest logged forecasts per product (+1w..+4w) for Demand Forecasts & Risk Analysis."""
    if pred_log.empty:
        return pd.DataFrame()
    latest_run = (
        pred_log.sort_values("log_id")
        .groupby(["product_id", "horizon"], as_index=False)
        .tail(1)
    )
    piv = latest_run.pivot(index="product_id", columns="horizon", values="final_forecast").reset_index()
    piv.columns = ["product_id"] + [f"forecast_week_{int(c)}" for c in piv.columns[1:]]
    meta_cols = (
        latest_run.sort_values("log_id")
        .groupby("product_id", as_index=False)
        .tail(1)[
            [
                "product_id",
                "prediction_week",
                "confidence",
                "model_used",
                "local_model_version",
                "stock_snapshot_units",
                "risk_label",
            ]
        ]
    )
    out = meta_cols.merge(piv, on="product_id", how="left")
    fcst_cols = [c for c in out.columns if c.startswith("forecast_week_")]
    out["forecast_4w_sum"] = out[fcst_cols].sum(axis=1)
    return out.sort_values("forecast_4w_sum", ascending=False).reset_index(drop=True)


def render_retailer_sidebar(config: dict) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Render always-visible workspace selector, creation, and model status in sidebar."""
    workspaces = list_workspaces()
    ws_map = {f"{w['retailer_name']} ({w['retailer_id']})": w["retailer_id"] for w in workspaces}

    with st.sidebar:
        st.subheader("Retailer Workspace")
        if ws_map:
            chosen_label = st.selectbox("Active Workspace", list(ws_map.keys()), key="ws_select")
            retailer_id = ws_map[chosen_label]
        else:
            retailer_id = None
            st.info("No workspaces yet. Create one below.")

        new_name = st.text_input("New Retailer Name", key="ws_new_name")
        if st.button("Create Workspace", key="ws_create_btn") and new_name.strip():
            created = create_workspace(new_name.strip())
            st.session_state["ws_select"] = f"{created['retailer_name']} ({created['retailer_id']})"
            st.rerun()

        if retailer_id is not None:
            nonce = int(st.session_state.get(f"ws_nonce_{retailer_id}", 0))
            snap = _load_retailer_snapshot(retailer_id, nonce)
            status_label, _ = resolve_model_status_label(snap["l_status"], snap["registry"])
            st.markdown(f"**Model Status:** `{status_label}`")
            return retailer_id, status_label, snap

    return None, None, None


def render_retailer_page(
    page_name: str,
    retailer_id: str | None,
    status_label: str | None,
    snap: dict[str, Any] | None,
    config: dict,
    risk_colors: dict,
    risk_badge_fn,
) -> None:
    """Render the selected Retailer Workspace page."""
    if retailer_id is None or snap is None:
        st.info("Create or select a retailer workspace in the sidebar to begin.")
        return

    meta = snap["meta"]
    l_status = snap["l_status"]
    ws_sales = snap["ws_sales"]
    pred_log = snap["pred_log"]
    actuals_df = snap["actuals_df"]
    eval_hist = snap["eval_hist"]
    registry = snap["registry"]
    audit = snap["audit"]
    _, latest_rejected = resolve_model_status_label(l_status, registry)

    # ------------------------------------------------------------------
    # 1. Dashboard Overview (Bento Grid Layout)
    # ------------------------------------------------------------------
    if page_name == RETAILER_PAGES[0]:
        latest_fcst = _latest_logged_forecasts(pred_log)
        n_prods = int(ws_sales["product_id"].nunique()) if not ws_sales.empty else 0
        total_4w_demand = float(latest_fcst["forecast_4w_sum"].sum()) if not latest_fcst.empty else 0.0
        at_risk = (
            int(latest_fcst["risk_label"].isin(["Understock Risk", "Overstock Risk", "Obsolescence Risk"]).sum())
            if not latest_fcst.empty
            else 0
        )

        if ws_sales.empty:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Products in Workspace", 0)
            c2.metric("Weeks of History", 0)
            c3.metric("Next 4-Week Forecast Total", "Not available")
            c4.metric("Products at Risk", "Not available")
            st.info("This workspace has no sales data yet. Go to **2. Upload Sales Data** to upload your CSVs.")
            return

        left_col, right_col = st.columns([1.05, 1.45])

        with left_col:
            ws_plot = ws_sales.copy()
            ws_plot["week"] = pd.to_datetime(ws_plot["week"])
            prod_totals = (
                ws_plot.groupby("product_id", as_index=False)["units_sold"]
                .sum()
                .sort_values("units_sold", ascending=False)
                .head(24)
            )
            fig_tree = px.treemap(
                prod_totals,
                path=["product_id"],
                values="units_sold",
                color="units_sold",
                color_continuous_scale=["#2A3B2E", "#4A6B44", "#969D48", "#F3D34A"],
                title=f"Product Volume Mosaic — {meta['retailer_name']}",
            )
            fig_tree.update_layout(
                margin=dict(t=40, l=8, r=8, b=8),
                height=390,
                paper_bgcolor="#1F2922",
                plot_bgcolor="#1F2922",
                font=dict(color="#F4F6F4"),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_tree, use_container_width=True)

            b_l, b_r = st.columns(2)
            b_l.metric("Weeks of History", l_status["weeks_of_history"])
            b_r.metric("Logged Predictions", len(pred_log))

        with right_col:
            k1, k2, k3 = st.columns(3)
            k1.metric("Products Loaded", n_prods)
            k2.metric("Next 4w Forecast", f"{total_4w_demand:,.1f} units" if not latest_fcst.empty else "Not available")
            k3.metric("At-Risk SKUs", at_risk if not latest_fcst.empty else "Not available")

            # Top 3 Product Readiness Cards
            if not latest_fcst.empty:
                st.markdown("**Top Forecasted Products**")
                top3 = latest_fcst.head(3)
                t_cols = st.columns(3)
                for tc, (_, trow) in zip(t_cols, top3.iterrows()):
                    r_lbl = str(trow.get("risk_label", "Healthy"))
                    tc.markdown(
                        f"""
                        <div class="bento-card">
                            <div style="font-size:0.85rem;color:#9AA89D;">Product</div>
                            <div style="font-size:1.05rem;font-weight:700;margin-bottom:6px;">{trow['product_id']}</div>
                            <div style="font-size:0.9rem;margin-bottom:8px;">4w Forecast: <b>{trow['forecast_4w_sum']:.1f}</b> units</div>
                            {risk_badge_fn(r_lbl)}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Weekly Demand Bar Chart (warm gold/yellow bars matching bento aesthetic)
            agg_w = ws_plot.groupby("week", as_index=False)["units_sold"].sum().sort_values("week").tail(14)
            fig_bar = go.Figure(
                go.Bar(
                    x=agg_w["week"].dt.strftime("%b %d"),
                    y=agg_w["units_sold"],
                    marker_color="#F3D34A",
                    marker_line_width=0,
                    name="Units Sold",
                )
            )
            fig_bar.update_layout(
                title="Recent Weekly Demand (Last 14 Weeks)",
                height=260,
                margin=dict(t=38, l=12, r=12, b=12),
                paper_bgcolor="#1F2922",
                plot_bgcolor="#1F2922",
                font=dict(color="#F4F6F4"),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ------------------------------------------------------------------
    # 2. Upload Sales Data (sales history, stock, reviews)
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[1]:
        st.subheader("Upload Sales Data (History, Reviews & Stock)")
        tpl_dir = resolve_path("app/templates")
        tc1, tc2, tc3 = st.columns(3)
        for cw, fn, lbl in [
            (tc1, "sales_template.csv", "Download Sales Template"),
            (tc2, "reviews_template.csv", "Download Reviews Template"),
            (tc3, "stock_template.csv", "Download Stock Template"),
        ]:
            tp = tpl_dir / fn
            if tp.exists():
                cw.download_button(lbl, data=tp.read_bytes(), file_name=fn, mime="text/csv", key=f"tpl_{retailer_id}_{fn}")

        synonyms = config.get("column_synonyms", {})
        u1, u2, u3 = st.columns(3)
        sf = u1.file_uploader("Sales CSV (required)", type=["csv"], key=f"up_sf_{retailer_id}")
        rf = u2.file_uploader("Reviews CSV (optional)", type=["csv"], key=f"up_rf_{retailer_id}")
        kf = u3.file_uploader("Stock CSV (optional)", type=["csv"], key=f"up_kf_{retailer_id}")

        if sf is None:
            st.info("Upload a sales CSV (and optional reviews/stock CSVs) to clean, merge, and generate forecasts.")
            return

        raw_s, sw, se = read_csv_with_fallback(sf)
        for w in sw:
            st.warning(w)
        for e in se:
            st.error(e)
        if se or raw_s.empty:
            return

        st.dataframe(raw_s.head(10), use_container_width=True, hide_index=True)
        s_cols = list(raw_s.columns)
        s_sugg = auto_suggest_mapping(s_cols, {k: synonyms.get(k, []) for k in ("date", "product_id", "units_sold", "price", "category")})
        mc = st.columns(5)
        smap: dict[str, str | None] = {}
        for cw, fld, req in [(mc[0], "date", True), (mc[1], "product_id", True), (mc[2], "units_sold", True), (mc[3], "price", False), (mc[4], "category", False)]:
            opts = s_cols if req else ["Not available"] + s_cols
            smap[fld] = cw.selectbox(f"{fld}{'*' if req else ''}", opts, index=opts.index(s_sugg[fld]) if s_sugg.get(fld) in opts else 0, key=f"map_{retailer_id}_{fld}")

        dc1, dc2 = st.columns(2)
        dayfirst = dc1.checkbox("Day-first dates (DD/MM/YYYY)", value=False, key=f"df_{retailer_id}")
        neg_pol = dc2.selectbox("Negative units handling", ["drop", "net"], key=f"neg_{retailer_id}")

        mapped_r = None
        if rf is not None:
            raw_r, _, re_err = read_csv_with_fallback(rf)
            if not re_err and not raw_r.empty:
                rc = list(raw_r.columns)
                rs = auto_suggest_mapping(rc, {k: synonyms.get(k, []) for k in ("date", "product_id", "review_text")})
                mapped_r = apply_column_mapping(raw_r, {k: rs[k] for k in ("date", "product_id", "review_text") if rs.get(k)})
        mapped_k = None
        if kf is not None:
            raw_k, _, ke_err = read_csv_with_fallback(kf)
            if not ke_err and not raw_k.empty:
                kc = list(raw_k.columns)
                ks = auto_suggest_mapping(kc, {k: synonyms.get(k, []) for k in ("date", "product_id", "stock_units")})
                mapped_k = apply_column_mapping(raw_k, {k: ks[k] for k in ("date", "product_id", "stock_units") if ks.get(k)})

        chosen = [v for v in smap.values() if v and v != "Not available"]
        dup_map = len(chosen) != len(set(chosen))
        if dup_map:
            st.error("Each sales column can only be mapped once.")

        if st.button("Save to Workspace & Generate Forecasts", type="primary", disabled=dup_map, key=f"btn_pred_{retailer_id}"):
            mapped_s = apply_column_mapping(raw_s, smap)
            with st.spinner("Cleaning, saving, and generating hybrid forecasts..."):
                out = predict(
                    mapped_s,
                    reviews_df=mapped_r,
                    stock_df=mapped_k,
                    mode="general",
                    retailer_id=retailer_id,
                    dayfirst=dayfirst,
                    negative_policy=neg_pol,
                )
                build_learning_table(retailer_id, mode="general")
                _bump_cache(retailer_id)
                st.session_state[f"ws_pred_{retailer_id}"] = out
            if out["errors"]:
                for e in out["errors"]:
                    st.error(e)
            else:
                st.success(f"Forecasted {len(out['results'])} product(s). View results in **3. Demand Forecasts**.")

    # ------------------------------------------------------------------
    # 3. Demand Forecasts (Final Hybrid Forecast)
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[2]:
        st.subheader("Demand Forecasts (Next 4 Weeks)")
        up_out = st.session_state.get(f"ws_pred_{retailer_id}")
        if up_out and not up_out["errors"] and not up_out["results"].empty:
            fcst_df = up_out["results"]
        else:
            fcst_df = _latest_logged_forecasts(pred_log)

        if fcst_df.empty:
            st.info("No demand forecasts available yet. Upload sales history on **2. Upload Sales Data**.")
            return

        display_cols = [
            c
            for c in (
                "product_id",
                "category",
                "last_sales_week",
                "prediction_week",
                "forecast_week_1",
                "forecast_week_2",
                "forecast_week_3",
                "forecast_week_4",
                "forecast_4w_sum",
                "expected_lead_time_demand",
                "confidence",
            )
            if c in fcst_df.columns
        ]
        st.dataframe(fcst_df[display_cols], use_container_width=True, hide_index=True)
        st.download_button(
            "Download Forecasts CSV",
            data=fcst_df[display_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{retailer_id}_demand_forecasts.csv",
            mime="text/csv",
            key=f"dl_fcst_{retailer_id}",
        )

        # Product history + 4-week final forecast chart
        if not ws_sales.empty:
            sel_pid = st.selectbox("Inspect Product Forecast", fcst_df["product_id"].tolist(), key=f"fcst_pid_{retailer_id}")
            prow = fcst_df[fcst_df["product_id"] == sel_pid].iloc[0]
            phist = ws_sales[ws_sales["product_id"] == sel_pid].copy()
            phist["week"] = pd.to_datetime(phist["week"])
            phist = phist.sort_values("week").tail(52)
            if not phist.empty:
                last_w = phist["week"].max()
                fw = [last_w + pd.Timedelta(weeks=h) for h in range(1, 5)]
                fy = [float(prow.get(f"forecast_week_{h}", 0.0)) for h in range(1, 5)]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=phist["week"], y=phist["units_sold"], mode="lines+markers", name="Actual History"))
                fig.add_trace(go.Scatter(x=[last_w] + fw, y=[float(phist["units_sold"].iloc[-1])] + fy, mode="lines+markers", name="Final Forecast (+1w..+4w)", line=dict(dash="dash", color="#d62728")))
                fig.update_layout(title=f"{sel_pid}: Weekly History & Final 4-Week Forecast", height=350)
                st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # 4. Predicted vs Actual (includes actuals upload)
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[3]:
        st.subheader("Predicted vs Actual (Upload Actuals & Compare)")
        synonyms = config.get("column_synonyms", {})
        af = st.file_uploader("Upload Actual Sales CSV*", type=["csv"], key=f"act_file_{retailer_id}")
        if af is not None:
            raw_a, aw, ae = read_csv_with_fallback(af)
            for w in aw:
                st.warning(w)
            for e in ae:
                st.error(e)
            if not ae and not raw_a.empty:
                ac = list(raw_a.columns)
                asugg = auto_suggest_mapping(ac, {k: synonyms.get(k, []) for k in ("date", "product_id", "units_sold")})
                amc = st.columns(3)
                amap = {
                    "date": amc[0].selectbox("date*", ac, index=ac.index(asugg["date"]) if asugg.get("date") in ac else 0, key=f"act_d_{retailer_id}"),
                    "product_id": amc[1].selectbox("product_id*", ac, index=ac.index(asugg["product_id"]) if asugg.get("product_id") in ac else 0, key=f"act_p_{retailer_id}"),
                    "units_sold": amc[2].selectbox("units_sold*", ac, index=ac.index(asugg["units_sold"]) if asugg.get("units_sold") in ac else 0, key=f"act_u_{retailer_id}"),
                }
                dayfirst_a = st.checkbox("Day-first dates", value=False, key=f"act_df_{retailer_id}")
                if st.button("Upload Actuals & Match Predictions", type="primary", key=f"act_btn_{retailer_id}"):
                    mapped_a = apply_column_mapping(raw_a, amap)
                    res_a = upload_actuals_and_evaluate(retailer_id, mapped_a, dayfirst=dayfirst_a)
                    if res_a["errors"]:
                        for e in res_a["errors"]:
                            st.error(e)
                    else:
                        build_learning_table(retailer_id, mode="general")
                        if meta["auto_update"] and get_learning_status(retailer_id)["unlocked"]:
                            train_and_gate_retailer_model(retailer_id)
                        _bump_cache(retailer_id)
                        st.success(f"Matched {res_a['coverage']['matched_rows']} prediction row(s).")
                        st.rerun()

        matched, cov = match_predictions_to_actuals(pred_log, actuals_df, weekly_sales=ws_sales)
        if matched.empty:
            st.info("No matched predictions and actuals yet. Upload actual sales for completed forecast weeks above.")
            return

        h_sel = st.selectbox("Horizon", sorted(matched["horizon"].unique().tolist()), key=f"pva_h_{retailer_id}")
        p_sel = st.selectbox("Product", sorted(matched["product_id"].unique().tolist()), key=f"pva_p_{retailer_id}")
        sub = matched[(matched["horizon"] == h_sel) & (matched["product_id"] == p_sel)].sort_values("target_week_dt")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sub["target_week_dt"], y=sub["actual_units"], mode="lines+markers", name="Actual"))
        fig.add_trace(go.Scatter(x=sub["target_week_dt"], y=sub["global_forecast"], mode="lines+markers", name="Global XGBoost", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=sub["target_week_dt"], y=sub["final_forecast"], mode="lines+markers", name="Final Forecast", line=dict(dash="dot")))
        fig.update_layout(title=f"{p_sel} (+{h_sel}w): Predicted vs Actual", height=350)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sub[["prediction_week", "target_week", "global_forecast", "final_forecast", "actual_units", "local_model_version"]], use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # 5. Inventory Risk Analysis
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[4]:
        st.subheader("Inventory Risk Analysis")
        st.warning(
            "The inventory risk classifier was trained using simulated inventory. "
            "Retailer-specific risk analysis requires uploaded stock data."
        )
        fcst_df = _latest_logged_forecasts(pred_log)
        if fcst_df.empty:
            st.info("No predictions available yet. Upload sales history (with stock CSV) on **2. Upload Sales Data**.")
            return

        with_stock = fcst_df[fcst_df["stock_snapshot_units"].notna() & (fcst_df["risk_label"] != "Stock not provided")].copy()
        if with_stock.empty:
            st.info("No stock snapshots uploaded for the current products. Upload a Stock CSV on **2. Upload Sales Data** to generate risk labels.")
            return

        counts = with_stock["risk_label"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Understock Risk", int(counts.get("Understock Risk", 0)))
        c2.metric("Overstock Risk", int(counts.get("Overstock Risk", 0)))
        c3.metric("Obsolescence Risk", int(counts.get("Obsolescence Risk", 0)))
        c4.metric("Healthy", int(counts.get("Healthy", 0)))

        fig_r = px.bar(
            counts.rename_axis("Risk Label").reset_index(name="Products"),
            x="Risk Label",
            y="Products",
            color="Risk Label",
            color_discrete_map=risk_colors,
            title="Products by Inventory Risk",
        )
        fig_r.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig_r, use_container_width=True)
        st.dataframe(
            with_stock[["product_id", "stock_snapshot_units", "forecast_4w_sum", "risk_label", "confidence"]],
            use_container_width=True,
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # 6. Model Performance (A: Global XGBoost, B: Final Hybrid, C: River Contribution)
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[5]:
        st.subheader("Model Performance (Matched Actual-Sales Observations)")
        ws_for_match = ws_sales.copy()
        if not ws_for_match.empty:
            ws_for_match["week"] = pd.to_datetime(ws_for_match["week"])
            ws_for_match["is_spike"] = flag_spikes_past_only(ws_for_match, group_col="product_id")
        matched, cov = match_predictions_to_actuals(pred_log, actuals_df, weekly_sales=ws_for_match)

        if matched.empty:
            st.info("No matched actual-sales observations yet. Upload actuals on **4. Predicted vs Actual**.")
            return

        perf = compute_performance_tables(matched)
        st.caption(f"All sections below use the exact same **{len(matched)}** matched observation(s) (Coverage: {cov['coverage']:.1%}).")
        if perf["overall_hybrid"]["matched_weeks"] < 8:
            st.warning(f"Only {perf['overall_hybrid']['matched_weeks']} matched week(s) — interpret with caution (< 8 weeks).")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### A. Global XGBoost")
            st.metric("Overall Global WAPE", f"{perf['overall_global']['wape']:.2%}", help=f"n={perf['overall_global']['n_rows']}")
            st.dataframe(perf["global_by_horizon"], use_container_width=True, hide_index=True)

        with col_b:
            st.markdown("### B. Final Hybrid Forecast")
            st.metric("Overall Final WAPE", f"{perf['overall_hybrid']['wape']:.2%}", help=f"n={perf['overall_hybrid']['n_rows']}")
            st.dataframe(perf["hybrid_by_horizon"], use_container_width=True, hide_index=True)

        st.markdown("### C. River Contribution")
        river_sec = perf["river"]
        if not river_sec["has_contribution"]:
            st.info("No River contribution yet (no matched observations were scored with an approved River correction).")
        else:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Corrected Observations", river_sec["n_corrected_rows"])
            r2.metric("Error Reduction (pp)", f"{river_sec['pp_reduction']:+.2f} pp")
            r3.metric("Relative Reduction", f"{river_sec['rel_reduction_pct']:+.2f}%")
            r4.metric("River Correction MAE", f"{river_sec['correction_mae']:.4f}")
            st.dataframe(river_sec["per_row"], use_container_width=True, hide_index=True)

        # Segment error breakdown & flags
        with st.expander("Segment Error Breakdowns & Weak-Spot Flags"):
            segs = compute_segment_breakdowns(matched, weekly_sales=ws_for_match)
            flags = compute_flags_and_alerts(matched, cov, config)
            for a in flags["alerts"]:
                st.warning(a)
            if not segs.empty:
                seg_t = st.selectbox("Segment", segs["segment_type"].unique().tolist(), key=f"perf_seg_{retailer_id}")
                st.dataframe(segs[segs["segment_type"] == seg_t], use_container_width=True, hide_index=True)
            if not flags["weak_products"].empty:
                st.dataframe(flags["weak_products"], use_container_width=True, hide_index=True)
            risk_chk = evaluate_real_risk_outcomes(pred_log, actuals_df, ws_for_match, config)
            if not risk_chk.empty:
                st.markdown("**Real-Outcome Risk-Label Check (8-Week Window)**")
                st.dataframe(risk_chk, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # 7. Continuous Learning
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[6]:
        st.subheader("Continuous Learning (River Adaptive Random Forest)")
        st.write(
            "When you upload actual sales, the system matches them to past predictions and builds a retailer-specific "
            "learning table. Once unlocked, **River `ARFRegressor`** learns scale-free log-ratio corrections to Global XGBoost "
            "and is promoted only if it beats the current champion on a held-out window."
        )
        st.markdown(f"**Current Status:** `{status_label}`")
        if latest_rejected is not None and l_status.get("active_model") is not None:
            st.info(f"Note: A newer candidate (`{latest_rejected['version']}`) was rejected by the gate: {latest_rejected['gate_reason']}")

        p1, p2, p3 = st.columns(3)
        p1.progress(min(1.0, l_status["weeks_of_history"] / max(1, l_status["required_weeks"])), text=f"Weeks: {l_status['weeks_of_history']} / {l_status['required_weeks']}")
        p2.progress(min(1.0, l_status["products_with_min_weeks"] / max(1, l_status["required_products"])), text=f"Products >=26w: {l_status['products_with_min_weeks']} / {l_status['required_products']}")
        p3.progress(min(1.0, l_status["min_rows_per_horizon"] / max(1, l_status["required_rows_per_horizon"])), text=f"Rows/horizon: {l_status['min_rows_per_horizon']} / {l_status['required_rows_per_horizon']}")

        if st.button("Update Retailer Model (River ARF)", type="primary", key=f"cl_upd_{retailer_id}"):
            res = train_and_gate_retailer_model(retailer_id)
            _bump_cache(retailer_id)
            if res.get("promoted"):
                st.success(res["reason"])
            else:
                st.warning(res.get("reason", "Update skipped."))
            st.rerun()

        if not eval_hist.empty:
            overall_hist = eval_hist[eval_hist["segment_type"] == "overall"].copy()
            fig_imp = px.line(overall_hist, x="evaluated_at", y="wape", markers=True, title="Evaluation WAPE Over Time")
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("No evaluation cycles recorded yet.")

    # ------------------------------------------------------------------
    # 8. Model Versions & Logs
    # ------------------------------------------------------------------
    elif page_name == RETAILER_PAGES[7]:
        st.subheader("Model Versions, Rollback & Audit Logs")
        auto_val = st.checkbox("Automatic updates after actuals upload (off by default)", value=bool(meta["auto_update"]), key=f"auto_{retailer_id}")
        if auto_val != bool(meta["auto_update"]):
            set_auto_update(retailer_id, auto_val)
            _bump_cache(retailer_id)
            st.rerun()

        if not registry.empty:
            st.markdown("**Retailer Model Registry**")
            st.dataframe(registry, use_container_width=True, hide_index=True)
            rb_ver = st.selectbox("Rollback to Version", registry["version"].tolist(), key=f"rb_ver_{retailer_id}")
            if st.button("Rollback to Selected Version", key=f"rb_btn_{retailer_id}"):
                rollback_model_version(retailer_id, rb_ver)
                _bump_cache(retailer_id)
                st.success(f"Restored `{rb_ver}` as active.")
                st.rerun()
        else:
            st.info("No retailer-specific River versions registered yet.")

        st.markdown("**Prediction Log (Append-Only)**")
        if pred_log.empty:
            st.info("No predictions logged yet.")
        else:
            st.dataframe(pred_log.tail(100), use_container_width=True, hide_index=True)

        st.markdown("**Upload Audit Trail**")
        if audit.empty:
            st.info("No uploads recorded yet.")
        else:
            st.dataframe(audit.head(30), use_container_width=True, hide_index=True)

        b1, b2 = st.columns(2)
        b1.download_button(
            "Export Workspace Backup (.zip)",
            data=export_workspace_zip(retailer_id),
            file_name=f"{retailer_id}_backup.zip",
            mime="application/zip",
            key=f"zip_{retailer_id}",
        )
        if b2.checkbox("Confirm delete workspace", key=f"del_chk_{retailer_id}"):
            if b2.button("Delete My Workspace", type="primary", key=f"del_btn_{retailer_id}"):
                delete_workspace(retailer_id)
                st.success("Workspace deleted.")
                st.rerun()
