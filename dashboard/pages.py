"""
dashboard/pages.py — All 10 pages of the Tax Pulse Streamlit Dashboard,
faithfully modeled on the uploaded reference screenshots and powered strictly
by real data from Datasets 1–6 (plus Combined) and real T-GNN model outputs.
"""

import html
import json
import os
import time
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    ALLOWED_DATASET_IDS,
    DATA_ROOT,
    DATASET_DISPLAY_NAMES,
    DEFAULT_SETTINGS,
    METRICS_DIR,
    PALETTE,
    REPORTS_DIR,
    save_settings,
)
from dashboard.utils import (
    build_category_donut,
    build_cycle_graph_figure,
    build_ego_graph_figure,
    build_global_graph_figure,
    build_loss_curve_chart,
    build_trend_chart,
    cached_comparison_summary,
    cached_discover_datasets,
    cached_load_artifacts,
    cached_raw_dataset,
    cached_schema_reports,
    clear_artifact_caches,
    fmt_metric,
    format_inr,
    format_inr_compact,
    risk_badge_html,
    risk_tier,
)
from dataset_loader import load_summary_csv
from pipeline import train_and_evaluate_dataset
from reports import build_csv_bytes, generate_pdf_report, save_report_file


def _render_header(title: str, subtitle: str, badge_text: str, badge_cls: str = "gs-pill-teal", right_html: str = ""):
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:14px;flex-wrap:wrap;">
          <div>
            <div class="gs-page-title">{html.escape(title)}
              <span class="gs-pill {badge_cls}">{html.escape(badge_text)}</span>
            </div>
            <p class="gs-page-sub">{html.escape(subtitle)}</p>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, sub: str, icon: str = "", val_cls: str = "") -> str:
    return (
        f'<div class="gs-kpi">'
        f'  <div class="gs-kpi-top">'
        f'    <div class="gs-kpi-label">{html.escape(label)}</div>'
        f'    <div class="gs-kpi-icon">{icon}</div>'
        f'  </div>'
        f'  <div class="gs-kpi-val {val_cls}">{html.escape(value)}</div>'
        f'  <div class="gs-kpi-sub">{html.escape(sub)}</div>'
        f'</div>'
    )


def _date_range_label(df_inv: pd.DataFrame) -> str:
    if df_inv.empty or "timestamp" not in df_inv.columns:
        return "—"
    dt = pd.to_datetime(df_inv["timestamp"], errors="coerce").dropna()
    if dt.empty:
        return "—"
    return f"{dt.min().strftime('%d %b %Y')} – {dt.max().strftime('%d %b %Y')}"


def _status_badge(artifacts: Dict[str, Any], dataset_id: str):
    label = DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)
    if artifacts["has_predictions"]:
        return f"● {label} • Evaluated T-GNN", "gs-pill-teal"
    return f"● {label} • Awaiting Training", "gs-pill-amber"


# ─────────────────────────────────────────────────────────────────────────────
# 1. OVERVIEW PAGE  (Reference Image 1)
# ─────────────────────────────────────────────────────────────────────────────
def render_overview(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    df_comp = artifacts["df_comp"]
    df_inv = artifacts["df_inv"]
    cycles = artifacts["cycles"]
    metrics = artifacts["metrics"]
    has_pred = artifacts["has_predictions"]
    th = settings["risk_thresholds"]

    badge_txt, badge_cls = _status_badge(artifacts, dataset_id)
    updated_str = metrics.get("trained_at", "Not trained yet")
    right_pills = (
        f'<span class="gs-meta-pill">📅 {_date_range_label(df_inv)}</span>'
        f'<span class="gs-meta-pill">🕒 {html.escape(str(updated_str))}</span>'
    )
    _render_header(
        "GST Fraud Intelligence Dashboard",
        "Monitor GST transactions and identify suspicious trading behaviour across temporal invoice graphs.",
        badge_txt,
        badge_cls,
        right_pills,
    )

    if not has_pred:
        st.markdown(
            '<div class="gs-notice">ℹ️ T-GNN training has not yet been executed for this dataset. '
            'Ground-truth counts are shown below; visit <b>Dataset Management</b> to train and generate real model predictions.</div>',
            unsafe_allow_html=True,
        )

    total_companies = len(df_comp)
    total_invoices = len(df_inv)
    gt_fraud = int(df_inv["is_fraud"].sum()) if "is_fraud" in df_inv.columns else 0
    gt_shells = int(df_comp["is_shell"].sum()) if "is_shell" in df_comp.columns else 0
    gt_legit = total_invoices - gt_fraud

    if has_pred and "pred_label" in df_inv.columns:
        flagged_tx = int((df_inv["pred_label"] == 1).sum())
        high_risk_entities = int((df_comp["shell_prob"] >= th["high"]).sum())
        susp_nets = int(sum(1 for c in cycles if c.get("is_suspicious")))
        susp_sub = f"{flagged_tx / max(total_invoices, 1) * 100:.2f}% model flag rate • {gt_fraud} GT fraud"
        hr_sub = f"Shell score ≥ {th['high']:.2f} • {gt_shells} GT shells"
        cyc_sub = f"Model-flagged ({len(cycles)} total cycles)"
    else:
        flagged_tx = gt_fraud
        high_risk_entities = gt_shells
        susp_nets = 0
        susp_sub = f"{gt_fraud / max(total_invoices, 1) * 100:.2f}% ground-truth rate"
        hr_sub = f"{gt_shells} ground-truth shell entities"
        cyc_sub = "Run T-GNN to score cycles"

    # Row of 5 KPI cards (matching Image 1)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(_kpi_card("TOTAL REGISTERED ENTITIES", f"{total_companies:,}", f"Active GSTINs ({gt_shells:,} GT shells)", "🏢"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("TOTAL INVOICES ANALYSED", f"{total_invoices:,}", f"{gt_legit:,} legitimate • {gt_fraud:,} fraud GT", "🧾"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("SUSPICIOUS TRANSACTIONS", f"{flagged_tx:,}", susp_sub, "⚠️", "gs-kpi-val-red"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("HIGH-RISK ENTITIES", f"{high_risk_entities:,}", hr_sub, "🛡️"), unsafe_allow_html=True)
    c5.markdown(_kpi_card("CIRCULAR NETWORKS", f"{susp_nets:,}", cyc_sub, "🕸️"), unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Middle row: Fraud Detection Trend (65%) + Fraud Category Distribution (35%)
    left_m, right_m = st.columns([1.75, 1.0], gap="medium")
    with left_m:
        with st.container(border=True):
            trend_sub = "Normal vs. model-flagged suspicious invoices over time" if has_pred else "Normal vs. ground-truth fraud invoices over time"
            st.markdown(f'<div class="gs-card-title">Fraud Detection Trend</div><div class="gs-card-sub">{trend_sub}</div>', unsafe_allow_html=True)
            st.plotly_chart(build_trend_chart(df_inv, use_predictions=has_pred), width="stretch", config={"displayModeBar": False})
    with right_m:
        with st.container(border=True):
            st.markdown(
                f'<div class="gs-card-title">Fraud Category Distribution</div>'
                f'<div class="gs-card-sub">Ground-truth breakdown of {gt_fraud:,} fraudulent invoices</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(build_category_donut(df_inv), width="stretch", config={"displayModeBar": False})

    # Bottom row: Entity Risk Distribution (35%) + Recent Suspicious Activity (65%)
    left_b, right_b = st.columns([1.0, 1.85], gap="medium")
    with left_b:
        with st.container(border=True):
            st.markdown(
                '<div class="gs-card-title">Entity Risk Distribution</div>'
                '<div class="gs-card-sub">GSTINs grouped by T-GNN shell risk tier</div>',
                unsafe_allow_html=True,
            )
            if has_pred and "shell_prob" in df_comp.columns:
                sp = df_comp["shell_prob"].astype(float)
                low_c = int((sp < th["medium"]).sum())
                med_c = int(((sp >= th["medium"]) & (sp < th["high"])).sum())
                hi_c = int(((sp >= th["high"]) & (sp < th["critical"])).sum())
                crit_c = int((sp >= th["critical"]).sum())
                tot_n = max(len(sp), 1)
                bars = [
                    (f"Low Risk (0.00 – {th['medium'] - 0.01:.2f})", low_c, "#0d9488"),
                    (f"Medium Risk ({th['medium']:.2f} – {th['high'] - 0.01:.2f})", med_c, "#c2410c"),
                    (f"High Risk ({th['high']:.2f} – {th['critical'] - 0.01:.2f})", hi_c, "#dc2626"),
                    (f"Critical Risk ({th['critical']:.2f} – 1.00)", crit_c, "#7f1d1d"),
                ]
                bars_html = ""
                for lbl, cnt, col in bars:
                    pct = max((cnt / tot_n) * 100.0, 1.5 if cnt > 0 else 0.0)
                    bars_html += (
                        f'<div class="gs-bar-row">'
                        f'  <div class="gs-bar-meta"><span>{lbl}</span><span>{cnt:,}</span></div>'
                        f'  <div class="gs-bar-track"><div class="gs-bar-fill" style="width:{pct:.1f}%;background:{col};"></div></div>'
                        f'</div>'
                    )
                st.markdown(bars_html, unsafe_allow_html=True)
                st.markdown(
                    '<div style="font-size:0.71rem;color:#64748b;margin-top:12px;">'
                    'Scores reflect temporal graph anomaly signals, not confirmed legal findings.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Run T-GNN on this dataset to view entity risk tier distribution.")

    with right_b:
        with st.container(border=True):
            h1, h2 = st.columns([3, 1])
            with h1:
                st.markdown(
                    '<div class="gs-card-title">Recent Suspicious Activity</div>'
                    '<div class="gs-card-sub">Latest high-risk invoices awaiting investigator triage</div>',
                    unsafe_allow_html=True,
                )
            with h2:
                if st.button("View all flagged →", key="ov_view_flagged"):
                    st.session_state["nav_page"] = "Fraud Detection"
                    st.rerun()

            if has_pred and "pred_prob" in df_inv.columns:
                recent = df_inv[df_inv["pred_label"] == 1].sort_values(["timestamp", "pred_prob"], ascending=[False, False]).head(6)
                if recent.empty:
                    recent = df_inv.sort_values("pred_prob", ascending=False).head(6)
            else:
                recent = df_inv[df_inv["is_fraud"] == 1].sort_values("timestamp", ascending=False).head(6)

            rows_html = ""
            for _, r in recent.iterrows():
                score_val = float(r.get("pred_prob", 0.0)) if has_pred else None
                score_html = risk_badge_html(score_val, th, show_tier=False) if score_val is not None else '<span class="gs-pill gs-pill-slate">GT</span>'
                cat_lbl = str(r.get("fraud_category", "Normal")).replace("_", " ")
                rows_html += (
                    f"<tr>"
                    f"<td class='gs-mono'><b>{html.escape(str(r['invoice_no']))}</b></td>"
                    f"<td class='gs-mono'>{html.escape(str(r['seller_gstin']))}</td>"
                    f"<td class='gs-mono'>{html.escape(str(r['buyer_gstin']))}</td>"
                    f"<td><b>{format_inr(r['total_amount'])}</b></td>"
                    f"<td>{html.escape(cat_lbl)}</td>"
                    f"<td>{score_html}</td>"
                    f"</tr>"
                )
            st.markdown(
                f"<table class='gs-table'><thead><tr>"
                f"<th>Invoice ID</th><th>Seller GSTIN</th><th>Buyer GSTIN</th>"
                f"<th>Amount</th><th>Category (GT)</th><th>Risk Score</th>"
                f"</tr></thead><tbody>{rows_html}</tbody></table>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATASET MANAGEMENT PAGE  (Required by Section 6B)
# ─────────────────────────────────────────────────────────────────────────────
def render_dataset_management(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    _render_header(
        "Dataset Management & Schema Verification",
        "Manage all six local datasets inside data set 6, inspect schema compatibility, preview records, and run T-GNN training.",
        f"Active: {DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}",
        "gs-pill-teal",
        f'<span class="gs-meta-pill">📁 data set 6 (Datasets 1–6 only)</span>',
    )

    reports = cached_schema_reports(DATA_ROOT)
    comp_df = cached_comparison_summary()
    trained_ids = set(comp_df["dataset_id"].tolist()) if not comp_df.empty else set()

    st.markdown(
        '<div class="gs-notice">ℹ️ <b>Source Preservation Policy:</b> Original CSV files inside <code>data set 6/</code> '
        'are opened strictly read-only. Dataset 7 is not used anywhere. Schema normalization maps '
        '<code>companies.csv</code>/<code>invoices.csv</code> and <code>Circular_Trading</code> labels cleanly in memory. '
        'Notice that each folder\'s <code>metadata.json</code> contains a shifted internal label '
        '(<code>dataset_02</code>–<code>dataset_07</code> inside folders <code>dataset_01</code>–<code>dataset_06</code>), '
        'while <code>summary.csv</code> matches the folder names.</div>',
        unsafe_allow_html=True,
    )

    # 6 Dataset cards (2 rows of 3)
    for row_start in [0, 3]:
        cols = st.columns(3, gap="medium")
        for idx, col in enumerate(cols):
            r_idx = row_start + idx
            if r_idx >= len(reports):
                continue
            rep = reports[r_idx]
            ds_id = rep["dataset_id"]
            is_active = (dataset_id == ds_id)
            is_trained = (ds_id in trained_ids)
            with col:
                with st.container(border=True):
                    top_badge = "ACTIVE" if is_active else ("EVALUATED" if is_trained else "READY")
                    top_cls = "gs-pill-teal" if is_active else ("gs-pill-navy" if is_trained else "gs-pill-amber")
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
                        f'  <span style="font-size:0.98rem;font-weight:700;color:#0f172a;">{rep["display_name"]}</span>'
                        f'  <span class="gs-pill {top_cls}">{top_badge}</span>'
                        f'</div>'
                        f'<div style="font-size:0.75rem;color:#64748b;margin-bottom:8px;">'
                        f'  Folder: <code>{ds_id}</code> • Seed: {rep["metadata_seed"]}'
                        f'</div>'
                        f'<div style="font-size:0.78rem;line-height:1.65;color:#1e293b;">'
                        f'  Companies: <b>{rep["company_rows"]:,}</b> &nbsp;|&nbsp; Invoices: <b>{rep["invoice_rows"]:,}</b><br>'
                        f'  Fraud: <b style="color:#b91c1c;">{rep["fraud_count"]}</b> ({rep["fraud_rate"]*100:.2f}%) &nbsp;|&nbsp; Shells: <b>{rep["shell_count"]}</b><br>'
                        f'  Missing: <b>{rep["company_nulls"] + rep["invoice_nulls"]}</b> &nbsp;|&nbsp; Dupes: <b>{rep["company_dup_gstin"] + rep["invoice_dup_no"]}</b><br>'
                        f'  Schema: <span style="color:#0f766e;font-weight:600;">{rep["compatibility"]}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(f"Select {rep['display_name']}", key=f"sel_{ds_id}", width="stretch", type="primary" if is_active else "secondary"):
                        st.session_state["active_dataset"] = ds_id
                        st.rerun()

    # Combined mode card + Train / Evaluate trigger
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        c1, c2, c3 = st.columns([2.2, 1.0, 1.0])
        with c1:
            st.markdown(
                '<div class="gs-card-title">Mode B: Combined Multi-Dataset Analysis (Datasets 1–6)</div>'
                '<div class="gs-card-sub">Isolated namespaces (<code>dataset_XX::gstin</code>, <code>dataset_XX::invoice_no</code>) '
                'prevent entity/invoice collisions. Chronological 65/15/20 splits are computed independently inside each dataset before merging.</div>',
                unsafe_allow_html=True,
            )
        with c2:
            if st.button("Select Combined (1–6)", width="stretch", type="primary" if dataset_id == "combined" else "secondary"):
                st.session_state["active_dataset"] = "combined"
                st.rerun()
        with c3:
            epochs_to_run = st.number_input("Epochs", min_value=5, max_value=100, value=int(settings.get("default_epochs", 35)), step=5, label_visibility="collapsed")

        btn_col1, btn_col2, _ = st.columns([1.4, 1.4, 2.0])
        with btn_col1:
            if st.button(f"Run T-GNN on {DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}", type="primary", width="stretch"):
                pbar = st.progress(0.0, text="Initializing T-GNN pipeline...")
                def _cb(frac, msg):
                    pbar.progress(min(max(frac, 0.0), 1.0), text=msg)
                with st.spinner(f"Training existing T-GNN model on {DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}..."):
                    train_and_evaluate_dataset(
                        dataset_id=dataset_id,
                        epochs=int(epochs_to_run),
                        data_root=DATA_ROOT,
                        risk_threshold_cycles=float(settings["risk_thresholds"]["medium"]),
                        max_cycles=int(settings.get("max_cycles", 60)),
                        progress_cb=_cb,
                    )
                pbar.empty()
                clear_artifact_caches()
                st.success(f"Completed training, evaluation, and artifact export for {DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}.")
                st.rerun()
        with btn_col2:
            if st.button("Refresh Schema & Cache", width="stretch"):
                cached_schema_reports.clear()
                clear_artifact_caches()
                st.rerun()

    # Schema Comparison Report Table
    with st.container(border=True):
        st.markdown(
            '<div class="gs-card-title">Schema Comparison Report (All Six Datasets)</div>'
            '<div class="gs-card-sub">Comparing raw CSV schemas against legacy T-GNN expectations</div>',
            unsafe_allow_html=True,
        )
        schema_rows = []
        for rep in reports:
            schema_rows.append({
                "Dataset": rep["display_name"],
                "Folder": rep["dataset_id"],
                "Companies Schema": f"{len(rep['company_columns'])} cols ({', '.join(rep['company_columns'][:3])}...)",
                "Invoices Schema": f"{len(rep['invoice_columns'])} cols ({', '.join(rep['invoice_columns'][:3])}...)",
                "Internal meta.json": rep["metadata_internal_label"],
                "Nulls / Dupes": f"{rep['company_nulls']+rep['invoice_nulls']} / {rep['company_dup_gstin']+rep['invoice_dup_no']}",
                "GST Amt Mismatches": rep["gst_amount_mismatches"],
                "Differences": "; ".join(rep["differences"]) if rep["differences"] else "None",
                "Compatibility": rep["compatibility"],
            })
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    # Preview records for active dataset
    with st.container(border=True):
        st.markdown(
            f'<div class="gs-card-title">Record Preview — {DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}</div>'
            f'<div class="gs-card-sub">Showing actual rows from loaded dataset</div>',
            unsafe_allow_html=True,
        )
        t1, t2, t3 = st.tabs(["Companies CSV", "Invoices CSV", "summary.csv"])
        with t1:
            st.dataframe(artifacts["df_comp"].head(25), width="stretch", hide_index=True)
        with t2:
            st.dataframe(artifacts["df_inv"].head(25), width="stretch", hide_index=True)
        with t3:
            sdf = load_summary_csv(DATA_ROOT)
            if not sdf.empty:
                st.dataframe(sdf, width="stretch", hide_index=True)
            else:
                st.info("summary.csv not found in data set 6.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FRAUD DETECTION QUEUE  (Reference Image 2)
# ─────────────────────────────────────────────────────────────────────────────
def render_fraud_detection(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    df_inv = artifacts["df_inv"]
    df_comp = artifacts["df_comp"]
    has_pred = artifacts["has_predictions"]
    th = settings["risk_thresholds"]

    badge_txt, badge_cls = _status_badge(artifacts, dataset_id)
    _render_header(
        "Fraud Detection Queue",
        "Investigate T-GNN flagged invoices, inspect temporal graph signals, and compare model predictions with ground truth.",
        badge_txt,
        badge_cls,
    )

    if not has_pred:
        st.warning("No model predictions found for this dataset yet. Go to **Dataset Management** and run T-GNN training first.")
        return

    # Filter bar card (matching Image 2)
    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([2.0, 1.0, 1.2, 1.1, 0.7])
        with f1:
            search_q = st.text_input("Search Invoice ID or GSTIN", placeholder="e.g. S02INV0000 or SYN...", key="fd_search")
        with f2:
            risk_filter = st.selectbox("Risk Level", ["All Levels", "Critical", "High", "Medium", "Low"], key="fd_risk")
        with f3:
            cats = ["All Categories"] + sorted(df_inv["fraud_category"].dropna().astype(str).unique().tolist())
            cat_filter = st.selectbox("Actual Category (GT)", cats, key="fd_cat")
        with f4:
            split_filter = st.selectbox("Split", ["All Splits", "test", "val", "train"], key="fd_split")
        with f5:
            sort_by = st.selectbox("Sort", ["Risk ↓", "Amount ↓", "Latest"], key="fd_sort")

    fdf = df_inv.copy()
    if search_q:
        q = search_q.strip().lower()
        fdf = fdf[
            fdf["invoice_no"].astype(str).str.lower().str.contains(q)
            | fdf["seller_gstin"].astype(str).str.lower().str.contains(q)
            | fdf["buyer_gstin"].astype(str).str.lower().str.contains(q)
        ]
    if risk_filter != "All Levels":
        fdf = fdf[fdf["pred_prob"].apply(lambda x: risk_tier(x, th)[0]) == risk_filter]
    if cat_filter != "All Categories":
        fdf = fdf[fdf["fraud_category"] == cat_filter]
    if split_filter != "All Splits":
        fdf = fdf[fdf["split"] == split_filter]

    if sort_by == "Risk ↓":
        fdf = fdf.sort_values("pred_prob", ascending=False)
    elif sort_by == "Amount ↓":
        fdf = fdf.sort_values("total_amount", ascending=False)
    else:
        fdf = fdf.sort_values("timestamp", ascending=False)

    st.markdown(
        '<div class="gs-notice">ℹ️ Model risk scores are probabilistic indicators from T-GNN inference and do not constitute '
        'a confirmed legal finding of fraud. <b>Predicted</b> (model output) and <b>Actual</b> (ground-truth label) are shown separately.</div>',
        unsafe_allow_html=True,
    )

    exp_col, _ = st.columns([1.4, 3.6])
    with exp_col:
        st.download_button(
            "⬇ Export Filtered Queue (CSV)",
            data=build_csv_bytes(fdf.head(2000)),
            file_name=f"{dataset_id}_fraud_queue.csv",
            mime="text/csv",
            type="primary",
        )

    left, right = st.columns([1.75, 1.0], gap="medium")
    reviewed = st.session_state.setdefault("reviewed_invoices", set())

    with left:
        with st.container(border=True):
            page_size = 15
            total_rows = len(fdf)
            max_page = max(1, (total_rows + page_size - 1) // page_size)
            page_num = st.number_input("Page", min_value=1, max_value=max_page, value=1, step=1, label_visibility="collapsed")
            start = (page_num - 1) * page_size
            view = fdf.iloc[start : start + page_size]

            rows_html = ""
            for _, r in view.iterrows():
                pred_lbl = "Fraud" if r["pred_label"] == 1 else "Normal"
                pred_cls = "gs-pill-red" if r["pred_label"] == 1 else "gs-pill-teal"
                act_lbl = "Fraud" if r["is_fraud"] == 1 else "Normal"
                act_cls = "gs-pill-navy" if r["is_fraud"] == 1 else "gs-pill-slate"
                rev_tag = "✓ Reviewed" if r["invoice_no"] in reviewed else str(r.get("pred_status", ""))
                rows_html += (
                    f"<tr>"
                    f"<td class='gs-mono'><b>{html.escape(str(r['invoice_no']))}</b><br><span style='color:#94a3b8;font-size:0.65rem;'>{r.get('split','')}</span></td>"
                    f"<td class='gs-mono'>{html.escape(str(r['seller_gstin']))}<br><span style='color:#94a3b8;'>→ {html.escape(str(r['buyer_gstin']))}</span></td>"
                    f"<td><b>{format_inr(r['total_amount'])}</b></td>"
                    f"<td>{str(r['timestamp'])[:10]}</td>"
                    f"<td>{risk_badge_html(r['pred_prob'], th)}</td>"
                    f"<td><span class='gs-pill {pred_cls}'>{pred_lbl}</span></td>"
                    f"<td><span class='gs-pill {act_cls}'>{act_lbl}</span></td>"
                    f"<td style='font-size:0.71rem;color:#475569;'>{html.escape(rev_tag)}</td>"
                    f"</tr>"
                )
            st.markdown(
                f"<table class='gs-table'><thead><tr>"
                f"<th>Invoice ID</th><th>Seller → Buyer</th><th>Amount</th><th>Date</th>"
                f"<th>Risk Score</th><th>Predicted</th><th>Actual (GT)</th><th>Status</th>"
                f"</tr></thead><tbody>{rows_html}</tbody></table>"
                f"<div style='font-size:0.73rem;color:#64748b;margin-top:8px;'>Showing {start+1 if total_rows else 0}–{min(start+page_size, total_rows)} of {total_rows:,} records (Page {page_num}/{max_page})</div>",
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            if fdf.empty:
                st.info("No matching invoices.")
            else:
                inv_options = fdf.head(50)["invoice_no"].astype(str).tolist()
                sel_inv = st.selectbox("Inspect Transaction", inv_options, key="fd_inspect_sel")
                row = fdf[fdf["invoice_no"].astype(str) == sel_inv].iloc[0]
                tier, pill_cls = risk_tier(row["pred_prob"], th)

                comp_map = df_comp.set_index("entity_key").to_dict("index") if "entity_key" in df_comp.columns else {}
                s_info = comp_map.get(str(row.get("seller_key", row["seller_gstin"])), {})
                b_info = comp_map.get(str(row.get("buyer_key", row["buyer_gstin"])), {})

                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                    f'  <span style="font-size:0.70rem;font-weight:700;color:#64748b;text-transform:uppercase;">Transaction Investigation</span>'
                    f'  <span class="gs-pill {pill_cls}">{row["pred_prob"]:.2f} • {tier}</span>'
                    f'</div>'
                    f'<div style="font-size:1.15rem;font-weight:800;color:#0f172a;margin-bottom:10px;">{html.escape(sel_inv)}</div>'
                    f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px;">'
                    f'  <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:8px;">'
                    f'    <div style="font-size:0.66rem;color:#64748b;">Invoice Value</div>'
                    f'    <div style="font-size:0.95rem;font-weight:700;">{format_inr(row["total_amount"])}</div>'
                    f'  </div>'
                    f'  <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:8px;">'
                    f'    <div style="font-size:0.66rem;color:#64748b;">Model Prediction</div>'
                    f'    <div style="font-size:0.95rem;font-weight:700;color:{"#b91c1c" if row["pred_label"]==1 else "#0f766e"};">{"Suspicious" if row["pred_label"]==1 else "Normal"}</div>'
                    f'  </div>'
                    f'</div>'
                    f'<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;margin:6px 0 4px;">Counterparties</div>'
                    f'<div style="border:1px solid #e2e8f0;border-radius:8px;padding:7px 9px;margin-bottom:6px;font-size:0.75rem;">'
                    f'  <b>Seller:</b> <span class="gs-mono">{row["seller_gstin"]}</span><br>'
                    f'  <span style="color:#64748b;">{html.escape(str(s_info.get("company_name","—")))} ({html.escape(str(s_info.get("business_type","—")))}) • Comp {s_info.get("compliance_score","—")}</span>'
                    f'</div>'
                    f'<div style="border:1px solid #e2e8f0;border-radius:8px;padding:7px 9px;margin-bottom:8px;font-size:0.75rem;">'
                    f'  <b>Buyer:</b> <span class="gs-mono">{row["buyer_gstin"]}</span><br>'
                    f'  <span style="color:#64748b;">{html.escape(str(b_info.get("company_name","—")))} ({html.escape(str(b_info.get("business_type","—")))}) • Comp {b_info.get("compliance_score","—")}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Real supporting signals derived from actual record values
                signals = []
                if int(row["has_eway_bill"]) == 0:
                    signals.append("Missing mandatory e-Way Bill on invoice")
                if float(row.get("gst_discrepancy", 0)) > 0.05:
                    signals.append(f"GST tax discrepancy detected ({format_inr(row['gst_discrepancy'], 2)})")
                if float(s_info.get("shell_prob", 0)) >= th["medium"]:
                    signals.append(f"Seller flagged with elevated shell risk ({s_info.get('shell_prob',0):.2f})")
                if float(b_info.get("shell_prob", 0)) >= th["medium"]:
                    signals.append(f"Buyer flagged with elevated shell risk ({b_info.get('shell_prob',0):.2f})")
                signals.append(f"Ground-truth label: {'Fraud' if row['is_fraud']==1 else 'Normal'} ({str(row['fraud_category']).replace('_',' ')})")
                sig_html = "".join(f"<li>{html.escape(s)}</li>" for s in signals)
                st.markdown(
                    f'<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;margin:6px 0 4px;">Supporting Signals</div>'
                    f'<ul style="font-size:0.76rem;color:#334155;padding-left:18px;margin-top:2px;">{sig_html}</ul>',
                    unsafe_allow_html=True,
                )

                # Connected temporal chain around seller/buyer
                rel = df_inv[
                    (df_inv["seller_key"] == row.get("seller_key", row["seller_gstin"]))
                    | (df_inv["buyer_key"] == row.get("seller_key", row["seller_gstin"]))
                ].sort_values("timestamp").tail(4)
                chain_lines = [
                    f"{str(cr['timestamp'])[11:16]} • {str(cr['seller_gstin'])[:8]}.. → {str(cr['buyer_gstin'])[:8]}.. ({format_inr_compact(cr['total_amount'])})"
                    for _, cr in rel.iterrows()
                ]
                st.markdown(
                    '<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;margin:8px 0 4px;">Connected Temporal Chain</div>'
                    f'<div class="gs-chain-box">{"<br>".join(chain_lines)}</div>',
                    unsafe_allow_html=True,
                )

                b1, b2 = st.columns(2)
                with b1:
                    if st.button("Inspect Graph Cycle", type="primary", width="stretch", key="fd_go_cyc"):
                        st.session_state["nav_page"] = "Circular Trading Networks"
                        st.rerun()
                with b2:
                    if st.button("Mark Reviewed", width="stretch", key="fd_mark_rev"):
                        reviewed.add(sel_inv)
                        st.success("Marked reviewed.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. CIRCULAR TRADING NETWORKS  (Reference Image 3)
# ─────────────────────────────────────────────────────────────────────────────
def render_circular_trading(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    cycles = artifacts["cycles"]
    has_pred = artifacts["has_predictions"]
    th = settings["risk_thresholds"]

    badge_txt, badge_cls = _status_badge(artifacts, dataset_id)
    _render_header(
        "Circular Trading Networks",
        "Inspect directed temporal invoice loops and distinguish T-GNN flagged circular trading from ordinary business cycles.",
        badge_txt,
        badge_cls,
    )

    if not has_pred:
        st.warning("Run T-GNN training in **Dataset Management** first to detect and score circular trading networks.")
        return
    if not cycles:
        st.info("No directed cycles were detected under the current risk threshold for this dataset.")
        return

    # Filter & selector bar
    fc1, fc2, fc3 = st.columns([1.2, 2.2, 1.0])
    with fc1:
        net_filter = st.selectbox("Network Filter", ["All Cycles", "Model-Flagged Suspicious", "Low-Risk / Ordinary"], key="ct_filter")
    filtered = cycles
    if net_filter == "Model-Flagged Suspicious":
        filtered = [c for c in cycles if c["is_suspicious"]]
    elif net_filter == "Low-Risk / Ordinary":
        filtered = [c for c in cycles if not c["is_suspicious"]]
    if not filtered:
        st.info("No cycles match the selected filter.")
        return

    with fc2:
        labels = [
            f"{c['network_id']} • {c['label']} ({'Flagged' if c['is_suspicious'] else 'Ordinary'}, Risk {c['mean_risk']:.2f})"
            for c in filtered
        ]
        sel_idx = st.selectbox("Select Network", range(len(filtered)), format_func=lambda i: labels[i], key="ct_sel")
    with fc3:
        min_date_filter = st.selectbox("Edge View", ["Full Cycle", "Show Context"], index=1, key="ct_ctx")

    net = dict(filtered[sel_idx])
    if min_date_filter == "Full Cycle":
        net["context_edges"] = []

    left, right = st.columns([1.95, 1.0], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown(
                '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">'
                '  <div style="font-size:0.75rem;color:#334155;">'
                '    <span style="color:#b91c1c;font-weight:700;">— Suspicious Cycle Edge</span> &nbsp;&nbsp;'
                '    <span style="color:#94a3b8;font-weight:600;">┈ Ordinary Trade Edge</span> &nbsp;&nbsp;'
                '    <span style="color:#0f2942;font-weight:700;">● Entity Node</span>'
                '  </div>'
                '  <span style="font-size:0.71rem;color:#64748b;">Use chart toolbar to Zoom / Pan / Reset</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            n_edges = len(net["edges"])
            step_val = st.slider(
                "Temporal Window (Scrub to replay edge formation)",
                min_value=1, max_value=max(n_edges, 1), value=max(n_edges, 1), key=f"ct_step_{net['network_id']}",
            )
            # Highlight node option
            node_keys = [None] + [n["entity_key"] for n in net["nodes"]]
            node_names = {n["entity_key"]: f"{n.get('company_name', '')} ({n['gstin']})" for n in net["nodes"]}
            fig = build_cycle_graph_figure(net, max_step=step_val, height=430)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "scrollZoom": True})

    with right:
        with st.container(border=True):
            tier, pill_cls = risk_tier(net["mean_risk"], th)
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
                f'  <span style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;">Selected Network</span>'
                f'  <span class="gs-pill {pill_cls}">{tier} • {net["mean_risk"]:.2f}</span>'
                f'</div>'
                f'<div style="font-size:1.25rem;font-weight:800;color:#0f172a;margin-bottom:8px;">{net["network_id"]}</div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:0.77rem;">'
                f'  <div><span style="color:#64748b;font-size:0.69rem;">Participating Entities</span><br><b>{net["entity_count"]} GSTINs</b></div>'
                f'  <div><span style="color:#64748b;font-size:0.69rem;">Connected Invoices</span><br><b>{net["hops"]} Edges</b></div>'
                f'  <div><span style="color:#64748b;font-size:0.69rem;">Total Cycle Value</span><br><b>{format_inr(net["total_value_inr"])}</b></div>'
                f'  <div><span style="color:#64748b;font-size:0.69rem;">Duration</span><br><b>{net["duration_hours"]:.1f} hrs</b></div>'
                f'  <div><span style="color:#64748b;font-size:0.69rem;">Missing E-Way Bills</span><br><b>{net["missing_ewb_count"]} / {net["hops"]}</b></div>'
                f'  <div><span style="color:#64748b;font-size:0.69rem;">Amount Spread</span><br><b>{net["amount_spread_pct"]:.1f}%</b></div>'
                f'</div>'
                f'<div style="border-top:1px solid #f1f5f9;margin-top:8px;padding-top:8px;font-size:0.75rem;display:flex;justify-content:space-between;">'
                f'  <span style="color:#64748b;">Assessment</span>'
                f'  <b style="color:{"#b91c1c" if net["is_suspicious"] else "#0f766e"};">{net["verdict"]}</b>'
                f'</div>'
                f'<div style="font-size:0.71rem;color:#64748b;margin-top:4px;">GT fraud edges in loop: {net["actual_fraud_edge_count"]} (Circular: {net["actual_circular_edge_count"]})</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown('<div class="gs-card-title">Node / Edge Inspector</div>', unsafe_allow_html=True)
            it1, it2 = st.tabs(["Company Node", "Invoice Edge"])
            with it1:
                sel_nk = st.selectbox(
                    "Inspect Entity",
                    [n["entity_key"] for n in net["nodes"]],
                    format_func=lambda k: node_names.get(k, k),
                    key=f"ct_node_insp_{net['network_id']}",
                )
                n_obj = next(n for n in net["nodes"] if n["entity_key"] == sel_nk)
                st.markdown(
                    f"<div style='font-size:0.77rem;line-height:1.7;'>"
                    f"<b>{html.escape(n_obj.get('company_name',''))}</b><br>"
                    f"GSTIN: <span class='gs-mono'>{n_obj['gstin']}</span><br>"
                    f"Business Type: <b>{n_obj.get('business_type','—')}</b><br>"
                    f"Capital: <b>₹{n_obj.get('capital_lakhs',0):.2f} Lakhs</b><br>"
                    f"Employees: <b>{n_obj.get('employee_count',0)}</b><br>"
                    f"Compliance: <b>{n_obj.get('compliance_score',0):.1f}</b><br>"
                    f"Model Shell Risk: {risk_badge_html(n_obj.get('shell_prob',0), th)}<br>"
                    f"Ground-Truth Shell: <b>{'Yes' if n_obj.get('is_shell')==1 else 'No'}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with it2:
                edge_opts = net["edges"][:step_val]
                sel_ei = st.selectbox(
                    "Inspect Edge",
                    range(len(edge_opts)),
                    format_func=lambda i: f"Step {i+1}: {edge_opts[i]['invoice_no']} ({format_inr_compact(edge_opts[i]['total_amount'])})",
                    key=f"ct_edge_insp_{net['network_id']}",
                )
                e_obj = edge_opts[sel_ei]
                st.markdown(
                    f"<div style='font-size:0.77rem;line-height:1.7;'>"
                    f"Invoice: <span class='gs-mono'><b>{e_obj['invoice_no']}</b></span><br>"
                    f"Route: <span class='gs-mono'>{e_obj['seller_gstin']} → {e_obj['buyer_gstin']}</span><br>"
                    f"Timestamp: <b>{e_obj['timestamp']}</b><br>"
                    f"Total Amount: <b>{format_inr(e_obj['total_amount'])}</b><br>"
                    f"E-Way Bill: <b>{'Verified' if e_obj['has_eway_bill']==1 else 'Missing'}</b><br>"
                    f"Model Risk: {risk_badge_html(e_obj['pred_prob'], th)}<br>"
                    f"Actual (GT): <b>{'Fraud (' + e_obj['fraud_category'] + ')' if e_obj['is_fraud']==1 else 'Normal'}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────────────────────
# 5. SHELL ENTITY ANALYSIS  (Reference Image 4)
# ─────────────────────────────────────────────────────────────────────────────
def render_shell_entities(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    df_comp = artifacts["df_comp"]
    df_inv = artifacts["df_inv"]
    has_pred = artifacts["has_predictions"]
    th = settings["risk_thresholds"]

    badge_txt, badge_cls = _status_badge(artifacts, dataset_id)
    _render_header(
        "Shell Entity Analysis",
        "Entity-level structural screening combining registration metadata, compliance history, and T-GNN neighborhood risk.",
        badge_txt,
        badge_cls,
    )

    st.markdown(
        '<div class="gs-notice">ℹ️ Company attributes (low paid-up capital, small headcount, recent registration) are '
        'supporting context only and not automatic proof of shell-company status. Ground-truth <code>is_shell</code> labels '
        'are shown separately from T-GNN model predictions.</div>',
        unsafe_allow_html=True,
    )

    cdf = df_comp.copy()
    if not has_pred:
        cdf["shell_prob"] = 0.0
        cdf["pred_is_shell"] = 0

    left, right = st.columns([1.75, 1.0], gap="medium")
    with left:
        with st.container(border=True):
            sc1, sc2, sc3 = st.columns([1.8, 1.0, 1.0])
            with sc1:
                sq = st.text_input("Search GSTIN or company name...", key="sh_search")
            with sc2:
                status_f = st.selectbox("Model Status", ["All Entities", "Flagged Shell", "Normal"], key="sh_status")
            with sc3:
                gt_f = st.selectbox("Actual (GT)", ["All", "Shell (1)", "Legitimate (0)"], key="sh_gt")

            if sq:
                q = sq.strip().lower()
                cdf = cdf[cdf["gstin"].astype(str).str.lower().str.contains(q) | cdf["company_name"].astype(str).str.lower().str.contains(q)]
            if status_f == "Flagged Shell":
                cdf = cdf[cdf["pred_is_shell"] == 1]
            elif status_f == "Normal":
                cdf = cdf[cdf["pred_is_shell"] == 0]
            if gt_f == "Shell (1)":
                cdf = cdf[cdf["is_shell"] == 1]
            elif gt_f == "Legitimate (0)":
                cdf = cdf[cdf["is_shell"] == 0]

            cdf = cdf.sort_values("shell_prob", ascending=False) if has_pred else cdf.sort_values("is_shell", ascending=False)
            view = cdf.head(20)
            rows_html = ""
            for _, r in view.iterrows():
                risk_html = risk_badge_html(r["shell_prob"], th, show_tier=False) if has_pred else '<span class="gs-pill gs-pill-slate">—</span>'
                pred_lbl = "Shell" if r["pred_is_shell"] == 1 else "Normal"
                act_lbl = "Shell" if r["is_shell"] == 1 else "Legit"
                act_cls = "gs-pill-navy" if r["is_shell"] == 1 else "gs-pill-slate"
                rows_html += (
                    f"<tr>"
                    f"<td><b>{html.escape(str(r['company_name']))}</b><br><span class='gs-mono' style='color:#64748b;'>{html.escape(str(r['gstin']))}</span></td>"
                    f"<td>{html.escape(str(r['registration_date']))}</td>"
                    f"<td>{html.escape(str(r['business_type']))}</td>"
                    f"<td>₹{float(r['capital_lakhs']):,.1f}L</td>"
                    f"<td>{int(r['employee_count'])}</td>"
                    f"<td>{float(r['compliance_score']):.1f}</td>"
                    f"<td><span class='gs-pill {act_cls}'>{act_lbl}</span></td>"
                    f"<td>{risk_html}</td>"
                    f"<td><b>{pred_lbl if has_pred else '—'}</b></td>"
                    f"</tr>"
                )
            st.markdown(
                f"<table class='gs-table'><thead><tr>"
                f"<th>GSTIN & Company</th><th>Reg. Date</th><th>Type</th><th>Capital</th>"
                f"<th>Staff</th><th>Comp.</th><th>Actual</th><th>Risk</th><th>Pred</th>"
                f"</tr></thead><tbody>{rows_html}</tbody></table>"
                f"<div style='font-size:0.72rem;color:#64748b;margin-top:8px;'>Showing top {len(view)} of {len(cdf):,} matching entities</div>",
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            if cdf.empty:
                st.info("No entities match filters.")
            else:
                opts = cdf.head(50)["entity_key"].tolist()
                nmap = cdf.head(50).set_index("entity_key")["company_name"].to_dict()
                sel_k = st.selectbox("Entity Profile", opts, format_func=lambda k: f"{nmap.get(k, k)} ({k.split('::')[-1]})", key="sh_prof")
                ent = cdf[cdf["entity_key"] == sel_k].iloc[0]

                st.markdown(
                    f'<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;">Entity Profile</div>'
                    f'<div style="font-size:1.15rem;font-weight:800;color:#0f172a;">{html.escape(str(ent["company_name"]))}</div>'
                    f'<div class="gs-mono" style="color:#64748b;margin-bottom:8px;">{html.escape(str(ent["gstin"]))}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;margin-bottom:4px;">1-Hop Neighborhood</div>', unsafe_allow_html=True)
                st.plotly_chart(build_ego_graph_figure(sel_k, df_inv, df_comp, th), width="stretch", config={"displayModeBar": False})

                # Signal breakdown from real attributes
                ent_inv = df_inv[(df_inv["seller_key"] == sel_k) | (df_inv["buyer_key"] == sel_k)]
                miss_ewb_ratio = float((ent_inv["has_eway_bill"] == 0).mean()) if not ent_inv.empty else 0.0
                low_comp_norm = max(0.0, min(1.0, (10.0 - float(ent["compliance_score"])) / 10.0))
                sh_prob = float(ent["shell_prob"]) if has_pred else 0.0

                st.markdown(
                    f'<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;margin:8px 0 6px;">Signal Breakdown</div>'
                    f'<div class="gs-bar-row"><div class="gs-bar-meta"><span>T-GNN Shell Probability</span><span>{sh_prob:.2f}</span></div>'
                    f'  <div class="gs-bar-track"><div class="gs-bar-fill" style="width:{sh_prob*100:.1f}%;background:#991b1b;"></div></div></div>'
                    f'<div class="gs-bar-row"><div class="gs-bar-meta"><span>Low Compliance Signal</span><span>{low_comp_norm:.2f}</span></div>'
                    f'  <div class="gs-bar-track"><div class="gs-bar-fill" style="width:{low_comp_norm*100:.1f}%;background:#c2410c;"></div></div></div>'
                    f'<div class="gs-bar-row"><div class="gs-bar-meta"><span>Missing E-Way Bill Rate</span><span>{miss_ewb_ratio:.2f}</span></div>'
                    f'  <div class="gs-bar-track"><div class="gs-bar-fill" style="width:{miss_ewb_ratio*100:.1f}%;background:#0f2942;"></div></div></div>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div style="font-size:0.68rem;font-weight:700;color:#64748b;text-transform:uppercase;margin:8px 0 4px;">Recent Activity Timeline</div>', unsafe_allow_html=True)
                rec = ent_inv.sort_values("timestamp", ascending=False).head(5)
                if rec.empty:
                    st.caption("No invoices recorded for this entity.")
                else:
                    lines = []
                    for _, rr in rec.iterrows():
                        role = "Issued" if rr["seller_key"] == sel_k else "Received"
                        lines.append(f"{str(rr['timestamp'])[:10]} • {role} {rr['invoice_no']} ({format_inr_compact(rr['total_amount'])})")
                    st.markdown(f'<div class="gs-chain-box">{"<br>".join(lines)}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# 6. TRANSACTION EXPLORER  (Reference Image 5)
# ─────────────────────────────────────────────────────────────────────────────
def render_transaction_explorer(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    df_inv = artifacts["df_inv"]
    has_pred = artifacts["has_predictions"]
    th = settings["risk_thresholds"]

    badge_txt, badge_cls = _status_badge(artifacts, dataset_id)
    _render_header(
        "Transaction Explorer",
        "Searchable GST invoice ledger with Indian Rupee tax breakdown, E-Way Bill status, ground-truth labels, and T-GNN predictions.",
        badge_txt,
        badge_cls,
    )

    with st.container(border=True):
        f1, f2, f3, f4, f5 = st.columns([1.9, 1.0, 1.0, 1.0, 0.9])
        with f1:
            q = st.text_input("Invoice #, Seller or Buyer GSTIN", key="tx_search")
        with f2:
            ewb_f = st.selectbox("E-Way Bill", ["All", "Verified (1)", "Missing (0)"], key="tx_ewb")
        with f3:
            rates = sorted(df_inv["gst_rate"].dropna().unique().tolist())
            rate_f = st.selectbox("GST Rate", ["All"] + [f"{r*100:.0f}%" for r in rates], key="tx_rate")
        with f4:
            pred_f = st.selectbox("Prediction", ["All", "Suspicious", "Normal"], key="tx_pred")
        with f5:
            gt_f = st.selectbox("Actual (GT)", ["All", "Fraud", "Normal"], key="tx_gt")

    tdf = df_inv.copy()
    if q:
        ql = q.strip().lower()
        tdf = tdf[
            tdf["invoice_no"].astype(str).str.lower().str.contains(ql)
            | tdf["seller_gstin"].astype(str).str.lower().str.contains(ql)
            | tdf["buyer_gstin"].astype(str).str.lower().str.contains(ql)
        ]
    if ewb_f == "Verified (1)":
        tdf = tdf[tdf["has_eway_bill"] == 1]
    elif ewb_f == "Missing (0)":
        tdf = tdf[tdf["has_eway_bill"] == 0]
    if rate_f != "All":
        rv = float(rate_f.replace("%", "")) / 100.0
        tdf = tdf[(tdf["gst_rate"] - rv).abs() < 1e-4]
    if pred_f != "All" and has_pred:
        tdf = tdf[tdf["pred_label"] == (1 if pred_f == "Suspicious" else 0)]
    if gt_f != "All":
        tdf = tdf[tdf["is_fraud"] == (1 if gt_f == "Fraud" else 0)]

    tdf = tdf.sort_values("timestamp", ascending=False)

    with st.container(border=True):
        page_size = 25
        total_rows = len(tdf)
        max_page = max(1, (total_rows + page_size - 1) // page_size)
        pc1, pc2, pc3 = st.columns([2.2, 0.8, 1.0])
        with pc1:
            st.caption(f"Showing {total_rows:,} invoices • Total Value: {format_inr(tdf['total_amount'].sum())}")
        with pc2:
            page = st.number_input("Page", min_value=1, max_value=max_page, value=1, step=1, label_visibility="collapsed", key="tx_page")
        with pc3:
            st.download_button("⬇ Export CSV", data=build_csv_bytes(tdf.head(5000)), file_name=f"{dataset_id}_transactions.csv", mime="text/csv", width="stretch")

        view = tdf.iloc[(page - 1) * page_size : page * page_size]
        rows_html = ""
        for _, r in view.iterrows():
            ewb_html = '<span style="color:#0f766e;font-weight:600;">Verified</span>' if int(r["has_eway_bill"]) == 1 else '<span style="color:#b91c1c;font-weight:700;">Missing</span>'
            gt_html = f'<span class="gs-pill {"gs-pill-navy" if r["is_fraud"]==1 else "gs-pill-slate"}">{"Fraud" if r["is_fraud"]==1 else "Normal"}</span>'
            if has_pred:
                pr_html = f'<span class="gs-pill {"gs-pill-red" if r["pred_label"]==1 else "gs-pill-teal"}">{"Suspicious" if r["pred_label"]==1 else "Normal"} ({r["pred_prob"]:.2f})</span>'
            else:
                pr_html = '<span class="gs-pill gs-pill-slate">—</span>'
            rows_html += (
                f"<tr>"
                f"<td class='gs-mono'><b>{html.escape(str(r['invoice_no']))}</b></td>"
                f"<td class='gs-mono'>{html.escape(str(r['seller_gstin']))}</td>"
                f"<td class='gs-mono'>{html.escape(str(r['buyer_gstin']))}</td>"
                f"<td>{str(r['timestamp'])[:16]}</td>"
                f"<td>{format_inr(r['taxable_amount'])}</td>"
                f"<td>{float(r['gst_rate'])*100:.0f}%</td>"
                f"<td>{format_inr(r['gst_amount'])}</td>"
                f"<td><b>{format_inr(r['total_amount'])}</b></td>"
                f"<td>{ewb_html}</td>"
                f"<td>{gt_html}</td>"
                f"<td>{pr_html}</td>"
                f"</tr>"
            )
        st.markdown(
            f"<div style='overflow-x:auto;'><table class='gs-table'><thead><tr>"
            f"<th>Invoice #</th><th>Seller GSTIN</th><th>Buyer GSTIN</th><th>Timestamp</th>"
            f"<th>Taxable (₹)</th><th>Rate</th><th>GST (₹)</th><th>Total (₹)</th>"
            f"<th>E-Way Bill</th><th>Actual (GT)</th><th>Prediction</th>"
            f"</tr></thead><tbody>{rows_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7. GRAPH VISUALIZATION  (Reference Image 6)
# ─────────────────────────────────────────────────────────────────────────────
def render_graph_visualization(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    df_inv = artifacts["df_inv"]
    df_comp = artifacts["df_comp"]
    th = settings["risk_thresholds"]

    _render_header(
        "Temporal Graph Explorer",
        "Global multi-hop entity-invoice graph topology with temporal edge filtering and node risk coloring.",
        "NetworkX / PyG Ready",
        "gs-pill-teal",
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.2, 1.0, 1.0, 1.0])
        with c1:
            st.markdown(
                'Graph Schema: &nbsp; <span class="gs-pill gs-pill-slate">Nodes: Entity(GSTIN)</span> '
                '&nbsp; <span class="gs-pill gs-pill-slate">Edges: INVOICE(t, amount)</span>',
                unsafe_allow_html=True,
            )
        with c2:
            flagged_only = st.toggle("Show Flagged Subgraph Only", value=artifacts["has_predictions"], key="gv_flag")
        with c3:
            max_nodes = st.slider("Max Nodes", 20, 150, min(80, int(settings.get("max_graph_nodes", 120))), 10, key="gv_nodes")
        with c4:
            months = ["All Dates"] + sorted(pd.to_datetime(df_inv["timestamp"], errors="coerce").dt.to_period("M").astype(str).unique().tolist())
            month_f = st.selectbox("Month Filter", months, key="gv_month", label_visibility="collapsed")

    gdf = df_inv.copy()
    if month_f != "All Dates":
        gdf = gdf[pd.to_datetime(gdf["timestamp"], errors="coerce").dt.to_period("M").astype(str) == month_f]

    with st.container(border=True):
        fig, n_shown, e_shown = build_global_graph_figure(gdf, df_comp, th, flagged_only=flagged_only, max_nodes=max_nodes, height=520)
        if n_shown == 0:
            st.info("No graph edges match the active filters.")
        else:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "scrollZoom": True})
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#64748b;border-top:1px solid #f1f5f9;padding-top:8px;">'
            f'  <span>Showing <b>{n_shown}</b> nodes • <b>{e_shown}</b> directed temporal edges ({DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)})</span>'
            f'  <span>Node Colors: Teal = Normal • Amber = Medium • Crimson = High/Critical Shell Risk</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 8. MODEL PERFORMANCE  (Reference Image 7)
# ─────────────────────────────────────────────────────────────────────────────
def render_model_performance(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    metrics = artifacts["metrics"]
    has_pred = artifacts["has_predictions"]
    comp_df = cached_comparison_summary()

    if has_pred:
        _render_header(
            "T-GNN Model Evaluation",
            "Chronological held-out test metrics isolated from training data. Edge fraud and node shell tasks are evaluated separately.",
            f"Evaluated • {DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}",
            "gs-pill-teal",
        )
    else:
        _render_header(
            "T-GNN Model Evaluation",
            "Offline research metrics isolated from live dashboard statistics. Values populate automatically after training runs.",
            "Awaiting Training Run",
            "gs-pill-amber",
        )

    # Banner card
    with st.container(border=True):
        b1, b2 = st.columns([3.4, 1.0])
        with b1:
            split_txt = (
                f"Chronological split (65% Train / 15% Val / 20% Test) — "
                f"Train: {metrics.get('train_edges','—'):,} edges | Val: {metrics.get('val_edges','—'):,} | Test: {metrics.get('test_edges','—'):,} "
                f"| Calibrated threshold: {metrics.get('calibrated_threshold','—')} | Best epoch: {metrics.get('best_epoch','—')}/{metrics.get('epochs','—')}"
                if has_pred else
                "Chronological split (65% Train / 15% Val / 20% Test) prevents temporal leakage. Run training in Dataset Management."
            )
            st.markdown(
                f'<div class="gs-card-title">📊 Evaluation Dataset & Temporal Split Strategy</div>'
                f'<div style="font-size:0.79rem;color:#475569;">{split_txt}</div>',
                unsafe_allow_html=True,
            )
        with b2:
            if st.button("Manage / Train", width="stretch", key="mp_go_dm"):
                st.session_state["nav_page"] = "Dataset Management"
                st.rerun()

    edge_m = metrics.get("edge_metrics", {}) if has_pred else {}
    node_m = metrics.get("node_metrics", {}) if has_pred else {}

    # 5+1 KPI cards (matching Image 7 + Accuracy required by Section 5)
    st.markdown('<div style="font-size:0.76rem;font-weight:700;color:#475569;margin:6px 0 6px;text-transform:uppercase;">Edge-Level Fraud Detection (is_fraud)</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(_kpi_card("ACCURACY", fmt_metric(edge_m.get("accuracy")), "Held-out test split", "🎯"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("PRECISION", fmt_metric(edge_m.get("precision")), "Fraud positive class", "📌"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("RECALL", fmt_metric(edge_m.get("recall")), "Fraud detection rate", "🔎"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("F1-SCORE", fmt_metric(edge_m.get("f1")), "Harmonic mean", "⚖️"), unsafe_allow_html=True)
    k5.markdown(_kpi_card("PR-AUC", fmt_metric(edge_m.get("ap"), pct=False), "Imbalanced class metric", "📈"), unsafe_allow_html=True)
    k6.markdown(_kpi_card("ROC-AUC", fmt_metric(edge_m.get("auc"), pct=False), "Ranking quality", "🏆"), unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Confusion Matrix + Training & Validation Loss
    cm_col, loss_col = st.columns([1.0, 1.25], gap="medium")
    with cm_col:
        with st.container(border=True):
            st.markdown(
                '<div class="gs-card-title">Confusion Matrix</div>'
                '<div class="gs-card-sub">Held-out test-set inference (Edge Fraud vs Node Shell)</div>',
                unsafe_allow_html=True,
            )
            tab_e, tab_n = st.tabs(["Invoice Fraud (Edge)", "Shell Entity (Node)"])
            for tab_obj, m_dict in [(tab_e, edge_m), (tab_n, node_m)]:
                with tab_obj:
                    cm = m_dict.get("confusion_matrix", {}) if has_pred else {}
                    tn, fp, fn, tp = cm.get("tn"), cm.get("fp"), cm.get("fn"), cm.get("tp")
                    tot = sum(x for x in [tn, fp, fn, tp] if x is not None) or 1
                    r1c1, r1c2 = st.columns(2)
                    r2c1, r2c2 = st.columns(2)
                    r1c1.markdown(f'<div class="gs-cm-tile" style="background:#f0fdfa;border-color:#99f6e4;"><div class="gs-cm-label">True Negative (TN)</div><div class="gs-cm-val">{tn if tn is not None else "—"}</div><div class="gs-cm-pct">{f"{tn/tot*100:.1f}%" if tn is not None else "Pending"}</div></div>', unsafe_allow_html=True)
                    r1c2.markdown(f'<div class="gs-cm-tile" style="background:#fffbeb;border-color:#fde68a;"><div class="gs-cm-label">False Positive (FP)</div><div class="gs-cm-val">{fp if fp is not None else "—"}</div><div class="gs-cm-pct">{f"{fp/tot*100:.1f}%" if fp is not None else "Pending"}</div></div>', unsafe_allow_html=True)
                    r2c1.markdown(f'<div class="gs-cm-tile" style="background:#fef2f2;border-color:#fecaca;"><div class="gs-cm-label">False Negative (FN)</div><div class="gs-cm-val">{fn if fn is not None else "—"}</div><div class="gs-cm-pct">{f"{fn/tot*100:.1f}%" if fn is not None else "Pending"}</div></div>', unsafe_allow_html=True)
                    r2c2.markdown(f'<div class="gs-cm-tile" style="background:#eff6ff;border-color:#bfdbfe;"><div class="gs-cm-label">True Positive (TP)</div><div class="gs-cm-val">{tp if tp is not None else "—"}</div><div class="gs-cm-pct">{f"{tp/tot*100:.1f}%" if tp is not None else "Pending"}</div></div>', unsafe_allow_html=True)
                    if tab_obj is tab_n and has_pred:
                        st.caption(f"Node Shell Test: Acc={fmt_metric(node_m.get('accuracy'))} | P={fmt_metric(node_m.get('precision'))} | R={fmt_metric(node_m.get('recall'))} | F1={fmt_metric(node_m.get('f1'))} | PR-AUC={fmt_metric(node_m.get('ap'), False)}")

    with loss_col:
        with st.container(border=True):
            st.markdown(
                '<div class="gs-card-title">Training & Validation Loss</div>'
                '<div class="gs-card-sub">Epoch curve from saved PyTorch T-GNN training logs</div>',
                unsafe_allow_html=True,
            )
            hist = metrics.get("history", {}) if has_pred else {}
            if hist and hist.get("epoch"):
                st.plotly_chart(build_loss_curve_chart(hist), width="stretch", config={"displayModeBar": False})
            else:
                st.info("No training history loaded yet. Run the T-GNN pipeline to populate epoch curves.")

    # Cross-dataset comparison table (matching prompt Section 6G)
    with st.container(border=True):
        st.markdown(
            '<div class="gs-card-title">Model Evaluation Comparison Across Datasets</div>'
            '<div class="gs-card-sub">Only completed T-GNN evaluations are shown. All metrics computed on held-out chronological test splits.</div>',
            unsafe_allow_html=True,
        )
        if comp_df.empty:
            st.info("No recorded evaluation checkpoints yet.")
        else:
            disp = pd.DataFrame({
                "Dataset": comp_df["display_name"],
                "Companies": comp_df["companies"],
                "Invoices": comp_df["invoices"],
                "Accuracy": comp_df["accuracy"].apply(lambda v: fmt_metric(v)),
                "Precision": comp_df["precision"].apply(lambda v: fmt_metric(v)),
                "Recall": comp_df["recall"].apply(lambda v: fmt_metric(v)),
                "F1": comp_df["f1"].apply(lambda v: fmt_metric(v)),
                "ROC-AUC": comp_df["roc_auc"].apply(lambda v: fmt_metric(v, False)),
                "PR-AUC": comp_df["pr_auc"].apply(lambda v: fmt_metric(v, False)),
                "Node Shell F1": comp_df["node_f1"].apply(lambda v: fmt_metric(v)),
                "Evaluated At": comp_df["trained_at"],
            })
            st.dataframe(disp, width="stretch", hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 9. REPORTS PAGE  (Reference Image 8)
# ─────────────────────────────────────────────────────────────────────────────
def render_reports(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    df_comp = artifacts["df_comp"]
    df_inv = artifacts["df_inv"]
    cycles = artifacts["cycles"]
    metrics = artifacts["metrics"]
    comp_df_raw = cached_comparison_summary()
    ds_label = DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)

    right_pills = (
        f'<span class="gs-meta-pill">{html.escape(ds_label)}</span>'
        f'<span class="gs-meta-pill">📅 {_date_range_label(df_inv)}</span>'
    )
    _render_header(
        "Investigation Reports",
        "Generate structured audit summaries and research documentation in CSV and PDF formats from real T-GNN dataset results.",
        "Export Ready",
        "gs-pill-teal",
        right_pills,
    )

    comp_for_pdf = pd.DataFrame()
    if not comp_df_raw.empty:
        comp_for_pdf = pd.DataFrame({
            "Dataset": comp_df_raw["display_name"],
            "Accuracy": comp_df_raw["accuracy"],
            "Precision": comp_df_raw["precision"],
            "Recall": comp_df_raw["recall"],
            "F1": comp_df_raw["f1"],
            "ROC-AUC": comp_df_raw["roc_auc"],
            "PR-AUC": comp_df_raw["pr_auc"],
        })

    report_specs = [
        ("Fraud Detection Summary", "Executive overview of flagged invoices, risk tier distribution, and triage status.", df_inv[df_inv["pred_label"] == 1] if "pred_label" in df_inv.columns else df_inv),
        ("Circular Trading Investigation Report", "Cycle topologies, participating GSTINs, temporal hop timings, and total cycle value.", pd.DataFrame([{k: v for k, v in c.items() if k not in ("nodes", "edges", "context_edges")} for c in cycles]) if cycles else pd.DataFrame()),
        ("Shell Entity Analysis Report", "Entity-level attributes, compliance scores, ground-truth labels, and model shell risk.", df_comp),
        ("Transaction Analysis Report", "Full GST invoice ledger with taxable values, E-Way Bill flags, and model predictions.", df_inv),
        ("Model Evaluation Report", "T-GNN architecture evaluation summary, split strategy, confusion matrices, and metrics.", pd.DataFrame([metrics.get("edge_metrics", {})]) if metrics else pd.DataFrame()),
        ("Cross-Dataset Comparison Report", "Side-by-side comparison across evaluated datasets and combined training.", comp_df_raw),
    ]

    queue = st.session_state.setdefault("generated_reports", [])

    for start in [0, 3]:
        cols = st.columns(3, gap="medium")
        for i, col in enumerate(cols):
            idx = start + i
            title, desc, csv_df = report_specs[idx]
            with col:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="gs-card-title">{html.escape(title)}</div>'
                        f'<div style="font-size:0.78rem;color:#64748b;min-height:42px;margin:4px 0 12px;">{html.escape(desc)}</div>',
                        unsafe_allow_html=True,
                    )
                    b1, b2 = st.columns(2)
                    slug = title.lower().replace(" ", "_")
                    with b1:
                        if st.button("Generate PDF", key=f"rep_pdf_{idx}", type="primary", width="stretch"):
                            pdf_bytes = generate_pdf_report(title, ds_label, df_comp, df_inv, cycles, metrics, comp_for_pdf)
                            fname = f"{dataset_id}_{slug}.pdf"
                            fpath = save_report_file(fname, pdf_bytes)
                            queue.insert(0, {"title": title, "format": "PDF", "dataset": ds_label, "file": fname, "path": fpath, "time": time.strftime("%H:%M:%S")})
                            st.success(f"Saved {fname}")
                    with b2:
                        if st.button("Generate CSV", key=f"rep_csv_{idx}", width="stretch"):
                            csv_bytes = build_csv_bytes(csv_df)
                            fname = f"{dataset_id}_{slug}.csv"
                            fpath = save_report_file(fname, csv_bytes)
                            queue.insert(0, {"title": title, "format": "CSV", "dataset": ds_label, "file": fname, "path": fpath, "time": time.strftime("%H:%M:%S")})
                            st.success(f"Saved {fname}")

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        qh1, qh2 = st.columns([4, 1])
        qh1.markdown('<div class="gs-card-title">Generated Report Queue</div>', unsafe_allow_html=True)
        with qh2:
            if st.button("Clear Queue", width="stretch", key="rep_clear"):
                st.session_state["generated_reports"] = []
                st.rerun()

        if not queue:
            st.caption("Click Generate PDF or Generate CSV on any report card above to save and download an audit report.")
        else:
            for qi, item in enumerate(queue[:10]):
                rc1, rc2 = st.columns([3.5, 1.0])
                rc1.markdown(
                    f"**{item['title']}** ({item['format']})  \n"
                    f"<span style='font-size:0.74rem;color:#64748b;'>{item['dataset']} • {item['file']} • {item['time']}</span>",
                    unsafe_allow_html=True,
                )
                if os.path.isfile(item["path"]):
                    with open(item["path"], "rb") as rf:
                        rc2.download_button(
                            f"⬇ Download {item['format']}",
                            data=rf.read(),
                            file_name=item["file"],
                            mime="application/pdf" if item["format"] == "PDF" else "text/csv",
                            key=f"rep_dl_{qi}_{item['file']}",
                            width="stretch",
                        )


# ─────────────────────────────────────────────────────────────────────────────
# 10. SETTINGS PAGE  (Reference Image 9)
# ─────────────────────────────────────────────────────────────────────────────
def render_settings(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    _render_header(
        "System & Backend Integration Settings",
        "Configure local dataset paths, optional external integrations, and live risk classification thresholds.",
        "Configuration",
        "gs-pill-navy",
    )

    with st.container(border=True):
        st.markdown('<div class="gs-card-title">Python ML & Graph Backend</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            api_url = st.text_input("T-GNN Inference REST API URL (Optional)", value=settings.get("api_url", DEFAULT_SETTINGS["api_url"]))
        with c2:
            neo4j_uri = st.text_input("Neo4j Bolt URI (Optional)", value=settings.get("neo4j_uri", DEFAULT_SETTINGS["neo4j_uri"]))
        from config import to_relative_path
        st.text_input("CSV Dataset Directory", value=to_relative_path(settings.get("data_root", DATA_ROOT)), disabled=True)
        st.caption("Datasets are discovered dynamically from `data set 6/` and `custom_datasets/` with SHA-256 deduplication.")

    with st.container(border=True):
        st.markdown('<div class="gs-card-title">Risk Classification Thresholds</div>', unsafe_allow_html=True)
        rt = settings.get("risk_thresholds", DEFAULT_SETTINGS["risk_thresholds"])
        t1, t2, t3 = st.columns(3)
        with t1:
            med = st.number_input("Medium Risk (≥)", min_value=0.05, max_value=0.95, value=float(rt["medium"]), step=0.05)
        with t2:
            high = st.number_input("High Risk (≥)", min_value=0.05, max_value=0.98, value=float(rt["high"]), step=0.05)
        with t3:
            crit = st.number_input("Critical Risk (≥)", min_value=0.05, max_value=0.99, value=float(rt["critical"]), step=0.05)

        b1, b2, _ = st.columns([1.0, 1.1, 2.5])
        with b1:
            if st.button("Reset to Defaults", width="stretch"):
                save_settings(DEFAULT_SETTINGS)
                st.success("Settings reset to defaults.")
                st.rerun()
        with b2:
            if st.button("Save Configuration", type="primary", width="stretch"):
                if not (med < high < crit):
                    st.error("Thresholds must satisfy: Medium < High < Critical.")
                else:
                    new_settings = dict(settings)
                    new_settings["api_url"] = api_url
                    new_settings["neo4j_uri"] = neo4j_uri
                    new_settings["risk_thresholds"] = {"medium": float(med), "high": float(high), "critical": float(crit)}
                    save_settings(new_settings)
                    st.success("Configuration saved to artifacts/config.json.")
                    st.rerun()

