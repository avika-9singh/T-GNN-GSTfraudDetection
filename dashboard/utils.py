"""
dashboard/utils.py — Cached artifact loaders, Indian currency formatter, risk tiering,
and Plotly figure builders styled to the Tax Pulse reference screenshots.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    ALLOWED_DATASET_IDS,
    CATEGORY_COLORS,
    DATA_ROOT,
    DATASET_DISPLAY_NAMES,
    METRICS_DIR,
    PALETTE,
    PREDICTIONS_DIR,
    extract_folder_name,
)
from dataset_loader import (
    discover_datasets,
    get_all_schema_reports,
    load_raw_dataset,
    normalize_dataset_frames,
    validate_schema,
)


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a number in Indian Rupee numbering style (e.g. ₹14,82,500)."""
    try:
        val = float(amount)
    except Exception:
        return "₹0"
    neg = val < 0
    val = abs(val)
    if decimals > 0:
        formatted = f"{val:.{decimals}f}"
        int_part, dec_part = formatted.split(".")
        dec_str = "." + dec_part
    else:
        int_part = str(int(round(val)))
        dec_str = ""
    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        grouped = ",".join(groups) + "," + last3
    return f"{'-' if neg else ''}₹{grouped}{dec_str}"


def format_inr_compact(amount: float) -> str:
    """Compact Indian currency label for tight graph edges (e.g. ₹14.8L, ₹1.2Cr)."""
    val = float(amount or 0.0)
    if val >= 1e7:
        return f"₹{val / 1e7:.2f}Cr"
    if val >= 1e5:
        return f"₹{val / 1e5:.2f}L"
    if val >= 1e3:
        return f"₹{val / 1e3:.1f}K"
    return f"₹{val:,.0f}"


def risk_tier(score: float, thresholds: Dict[str, float]) -> Tuple[str, str]:
    """Return (tier_label, css_pill_class) from configured thresholds."""
    s = float(score or 0.0)
    if s >= thresholds.get("critical", 0.90):
        return "Critical", "gs-pill-red"
    if s >= thresholds.get("high", 0.70):
        return "High", "gs-pill-red"
    if s >= thresholds.get("medium", 0.40):
        return "Medium", "gs-pill-amber"
    return "Low", "gs-pill-teal"


def risk_badge_html(score: float, thresholds: Dict[str, float], show_tier: bool = True) -> str:
    tier, cls = risk_tier(score, thresholds)
    label = f"{score:.2f} ({tier})" if show_tier else f"{score:.2f}"
    return f'<span class="gs-pill {cls}">{label}</span>'


def fmt_metric(v: Any, pct: bool = True) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            return "—"
        return f"{fv * 100:.2f}%" if pct else f"{fv:.4f}"
    except Exception:
        return "—"


@st.cache_data(show_spinner=False)
def cached_discover_datasets(data_root: str = DATA_ROOT) -> List[str]:
    return discover_datasets(data_root)


@st.cache_data(show_spinner=False)
def cached_schema_reports(data_root: str = DATA_ROOT) -> List[Dict[str, Any]]:
    return get_all_schema_reports(data_root)


@st.cache_data(show_spinner=False)
def cached_raw_dataset(dataset_id: str, data_root: str = DATA_ROOT) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    return load_raw_dataset(dataset_id, data_root)


@st.cache_data(show_spinner=False)
def cached_load_artifacts(dataset_id: str, cache_bust: float = 0.0) -> Dict[str, Any]:
    """
    Load saved predictions, cycles, and evaluation metrics for dataset_id if available.
    Falls back cleanly to raw normalized frames (with has_predictions=False) when untrained.
    """
    clean_id = "combined" if dataset_id == "combined" else extract_folder_name(dataset_id)
    inv_path = os.path.join(PREDICTIONS_DIR, f"{clean_id}_invoices.csv")
    comp_path = os.path.join(PREDICTIONS_DIR, f"{clean_id}_companies.csv")
    cyc_path = os.path.join(PREDICTIONS_DIR, f"{clean_id}_cycles.json")
    met_path = os.path.join(METRICS_DIR, f"{clean_id}_metrics.json")

    if all(os.path.isfile(p) for p in [inv_path, comp_path, met_path]):
        try:
            df_inv = pd.read_csv(inv_path)
            df_comp = pd.read_csv(comp_path)
            with open(met_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            cycles = []
            if os.path.isfile(cyc_path):
                with open(cyc_path, "r", encoding="utf-8") as f:
                    cycles = json.load(f)
            return {
                "has_predictions": True,
                "missing": False,
                "df_inv": df_inv,
                "df_comp": df_comp,
                "metrics": metrics,
                "cycles": cycles,
            }
        except Exception as e:
            return {
                "has_predictions": False,
                "missing": True,
                "missing_reason": str(e),
                "df_inv": pd.DataFrame(),
                "df_comp": pd.DataFrame(),
                "metrics": {},
                "cycles": [],
            }

    # Graceful fallback before training has run for this dataset
    try:
        if clean_id == "combined":
            ds_list = discover_datasets(DATA_ROOT)
            c_parts, i_parts = [], []
            for d in ds_list:
                rc, ri, _ = load_raw_dataset(d, DATA_ROOT)
                nc, ni = normalize_dataset_frames(rc, ri, d, namespace_ids=True)
                c_parts.append(nc)
                i_parts.append(ni)
            df_comp = pd.concat(c_parts, ignore_index=True) if c_parts else pd.DataFrame()
            df_inv = pd.concat(i_parts, ignore_index=True) if i_parts else pd.DataFrame()
        else:
            rc, ri, _ = load_raw_dataset(clean_id, DATA_ROOT)
            df_comp, df_inv = normalize_dataset_frames(rc, ri, clean_id, namespace_ids=False)
    except Exception as e:
        return {
            "has_predictions": False,
            "missing": True,
            "missing_reason": str(e),
            "df_inv": pd.DataFrame(),
            "df_comp": pd.DataFrame(),
            "metrics": {},
            "cycles": [],
        }

    return {
        "has_predictions": False,
        "missing": False,
        "df_inv": df_inv,
        "df_comp": df_comp,
        "metrics": {},
        "cycles": [],
    }


def cached_comparison_summary() -> pd.DataFrame:
    """Load comparison_summary.json across Dataset 1–6 + Combined."""
    path = os.path.join(METRICS_DIR, "comparison_summary.json")
    if not os.path.isfile(path):
        return pd.DataFrame()
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df


def clear_artifact_caches() -> None:
    cached_load_artifacts.clear()


def build_trend_chart(df_inv: pd.DataFrame, use_predictions: bool = True) -> go.Figure:
    """Dual area/line chart matching 'Fraud Detection Trend' in Reference Image 1."""
    df = df_inv.copy()
    df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["dt"])
    if df.empty:
        return go.Figure()

    flag_col = "pred_label" if (use_predictions and "pred_label" in df.columns) else "is_fraud"
    df["period"] = df["dt"].dt.to_period("M").dt.to_timestamp()
    agg = df.groupby("period")[flag_col].agg(
        total="count",
        suspicious="sum",
    ).reset_index()
    agg["normal"] = agg["total"] - agg["suspicious"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=agg["period"],
        y=agg["normal"],
        name="Normal",
        mode="lines",
        line=dict(color=PALETTE["navy"], width=2.2),
        fill="tozeroy",
        fillcolor="rgba(15, 41, 66, 0.08)",
        hovertemplate="%{x|%b %Y}<br>Normal: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=agg["period"],
        y=agg["suspicious"],
        name="Suspicious",
        mode="lines+markers",
        line=dict(color=PALETTE["crimson"], width=2.2),
        marker=dict(size=5, color=PALETTE["crimson"]),
        fill="tozeroy",
        fillcolor="rgba(185, 28, 28, 0.08)",
        hovertemplate="%{x|%b %Y}<br>Suspicious: %{y:,}<extra></extra>",
    ))
    fig.update_layout(
        margin=dict(l=8, r=8, t=12, b=8),
        height=245,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        xaxis=dict(showgrid=False, tickformat="%b %y", tickfont=dict(size=10, color="#64748b")),
        yaxis=dict(showgrid=True, gridcolor="#eef2f6", tickfont=dict(size=10, color="#64748b")),
        hovermode="x unified",
    )
    return fig


def build_category_donut(df_inv: pd.DataFrame) -> go.Figure:
    """Donut chart matching 'Fraud Category Distribution' in Reference Image 1."""
    fraud_df = df_inv[df_inv["fraud_category"] != "Normal"]
    if fraud_df.empty:
        return go.Figure()

    vc = fraud_df["fraud_category"].value_counts()
    labels = [str(k).replace("_", " ") for k in vc.index]
    values = vc.values.tolist()
    colors = [CATEGORY_COLORS.get(k, "#64748b") for k in vc.index]
    total = int(sum(values))

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.66,
        marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
        textinfo="none",
        hovertemplate="<b>%{label}</b><br>%{value} invoices (%{percent})<extra></extra>",
        sort=False,
    ))
    fig.update_layout(
        margin=dict(l=4, r=4, t=8, b=8),
        height=245,
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02,
            font=dict(size=10.5, color="#334155"),
        ),
        annotations=[dict(
            text=f"<b style='font-size:20px;color:#0f172a'>{total:,}</b><br><span style='font-size:11px;color:#64748b'>Fraud GT</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(family="Inter"),
        )],
    )
    return fig


def build_loss_curve_chart(history: Dict[str, List[float]]) -> go.Figure:
    """Training & Validation Loss curve matching Reference Image 7."""
    if not history or not history.get("epoch"):
        return go.Figure()
    epochs = history["epoch"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=history["train_loss"],
        name="Training Loss", mode="lines+markers",
        line=dict(color=PALETTE["navy"], width=2.2),
        marker=dict(size=4),
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history["val_loss"],
        name="Validation Loss", mode="lines+markers",
        line=dict(color=PALETTE["crimson"], width=2.2),
        marker=dict(size=4),
    ))
    fig.update_layout(
        margin=dict(l=8, r=8, t=12, b=8),
        height=250,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        xaxis=dict(title="Epoch", showgrid=False, tickfont=dict(size=10, color="#64748b")),
        yaxis=dict(title="Loss", showgrid=True, gridcolor="#eef2f6", tickfont=dict(size=10, color="#64748b")),
        hovermode="x unified",
    )
    return fig


def build_cycle_graph_figure(
    network: Dict[str, Any],
    max_step: Optional[int] = None,
    highlight_key: Optional[str] = None,
    height: int = 440,
) -> go.Figure:
    """
    Interactive Plotly directed network diagram matching Reference Image 3
    (Circular Trading Networks): red directed suspicious cycle edges, dashed
    slate ordinary trade edges, rounded amount labels, hover tooltips, zoom/pan.
    """
    nodes = network.get("nodes", [])
    edges = network.get("edges", [])
    context_edges = network.get("context_edges", [])

    if max_step is not None:
        edges = edges[:max_step]

    # Build deterministic layout: cycle nodes in crisp circle, context nodes outside
    n_cyc = len(nodes)
    pos: Dict[str, Tuple[float, float]] = {}
    cycle_keys = [n["entity_key"] for n in nodes]
    node_info_map = {n["entity_key"]: n for n in nodes}

    for i, nk in enumerate(cycle_keys):
        angle = math.pi / 2 - (2 * math.pi * i / max(n_cyc, 1))
        pos[nk] = (math.cos(angle) * 1.15, math.sin(angle) * 1.15)

    # Position external context nodes radially outward
    ext_idx = 0
    ext_nodes = []
    for ce in context_edges:
        for k, g in [(ce["seller_key"], ce["seller_gstin"]), (ce["buyer_key"], ce["buyer_gstin"])]:
            if k not in pos:
                ang = (2 * math.pi * ext_idx / max(len(context_edges), 1)) + 0.45
                pos[k] = (math.cos(ang) * 2.05, math.sin(ang) * 2.05)
                node_info_map[k] = {"gstin": g, "company_name": g[:10], "entity_key": k, "is_context": True}
                ext_nodes.append(k)
                ext_idx += 1

    fig = go.Figure()

    # Context edges (dashed slate)
    for ce in context_edges:
        u, v = ce["seller_key"], ce["buyer_key"]
        if u in pos and v in pos:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            fig.add_trace(go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode="lines",
                line=dict(color="#94a3b8", width=1.4, dash="dot"),
                hoverinfo="text",
                text=(
                    f"<b>Context Trade: {ce['invoice_no']}</b><br>"
                    f"{ce['seller_gstin']} → {ce['buyer_gstin']}<br>"
                    f"Amount: {format_inr(ce['total_amount'])}<br>"
                    f"Risk: {ce['pred_prob']:.2f}"
                ),
                showlegend=False,
            ))

    # Cycle edges with directional arrows and amount pills
    is_susp = network.get("is_suspicious", False)
    annotations = []
    for step_i, e in enumerate(edges, start=1):
        u, v = e["seller_key"], e["buyer_key"]
        if u not in pos or v not in pos:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy) or 1.0
        # Shorten line slightly so arrow touches node border cleanly
        pad = 0.20
        sx, sy = x0 + dx * (pad / dist), y0 + dy * (pad / dist)
        ex, ey = x1 - dx * (pad / dist), y1 - dy * (pad / dist)
        ecolor = "#b91c1c" if is_susp else "#334155"
        fig.add_trace(go.Scatter(
            x=[sx, ex], y=[sy, ey],
            mode="lines",
            line=dict(color=ecolor, width=2.6 if is_susp else 2.0),
            hoverinfo="text",
            text=(
                f"<b>Step {step_i}: {e['invoice_no']}</b><br>"
                f"From: {e['seller_gstin']}<br>To: {e['buyer_gstin']}<br>"
                f"Time: {e['timestamp']}<br>"
                f"Total: {format_inr(e['total_amount'])}<br>"
                f"E-Way Bill: {'Verified' if e['has_eway_bill'] == 1 else 'Missing'}<br>"
                f"Model Risk: {e['pred_prob']:.2f} | Actual: {'Fraud' if e['is_fraud'] == 1 else 'Normal'}"
            ),
            showlegend=False,
        ))
        annotations.append(dict(
            x=ex, y=ey, ax=sx, ay=sy,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowsize=1.35, arrowwidth=2.2,
            arrowcolor=ecolor,
        ))
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        annotations.append(dict(
            x=mx, y=my,
            text=f"<b>{format_inr_compact(e['total_amount'])}</b>",
            showarrow=False,
            font=dict(size=9.5, color="#991b1b" if is_susp else "#0f2942"),
            bgcolor="#ffffff",
            bordercolor="#fca5a5" if is_susp else "#cbd5e1",
            borderwidth=1,
            borderpad=3,
        ))

    # Plot nodes
    nx_x, nx_y, nx_text, nx_hover, nx_color, nx_size = [], [], [], [], [], []
    for k, (px, py) in pos.items():
        info = node_info_map.get(k, {})
        is_ctx = info.get("is_context", False)
        is_hl = (highlight_key is not None and k == highlight_key)
        nx_x.append(px)
        nx_y.append(py)
        short_lbl = (info.get("company_name") or info.get("gstin", ""))[:14]
        nx_text.append(f"<b>{short_lbl}</b>")
        nx_hover.append(
            f"<b>{info.get('company_name', k)}</b><br>"
            f"GSTIN: {info.get('gstin', '')}<br>"
            f"Type: {info.get('business_type', 'External')}<br>"
            f"Capital: ₹{info.get('capital_lakhs', 0):.1f}L | Staff: {info.get('employee_count', '—')}<br>"
            f"Compliance: {info.get('compliance_score', '—')}<br>"
            f"Shell Risk: {info.get('shell_prob', 0):.2f} | GT Shell: {'Yes' if info.get('is_shell') == 1 else 'No'}"
        )
        if is_hl:
            nx_color.append("#0d9488")
            nx_size.append(34)
        elif is_ctx:
            nx_color.append("#0f2942")
            nx_size.append(22)
        else:
            nx_color.append("#991b1b" if is_susp else "#0f2942")
            nx_size.append(30)

    fig.add_trace(go.Scatter(
        x=nx_x, y=nx_y,
        mode="markers+text",
        marker=dict(size=nx_size, color=nx_color, line=dict(width=2.5, color="#ffffff")),
        text=nx_text,
        textposition="bottom center",
        textfont=dict(size=10, color="#0f172a"),
        hoverinfo="text",
        hovertext=nx_hover,
        showlegend=False,
    ))

    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=12, b=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        annotations=annotations,
        xaxis=dict(visible=False, range=[-2.45, 2.45]),
        yaxis=dict(visible=False, range=[-2.45, 2.45], scaleanchor="x", scaleratio=1),
        dragmode="pan",
    )
    return fig


def build_ego_graph_figure(
    center_key: str,
    df_inv: pd.DataFrame,
    df_comp: pd.DataFrame,
    thresholds: Dict[str, float],
    height: int = 210,
) -> go.Figure:
    """Mini 1-hop neighborhood graph matching Reference Image 4 (Shell Entity Analysis)."""
    sub = df_inv[(df_inv["seller_key"] == center_key) | (df_inv["buyer_key"] == center_key)].head(10)
    G = nx.Graph()
    G.add_node(center_key)
    for _, r in sub.iterrows():
        u, v = str(r["seller_key"]), str(r["buyer_key"])
        risk = float(r.get("pred_prob", 0.0))
        G.add_edge(u, v, risk=risk, amount=float(r["total_amount"]), inv=str(r["invoice_no"]))

    pos = nx.spring_layout(G, seed=42)
    fig = go.Figure()
    for u, v, d in G.edges(data=True):
        is_hi = d["risk"] >= thresholds.get("medium", 0.40)
        fig.add_trace(go.Scatter(
            x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]],
            mode="lines",
            line=dict(color="#b91c1c" if is_hi else "#94a3b8", width=2.0 if is_hi else 1.3),
            hoverinfo="text",
            text=f"{d['inv']} • {format_inr_compact(d['amount'])} • Risk {d['risk']:.2f}",
            showlegend=False,
        ))
    nx_x, nx_y, nx_c, nx_s, nx_h = [], [], [], [], []
    comp_map = df_comp.set_index("entity_key")["company_name"].to_dict() if "entity_key" in df_comp.columns else {}
    for n in G.nodes():
        nx_x.append(pos[n][0])
        nx_y.append(pos[n][1])
        is_c = n == center_key
        nx_c.append("#991b1b" if is_c else "#0f2942")
        nx_s.append(22 if is_c else 14)
        nx_h.append(comp_map.get(n, n.split("::")[-1]))
    fig.add_trace(go.Scatter(
        x=nx_x, y=nx_y, mode="markers",
        marker=dict(size=nx_s, color=nx_c, line=dict(width=2, color="#ffffff")),
        hoverinfo="text", hovertext=nx_h, showlegend=False,
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor="#f8fafc",
        plot_bgcolor="#f8fafc",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def build_global_graph_figure(
    df_inv: pd.DataFrame,
    df_comp: pd.DataFrame,
    thresholds: Dict[str, float],
    flagged_only: bool = False,
    max_nodes: int = 80,
    height: int = 500,
) -> Tuple[go.Figure, int, int]:
    """Interactive global temporal graph matching Reference Image 6 (Temporal Graph Explorer)."""
    df = df_inv.copy()
    if flagged_only and "pred_label" in df.columns:
        df = df[df["pred_label"] == 1]
    elif "pred_prob" in df.columns:
        # Show highest-risk edges first so the graph stays crisp and readable
        df = df.sort_values("pred_prob", ascending=False).head(max_nodes * 2)
    else:
        df = df.head(max_nodes * 2)

    if df.empty:
        return go.Figure(), 0, 0

    G = nx.DiGraph()
    for _, r in df.iterrows():
        u, v = str(r["seller_key"]), str(r["buyer_key"])
        G.add_edge(
            u, v,
            amount=float(r["total_amount"]),
            inv=str(r["invoice_no"]),
            risk=float(r.get("pred_prob", 0.0)),
            flagged=int(r.get("pred_label", 0)),
            ts=str(r["timestamp"]),
        )
        if G.number_of_nodes() >= max_nodes:
            break

    if G.number_of_nodes() == 0:
        return go.Figure(), 0, 0

    pos = nx.spring_layout(G, k=0.75, iterations=40, seed=42)
    comp_map = {}
    if not df_comp.empty and "entity_key" in df_comp.columns:
        comp_map = df_comp.set_index("entity_key").to_dict("index")

    fig = go.Figure()
    hi_x, hi_y, lo_x, lo_y = [], [], [], []
    for u, v, d in G.edges(data=True):
        if d["flagged"] == 1 or d["risk"] >= thresholds.get("medium", 0.40):
            hi_x.extend([pos[u][0], pos[v][0], None])
            hi_y.extend([pos[u][1], pos[v][1], None])
        else:
            lo_x.extend([pos[u][0], pos[v][0], None])
            lo_y.extend([pos[u][1], pos[v][1], None])

    if lo_x:
        fig.add_trace(go.Scatter(
            x=lo_x, y=lo_y, mode="lines",
            line=dict(color="#cbd5e1", width=1.1), hoverinfo="none",
            name="Ordinary Trade",
        ))
    if hi_x:
        fig.add_trace(go.Scatter(
            x=hi_x, y=hi_y, mode="lines",
            line=dict(color="#b91c1c", width=1.9), hoverinfo="none",
            name="Suspicious / Flagged Edge",
        ))

    nx_x, nx_y, nx_c, nx_h, nx_t = [], [], [], [], []
    for n in G.nodes():
        meta = comp_map.get(n, {})
        sp = float(meta.get("shell_prob", 0.0))
        deg = G.degree(n)
        nx_x.append(pos[n][0])
        nx_y.append(pos[n][1])
        if sp >= thresholds.get("high", 0.70):
            nx_c.append("#991b1b")
        elif sp >= thresholds.get("medium", 0.40):
            nx_c.append("#c2410c")
        elif deg >= 3:
            nx_c.append("#0f2942")
        else:
            nx_c.append("#0d9488")
        gstin = meta.get("gstin", n.split("::")[-1])
        nx_t.append(gstin[:5])
        nx_h.append(
            f"<b>{meta.get('company_name', gstin)}</b><br>"
            f"GSTIN: {gstin}<br>"
            f"Type: {meta.get('business_type', '—')}<br>"
            f"Degree: {deg}<br>"
            f"Shell Risk: {sp:.2f} | GT Shell: {'Yes' if meta.get('is_shell') == 1 else 'No'}"
        )

    fig.add_trace(go.Scatter(
        x=nx_x, y=nx_y, mode="markers+text",
        marker=dict(size=18, color=nx_c, line=dict(width=1.8, color="#ffffff")),
        text=nx_t, textfont=dict(size=8, color="#ffffff"),
        textposition="middle center",
        hoverinfo="text", hovertext=nx_h,
        name="GSTIN Entity",
    ))

    fig.update_layout(
        height=height,
        margin=dict(l=6, r=6, t=6, b=6),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        dragmode="pan",
    )
    return fig, G.number_of_nodes(), G.number_of_edges()

