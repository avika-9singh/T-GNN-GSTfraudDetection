"""
app.py — Tax Pulse Streamlit Dashboard entry point.
Run with:  streamlit run app.py
"""

import base64
import os
import sys

import streamlit as st

# Ensure project root is importable regardless of launch directory
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import (
    DATA_ROOT,
    FAVICON_PATH,
    LOGO_PATH,
    METRICS_DIR,
    ensure_directories,
    extract_folder_name,
    format_dataset_display,
    load_settings,
)
from dashboard.pages import (
    render_circular_trading,
    render_dataset_management,
    render_fraud_detection,
    render_graph_visualization,
    render_model_performance,
    render_overview,
    render_reports,
    render_settings,
    render_shell_entities,
    render_transaction_explorer,
)
from dashboard.platform_pages import (
    render_experiment_history,
    render_model_registry,
    render_model_training,
    render_platform_datasets,
)
from dashboard.styles import inject_css
from dashboard.splash import render_splash_screen
from dashboard.utils import cached_discover_datasets, cached_load_artifacts
from discovery import scan_and_register_all
from registry import init_db, list_datasets

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tax Pulse — Fraud Detection & Temporal Graph Intelligence",
    page_icon=FAVICON_PATH if os.path.isfile(FAVICON_PATH) else "🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Cinematic 3-Second Splash Screen (Once Per Session; Zero Flash) ───────────
# Emitted BEFORE DB/dataset initialization so the intro overlaps startup work.
render_splash_screen()

ensure_directories()
init_db()
if not list_datasets():
    scan_and_register_all(include_legacy_import=True)
inject_css()
settings = load_settings()

NAV_ITEMS = [
    ("Overview", "▦  Overview"),
    ("Dataset Management", "🗂️  Dataset Management"),
    ("Model Training", "🚀  Model Training"),
    ("Model Registry", "📦  Model Registry"),
    ("Experiment History", "🧪  Experiment History"),
    ("Fraud Detection", "🛡️  Fraud Detection"),
    ("Circular Trading Networks", "🕸️  Circular Trading Networks"),
    ("Shell Entity Analysis", "🏢  Shell Entity Analysis"),
    ("Transaction Explorer", "🧾  Transaction Explorer"),
    ("Graph Visualization", "🔗  Graph Visualization"),
    ("Model Performance", "📊  Model Performance"),
    ("Reports", "📄  Reports"),
    ("Settings", "⚙️  Settings"),
]
NAV_KEYS = [k for k, _ in NAV_ITEMS]
NAV_LABEL_MAP = dict(NAV_ITEMS)

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Overview"
if "active_dataset" not in st.session_state:
    st.session_state["active_dataset"] = "dataset_01"

# ── Sidebar (Matching Reference Deep Navy #0a192f Design) ─────────────────────
def _logo_img_tag() -> str:
    if os.path.isfile(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" alt="Tax Pulse Logo" class="gs-brand-logo" />'
    return '<div class="gs-brand-icon">TP</div>'


with st.sidebar:
    st.markdown(
        f"""
        <div class="gs-brand">
          {_logo_img_tag()}
          <div>
            <div class="gs-brand-title">Tax Pulse</div>
            <div class="gs-brand-sub">Fraud Detection • T-GNN</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Active dataset switcher dynamically populated from deduplicated SQLite registry
    # (displays Dataset 1 through Dataset 18 + Combined + ANY future unique dataset!)
    import re
    reg_datasets = list_datasets()
    def _ds_sort(rec):
        fname = extract_folder_name(rec["folder_path"])
        m = re.match(r"^dataset_(\d+)$", fname)
        return (0, int(m.group(1)), fname) if m else (1, 0, fname)
    reg_datasets_sorted = sorted(reg_datasets, key=_ds_sort)
    available_ds = [extract_folder_name(d["folder_path"]) for d in reg_datasets_sorted if extract_folder_name(d["folder_path"])]
    ds_status_map = {
        extract_folder_name(d["folder_path"]): (
            "Trained" if d.get("models_used") else "Untrained"
        )
        for d in reg_datasets_sorted
    }
    ds_role_map = {
        extract_folder_name(d["folder_path"]): d.get("role", "unassigned")
        for d in reg_datasets_sorted
    }
    if not available_ds:
        available_ds = cached_discover_datasets(DATA_ROOT)
    ds_options = available_ds + (["combined"] if len(available_ds) >= 2 else [])
    if st.session_state["active_dataset"] not in ds_options and ds_options:
        st.session_state["active_dataset"] = ds_options[0]

    current_idx = ds_options.index(st.session_state["active_dataset"]) if st.session_state["active_dataset"] in ds_options else 0
    selected_ds = st.selectbox(
        "Active Dataset",
        ds_options,
        index=current_idx,
        format_func=lambda k: format_dataset_display(k),
        key="sidebar_ds_select",
    )
    if selected_ds != st.session_state["active_dataset"]:
        st.session_state["active_dataset"] = selected_ds
        st.rerun()

    if selected_ds == "combined":
        st.caption("● Trained (Legacy 1–6) • Combined")
    else:
        st_lbl = ds_status_map.get(selected_ds, "Untrained")
        rl_lbl = ds_role_map.get(selected_ds, "unassigned")
        dot = "🟢" if st_lbl == "Trained" else "⚪"
        st.caption(f"{dot} {st_lbl} • Role: `{rl_lbl}`")

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Navigation radio styled as dark sidebar menu items
    nav_idx = NAV_KEYS.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in NAV_KEYS else 0
    chosen_page = st.radio(
        "Navigation",
        NAV_KEYS,
        index=nav_idx,
        format_func=lambda k: NAV_LABEL_MAP[k],
        key="sidebar_nav_radio",
    )
    if chosen_page != st.session_state["nav_page"]:
        st.session_state["nav_page"] = chosen_page
        st.rerun()

    # Profile card at bottom of sidebar
    st.markdown(
        """
        <div style="margin-top:auto;"></div>
        <div class="gs-profile">
          <div class="gs-avatar">AS</div>
          <div>
            <div class="gs-profile-name">Avika Singh</div>
            <div class="gs-profile-role">B.Tech CSE • Investigator</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Load Cached Artifacts for Active Dataset ──────────────────────────────────
active_ds = extract_folder_name(st.session_state["active_dataset"]) if st.session_state["active_dataset"] != "combined" else "combined"
st.session_state["active_dataset"] = active_ds
# Use file mtime as cache-bust key so newly completed pipeline runs appear immediately
met_path = os.path.join(METRICS_DIR, f"{active_ds}_metrics.json")
mtime_bust = os.path.getmtime(met_path) if os.path.isfile(met_path) else 0.0
artifacts = cached_load_artifacts(active_ds, cache_bust=mtime_bust)
if artifacts.get("missing"):
    st.warning(f"⚠️ Could not load dataset `{active_ds}`: {artifacts.get('missing_reason', 'File not found.')}")

# ── Route to Active Page ──────────────────────────────────────────────────────
page_dispatch = {
    "Overview": render_overview,
    "Dataset Management": render_platform_datasets,
    "Model Training": render_model_training,
    "Model Registry": render_model_registry,
    "Experiment History": render_experiment_history,
    "Fraud Detection": render_fraud_detection,
    "Circular Trading Networks": render_circular_trading,
    "Shell Entity Analysis": render_shell_entities,
    "Transaction Explorer": render_transaction_explorer,
    "Graph Visualization": render_graph_visualization,
    "Model Performance": render_model_performance,
    "Reports": render_reports,
    "Settings": render_settings,
}

page_fn = page_dispatch.get(st.session_state["nav_page"], render_overview)
page_fn(active_ds, settings, artifacts)

