"""
dashboard/styles.py — Unified TaxPulse design tokens and visual CSS theme.

Fixes:
  1. Always-visible, high-contrast sidebar collapse/expand controls compatible with
     both Streamlit 1.66+ (`data-collapsed`) and Streamlit 1.5x (`aria-expanded`).
  2. Dynamic main layout responding to actual sidebar collapsed/expanded state
     (overrides inline re-resizable width, removes leftover left gap, and centers
     content cleanly across every page and breakpoint).
  3. Global WCAG-compliant button, dropdown, tab, and input contrast across all states
     (eliminates dark-on-dark secondary buttons like 'View all flagged ->').

Presentation-layer only: zero impact on T-GNN model, datasets, or backend logic.
"""

import streamlit as st

_TAX_PULSE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --tp-navy: #102248;
    --tp-navy-hover: #1a3366;
    --tp-navy-active: #0b1834;
    --tp-electric: #1253F2;
    --tp-electric-hover: #0e44cc;
    --tp-sidebar-bg: #0a192f;
    --tp-sidebar-surface: #10243e;
    --tp-sidebar-border: #1e3554;
    --tp-sidebar-text: #cbd5e1;
    --tp-canvas: #f4f7fb;
    --tp-card: #ffffff;
    --tp-surface-subtle: #f1f5f9;
    --tp-surface-hover: #eef3fb;
    --tp-surface-active: #e1eaf8;
    --tp-border: #cbd5e1;
    --tp-border-soft: #e2e8f0;
    --tp-text: #102248;
    --tp-text-body: #1e293b;
    --tp-text-muted: #64748b;
    --tp-teal: #0d9488;
    --tp-crimson: #b91c1c;
    --tp-transition: 180ms cubic-bezier(0.22, 1, 0.36, 1);
    --tp-focus-ring: 0 0 0 3px rgba(18, 83, 242, 0.24);
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color-scheme: light;
    background-color: var(--tp-canvas);
    color: var(--tp-text);
}

/* Preserve icon fonts so Material Symbols ligatures never turn into raw text */
[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', sans-serif !important;
}

/* Hide non-essential footer/menu while preserving sidebar header controls */
footer, #MainMenu {
    visibility: hidden;
}

/* ── 1. Header & Sidebar Collapse / Expand Controls ───────────────────────── */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 3.4rem !important;
    z-index: 999 !important; /* stays safely below splash z-index: 999999 */
    pointer-events: none;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] [data-testid="stToolbar"],
header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
header[data-testid="stHeader"] [data-testid="collapsedControl"] {
    pointer-events: auto;
}

/* Always-visible, high-contrast top-left reopen button when sidebar is collapsed */
[data-testid="stExpandSidebarButton"],
button[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button {
    background-color: var(--tp-card) !important;
    color: var(--tp-navy) !important;
    border: 1px solid var(--tp-border) !important;
    border-radius: 10px !important;
    min-width: 40px !important;
    min-height: 40px !important;
    width: 40px !important;
    height: 40px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 8px rgba(16, 34, 72, 0.14) !important;
    opacity: 1 !important;
    visibility: visible !important;
    margin-left: 0.65rem !important;
    margin-top: 0.45rem !important;
    cursor: pointer !important;
    transition: background-color var(--tp-transition), border-color var(--tp-transition), box-shadow var(--tp-transition), color var(--tp-transition) !important;
}
[data-testid="stExpandSidebarButton"]:hover,
button[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"] button:hover {
    background-color: var(--tp-surface-hover) !important;
    border-color: var(--tp-electric) !important;
    color: var(--tp-electric) !important;
    box-shadow: 0 4px 12px rgba(18, 83, 242, 0.18) !important;
}
[data-testid="stExpandSidebarButton"]:focus-visible,
button[data-testid="stExpandSidebarButton"]:focus-visible,
[data-testid="collapsedControl"] button:focus-visible {
    outline: none !important;
    box-shadow: var(--tp-focus-ring) !important;
}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stExpandSidebarButton"] span,
[data-testid="collapsedControl"] button svg,
[data-testid="collapsedControl"] button span {
    color: inherit !important;
    fill: currentColor !important;
    opacity: 1 !important;
}

/* Toolbar action icons (Deploy / menu) readable on light canvas */
[data-testid="stToolbar"] button:not([data-testid="stExpandSidebarButton"]),
[data-testid="stToolbarActionButton"] button {
    color: var(--tp-navy) !important;
    background-color: transparent !important;
    border-radius: 8px !important;
    transition: background-color var(--tp-transition), color var(--tp-transition) !important;
}
[data-testid="stToolbar"] button:not([data-testid="stExpandSidebarButton"]):hover,
[data-testid="stToolbarActionButton"] button:hover {
    background-color: var(--tp-surface-subtle) !important;
    color: var(--tp-electric) !important;
}

/* ── 2. Sidebar & Dynamic Responsive Main Container ───────────────────────── */
/* Supports both Streamlit 1.66+ (data-collapsed) and Streamlit 1.5x (aria-expanded) */
[data-testid="stSidebar"] {
    background-color: var(--tp-sidebar-bg) !important;
    transition: width 220ms ease, min-width 220ms ease, max-width 220ms ease, flex-basis 220ms ease, transform 220ms ease !important;
}
[data-testid="stSidebar"][data-collapsed="false"],
[data-testid="stSidebar"][aria-expanded="true"] {
    border-right: 1px solid #162a45 !important;
    min-width: 248px !important;
    width: 256px !important;
    max-width: 272px !important;
}
[data-testid="stSidebar"][data-collapsed="true"],
[data-testid="stSidebar"][aria-expanded="false"] {
    min-width: 0 !important;
    width: 0 !important;
    max-width: 0 !important;
    flex-basis: 0 !important;
    margin-left: 0 !important;
    border-right: none !important;
    overflow: hidden !important;
    visibility: hidden !important;
    pointer-events: none !important;
    transform: translateX(-100%) !important;
}
[data-testid="stSidebar"][data-collapsed="true"] [data-testid="stSidebarResizeHandle"],
[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarResizeHandle"] {
    display: none !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 0.9rem 0.75rem 0.75rem 0.75rem;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
}

/* Collapse button inside dark navy sidebar (always visible, not hover-only) */
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] {
    color: #e2e8f0 !important;
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 8px !important;
    min-width: 34px !important;
    min-height: 34px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    opacity: 1 !important;
    visibility: visible !important;
    cursor: pointer !important;
    transition: background-color var(--tp-transition), border-color var(--tp-transition), color var(--tp-transition) !important;
}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]:hover {
    background: rgba(255, 255, 255, 0.18) !important;
    border-color: rgba(255, 255, 255, 0.36) !important;
    color: #ffffff !important;
}
[data-testid="stSidebarCollapseButton"] button:focus-visible,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.45) !important;
}
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stSidebarCollapseButton"] button span,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] svg,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] span {
    color: inherit !important;
    fill: currentColor !important;
    opacity: 1 !important;
}

/* Main viewport panel stretches cleanly to fill available space */
[data-testid="stMain"] {
    flex: 1 1 auto !important;
    min-width: 0 !important;
    width: 100% !important;
}

/* Dynamic main content container (expanded sidebar default) */
[data-testid="stMain"] [data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"] > .main .block-container {
    width: 100% !important;
    max-width: 100% !important;
    padding: 2.35rem 1.75rem 2.25rem 1.75rem !important;
    margin-left: auto !important;
    margin-right: auto !important;
    transition: max-width 220ms ease, padding 220ms ease !important;
}

/* When sidebar is collapsed: remove reserved gap & center smoothly */
[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"])
    [data-testid="stMain"] [data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
    [data-testid="stMain"] [data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"])
    > .main .block-container,
[data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
    > .main .block-container {
    max-width: 1400px !important;
    width: 100% !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding: 3.55rem 2.25rem 2.5rem 2.25rem !important;
}

/* Responsive adjustments for tablet & mobile */
@media (max-width: 1024px) {
    [data-testid="stMain"] [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"])
        [data-testid="stMain"] [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
        [data-testid="stMain"] [data-testid="stMainBlockContainer"] {
        padding: 3.5rem 1.25rem 2rem 1.25rem !important;
    }
}
@media (max-width: 768px) {
    [data-testid="stMain"] [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="true"])
        [data-testid="stMain"] [data-testid="stMainBlockContainer"],
    [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][aria-expanded="false"])
        [data-testid="stMain"] [data-testid="stMainBlockContainer"] {
        padding: 3.7rem 0.9rem 1.75rem 0.9rem !important;
    }
    .gs-page-title {
        font-size: 1.32rem !important;
    }
}

/* Targeted sidebar text styling (no destructive wildcard override) */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code {
    color: #94a3b8 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] > label p {
    color: #94a3b8 !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: var(--tp-sidebar-surface) !important;
    border: 1px solid var(--tp-sidebar-border) !important;
    color: #f8fafc !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg {
    color: #f8fafc !important;
    fill: currentColor !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {
    border-color: #3b82f6 !important;
}

/* Sidebar navigation radio styled as crisp dark nav links */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 0.18rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    background: transparent;
    border-radius: 8px;
    padding: 0.54rem 0.85rem;
    margin: 0;
    cursor: pointer;
    transition: background-color var(--tp-transition), color var(--tp-transition), border-color var(--tp-transition);
    border-left: 3px solid transparent;
    width: 100%;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.07);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: #123456 !important;
    border-left: 3px solid #14b8a6 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
    font-size: 0.87rem !important;
    color: var(--tp-sidebar-text);
    margin: 0 !important;
    line-height: 1.3;
}

/* Brand header inside sidebar */
.gs-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.2rem 0.35rem 1.0rem 0.35rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 0.85rem;
}
.gs-brand-logo {
    width: 40px;
    height: 40px;
    border-radius: 9px;
    object-fit: contain;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.28);
}
.gs-brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff !important;
    font-weight: 800;
    font-size: 1rem;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(13, 148, 136, 0.35);
}
.gs-brand-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #ffffff !important;
    line-height: 1.2;
}
.gs-brand-sub {
    font-size: 0.68rem;
    color: #94a3b8 !important;
    line-height: 1.2;
    margin-top: 2px;
}

/* Bottom sidebar user card */
.gs-profile {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.85rem 0.35rem 0.2rem 0.35rem;
    border-top: 1px solid rgba(148, 163, 184, 0.16);
    margin-top: 1.2rem;
}
.gs-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #134e4a;
    border: 1.5px solid #14b8a6;
    color: #ccfbf1 !important;
    font-size: 0.72rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.gs-profile-name {
    font-size: 0.80rem;
    font-weight: 600;
    color: #f8fafc !important;
    line-height: 1.2;
}
.gs-profile-role {
    font-size: 0.67rem;
    color: #94a3b8 !important;
    line-height: 1.2;
    margin-top: 1px;
}

/* ── 3. Global Button & Interactive Control Contrast System ───────────────── */
.stButton > button,
.stDownloadButton > button,
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-tertiary"] {
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;
    min-height: 36px !important;
    padding: 0.42rem 0.9rem !important;
    cursor: pointer !important;
    transition: background-color var(--tp-transition), border-color var(--tp-transition), color var(--tp-transition), box-shadow var(--tp-transition), transform 120ms ease !important;
}

/* Inner spans/paragraphs always inherit parent button color */
.stButton > button *,
.stDownloadButton > button *,
button[data-testid^="stBaseButton-"] * {
    color: inherit !important;
}

/* Primary buttons — solid TaxPulse navy with crisp white text (15.2:1 contrast) */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background-color: var(--tp-navy) !important;
    border: 1px solid var(--tp-navy) !important;
    color: #ffffff !important;
    box-shadow: 0 1px 2px rgba(16, 34, 72, 0.14) !important;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--tp-navy-hover) !important;
    border-color: var(--tp-navy-hover) !important;
    color: #ffffff !important;
    box-shadow: 0 3px 10px rgba(16, 34, 72, 0.22) !important;
}
.stButton > button[kind="primary"]:active,
.stDownloadButton > button[kind="primary"]:active,
button[data-testid="stBaseButton-primary"]:active {
    background-color: var(--tp-navy-active) !important;
    border-color: var(--tp-navy-active) !important;
    transform: translateY(0.5px);
}

/* Secondary & default buttons — crisp white bg + navy text + muted border (15.2:1 contrast) */
.stButton > button[kind="secondary"],
.stDownloadButton > button[kind="secondary"],
.stButton > button:not([kind="primary"]):not([kind="tertiary"]),
.stDownloadButton > button:not([kind="primary"]):not([kind="tertiary"]),
button[data-testid="stBaseButton-secondary"] {
    background-color: var(--tp-card) !important;
    border: 1px solid var(--tp-border) !important;
    color: var(--tp-navy) !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button[kind="secondary"]:hover,
.stButton > button:not([kind="primary"]):not([kind="tertiary"]):hover,
.stDownloadButton > button:not([kind="primary"]):not([kind="tertiary"]):hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background-color: var(--tp-surface-hover) !important;
    border-color: var(--tp-electric) !important;
    color: var(--tp-navy) !important;
    box-shadow: 0 2px 6px rgba(18, 83, 242, 0.12) !important;
}
.stButton > button[kind="secondary"]:active,
.stDownloadButton > button[kind="secondary"]:active,
button[data-testid="stBaseButton-secondary"]:active {
    background-color: var(--tp-surface-active) !important;
    border-color: var(--tp-electric-hover) !important;
    color: var(--tp-navy) !important;
    transform: translateY(0.5px);
}

/* Tertiary / ghost buttons */
button[data-testid="stBaseButton-tertiary"],
.stButton > button[kind="tertiary"] {
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: var(--tp-navy) !important;
}
button[data-testid="stBaseButton-tertiary"]:hover,
.stButton > button[kind="tertiary"]:hover {
    background-color: var(--tp-surface-subtle) !important;
    color: var(--tp-electric) !important;
}

/* Focus-visible accessibility ring */
.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
button[data-testid^="stBaseButton-"]:focus-visible {
    outline: none !important;
    box-shadow: var(--tp-focus-ring) !important;
}

/* Disabled state — clearly muted, never confused with active */
.stButton > button:disabled,
.stDownloadButton > button:disabled,
button[data-testid^="stBaseButton-"]:disabled {
    background-color: var(--tp-surface-subtle) !important;
    border-color: var(--tp-border-soft) !important;
    color: #94a3b8 !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
    opacity: 0.78 !important;
}

/* Main-area inputs, selectboxes, number inputs & dropdown popovers */
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"] > div,
[data-testid="stMain"] input {
    background-color: var(--tp-card) !important;
    color: var(--tp-navy) !important;
    border-color: var(--tp-border) !important;
    border-radius: 8px !important;
}
[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] svg {
    color: var(--tp-navy) !important;
    fill: currentColor !important;
}
[data-testid="stMain"] [data-baseweb="select"] > div:focus-within,
[data-testid="stMain"] [data-baseweb="input"] > div:focus-within {
    border-color: var(--tp-electric) !important;
    box-shadow: var(--tp-focus-ring) !important;
}

/* Number input +/- stepper buttons */
[data-testid="stMain"] [data-testid="stNumberInput"] button {
    background-color: var(--tp-surface-subtle) !important;
    color: var(--tp-navy) !important;
    border-color: var(--tp-border-soft) !important;
}
[data-testid="stMain"] [data-testid="stNumberInput"] button:hover {
    background-color: var(--tp-surface-hover) !important;
    color: var(--tp-electric) !important;
}

/* Dropdown popover list */
[data-baseweb="popover"] ul,
[data-baseweb="menu"],
[role="listbox"] {
    background-color: var(--tp-card) !important;
    color: var(--tp-navy) !important;
    border: 1px solid var(--tp-border-soft) !important;
    border-radius: 8px !important;
}
[role="option"] {
    color: var(--tp-navy) !important;
    background-color: var(--tp-card) !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
    background-color: var(--tp-surface-hover) !important;
    color: var(--tp-navy) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: var(--tp-text-muted) !important;
    font-weight: 600 !important;
    transition: color var(--tp-transition) !important;
}
button[data-baseweb="tab"]:hover,
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--tp-navy) !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: var(--tp-electric) !important;
}

/* ── 4. Typography, Cards, KPIs, Tables & Badges ──────────────────────────── */
.gs-page-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: var(--tp-navy);
    letter-spacing: -0.02em;
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    line-height: 1.2;
    margin: 0;
}
.gs-page-sub {
    font-size: 0.86rem;
    color: var(--tp-text-muted);
    margin: 4px 0 0 0;
}
.gs-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    vertical-align: middle;
}
.gs-pill-teal { background: #ccfbf1; color: #0f766e; }
.gs-pill-amber { background: #fef3c7; color: #92400e; }
.gs-pill-red { background: #fee2e2; color: #b91c1c; }
.gs-pill-navy { background: #e2e8f0; color: #0f2942; }
.gs-pill-slate { background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0; }

.gs-meta-pill {
    display: inline-block;
    background: var(--tp-card);
    border: 1px solid var(--tp-border-soft);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.76rem;
    font-weight: 500;
    color: #334155;
    white-space: nowrap;
}

.gs-card {
    background: var(--tp-card);
    border: 1px solid var(--tp-border-soft);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    margin-bottom: 0.85rem;
}
.gs-card-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--tp-navy);
    margin: 0 0 2px 0;
}
.gs-card-sub {
    font-size: 0.76rem;
    color: var(--tp-text-muted);
    margin: 0 0 10px 0;
}

.gs-kpi {
    background: var(--tp-card);
    border: 1px solid var(--tp-border-soft);
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    height: 100%;
    min-height: 118px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.gs-kpi-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
}
.gs-kpi-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--tp-text-muted);
    line-height: 1.3;
}
.gs-kpi-icon { font-size: 1.0rem; line-height: 1; flex-shrink: 0; }
.gs-kpi-val {
    font-size: 1.65rem;
    font-weight: 800;
    color: var(--tp-navy);
    line-height: 1.15;
    margin: 8px 0 4px 0;
    letter-spacing: -0.02em;
}
.gs-kpi-val-red { color: var(--tp-crimson); }
.gs-kpi-val-teal { color: #0f766e; }
.gs-kpi-sub { font-size: 0.72rem; color: var(--tp-text-muted); }

.gs-notice {
    background: #eef4fb;
    border: 1px solid #d5e3f3;
    border-radius: 10px;
    padding: 0.68rem 0.95rem;
    font-size: 0.79rem;
    color: #334155;
    margin-bottom: 0.85rem;
}

.gs-bar-row { margin-bottom: 0.85rem; }
.gs-bar-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    margin-bottom: 4px;
    color: var(--tp-navy);
    font-weight: 600;
}
.gs-bar-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: var(--tp-border-soft);
    overflow: hidden;
}
.gs-bar-fill { height: 100%; border-radius: 999px; }

.gs-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.77rem;
}
.gs-table th {
    text-align: left;
    padding: 8px 8px;
    background: #f8fafc;
    color: var(--tp-text-muted);
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 1px solid var(--tp-border-soft);
}
.gs-table td {
    padding: 8px 8px;
    border-bottom: 1px solid var(--tp-surface-subtle);
    color: var(--tp-text-body);
    vertical-align: middle;
}
.gs-table tr:last-child td { border-bottom: none; }
.gs-table tr:hover td { background: #f8fafc; }

.gs-mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.72rem;
}

.gs-cm-tile {
    border-radius: 10px;
    padding: 1.05rem 0.9rem;
    text-align: center;
    border: 1px solid var(--tp-border-soft);
}
.gs-cm-label { font-size: 0.73rem; font-weight: 600; color: #475569; margin-bottom: 6px; }
.gs-cm-val { font-size: 1.55rem; font-weight: 800; color: var(--tp-navy); line-height: 1.1; }
.gs-cm-pct { font-size: 0.71rem; color: var(--tp-text-muted); margin-top: 4px; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--tp-card);
    border: 1px solid var(--tp-border-soft) !important;
    border-radius: 12px !important;
    padding: 0.85rem 1.0rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

.gs-chain-box {
    background: #f8fafc;
    border: 1px solid var(--tp-border-soft);
    border-radius: 8px;
    padding: 8px 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.71rem;
    color: #334155;
    line-height: 1.55;
}

.gs-ds-active {
    border: 1.5px solid var(--tp-teal) !important;
    background: #f0fdfa !important;
}

div[data-testid="stSelectbox"] > label p,
div[data-testid="stTextInput"] > label p,
div[data-testid="stSlider"] > label p,
div[data-testid="stNumberInput"] > label p {
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
}
"""


def _compact_css(raw: str) -> str:
    """Strip blank lines and leading indentation so CommonMark never wraps CSS in <pre><code>."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def inject_css() -> None:
    css = _compact_css(_TAX_PULSE_CSS)
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
