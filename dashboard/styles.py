"""
dashboard/styles.py — Unified TaxPulse design tokens and visual CSS theme.

Architecture:
  - Strictly separated dark sidebar tokens (--tp-sb-*) scoped to [data-testid="stSidebar"]
    and light main dashboard tokens (--tp-*) scoped to [data-testid="stMain"].
  - Compatible with both Streamlit 1.66+ (React Aria radio/selectbox, data-collapsed)
    and Streamlit 1.5x (BaseWeb radio/selectbox, aria-expanded).
  - Compact CSS emission (_compact_css) prevents CommonMark code-block parsing.
  - Zero broad global wildcard color overrides.

Presentation-layer only: zero impact on T-GNN model, datasets, or backend logic.
"""

import streamlit as st

_TAX_PULSE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ── Design Tokens (Dark Sidebar & Light Dashboard Strictly Separated) ──── */
:root {
    /* Main light dashboard tokens */
    --tp-navy: #102248;
    --tp-navy-hover: #1a3366;
    --tp-navy-active: #0b1834;
    --tp-electric: #1253F2;
    --tp-electric-hover: #0e44cc;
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

    /* Dark sidebar tokens */
    --tp-sb-bg: #071C30;
    --tp-sb-surface: #102B45;
    --tp-sb-active-bg: #12365A;
    --tp-sb-hover-bg: #102B45;
    --tp-sb-text: #F1F5F9;
    --tp-sb-text-secondary: #CBD5E1;
    --tp-sb-text-muted: #94A3B8;
    --tp-sb-active-text: #FFFFFF;
    --tp-sb-accent: #3B82F6;
    --tp-sb-divider: #233B53;
    --tp-sb-focus-ring: 0 0 0 3px rgba(59, 130, 246, 0.42);
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color-scheme: light;
    background-color: var(--tp-canvas);
}

/* Preserve Material Symbols icon font ligatures */
[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', sans-serif !important;
}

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

/* Toolbar actions (Deploy / menu) readable on light canvas */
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

/* ── 2. Dark Sidebar Surface (Strictly Scoped to [data-testid="stSidebar"]) ─ */
[data-testid="stSidebar"] {
    background-color: var(--tp-sb-bg) !important;
    color: var(--tp-sb-text) !important;
    color-scheme: dark;
    transition: width 220ms ease, min-width 220ms ease, max-width 220ms ease, flex-basis 220ms ease, transform 220ms ease !important;
}
[data-testid="stSidebar"][data-collapsed="false"],
[data-testid="stSidebar"][aria-expanded="true"] {
    border-right: 1px solid var(--tp-sb-divider) !important;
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

/* Collapse button inside dark sidebar (always visible, not hover-only) */
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] {
    color: var(--tp-sb-text) !important;
    background-color: var(--tp-sb-surface) !important;
    border: 1px solid var(--tp-sb-divider) !important;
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
    background-color: var(--tp-sb-active-bg) !important;
    border-color: var(--tp-sb-accent) !important;
    color: var(--tp-sb-active-text) !important;
}
[data-testid="stSidebarCollapseButton"] button:focus-visible,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]:focus-visible {
    outline: none !important;
    box-shadow: var(--tp-sb-focus-ring) !important;
}
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stSidebarCollapseButton"] button span,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] svg,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] span {
    color: inherit !important;
    fill: currentColor !important;
    opacity: 1 !important;
}

/* Sidebar typography: headings, markdown text, captions, inline code, dividers */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] h5,
[data-testid="stSidebar"] h6 {
    color: var(--tp-sb-text) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {
    color: var(--tp-sb-text-secondary);
}
[data-testid="stSidebar"] hr {
    border-color: var(--tp-sb-divider) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] span {
    color: var(--tp-sb-text-secondary) !important;
    font-size: 0.76rem !important;
    line-height: 1.4 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] code {
    background-color: var(--tp-sb-surface) !important;
    color: var(--tp-sb-text) !important;
    border: 1px solid var(--tp-sb-divider) !important;
    border-radius: 4px !important;
    padding: 1px 5px !important;
    font-size: 0.71rem !important;
}

/* Sidebar widget labels (Active Dataset, etc.) */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stSelectbox"] > label p,
[data-testid="stSidebar"] [data-testid="stTextInput"] > label p,
[data-testid="stSidebar"] [data-testid="stCheckbox"] label p,
[data-testid="stSidebar"] [data-testid="stToggle"] label p {
    color: var(--tp-sb-text-muted) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* Sidebar Selectbox — Streamlit 1.66+ React Aria ComboBox */
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
    background-color: var(--tp-sb-surface) !important;
    border: 1px solid var(--tp-sb-divider) !important;
    border-radius: 8px !important;
    color: var(--tp-sb-text) !important;
    transition: border-color var(--tp-transition), box-shadow var(--tp-transition) !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"]:hover,
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div:hover {
    border-color: var(--tp-sb-accent) !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-focus-within],
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div:focus-within {
    border-color: var(--tp-sb-accent) !important;
    box-shadow: var(--tp-sb-focus-ring) !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {
    background-color: transparent !important;
    color: var(--tp-sb-text) !important;
    -webkit-text-fill-color: var(--tp-sb-text) !important;
    caret-color: var(--tp-sb-text) !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input::placeholder {
    color: var(--tp-sb-text-muted) !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] button[aria-label="Clear selection"] {
    background-color: transparent !important;
    border: none !important;
    color: var(--tp-sb-text-secondary) !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] button svg {
    color: var(--tp-sb-text-secondary) !important;
    fill: currentColor !important;
}

/* Sidebar Selectbox — Streamlit 1.5x BaseWeb fallback */
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: var(--tp-sb-surface) !important;
    border: 1px solid var(--tp-sb-divider) !important;
    color: var(--tp-sb-text) !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color: var(--tp-sb-text) !important;
    fill: currentColor !important;
}

/* Sidebar Navigation Radio — Streamlit 1.66+ React Aria ([data-testid="stRadioOption"]) */
[data-testid="stSidebar"] [data-testid="stRadio"] > [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stRadioGroup"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 0.22rem !important;
}
/* Hide native radio circle safely without hiding label markdown */
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]),
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
/* Default nav item state (always readable without hovering: 11.61:1 contrast) */
[data-testid="stSidebar"] [data-testid="stRadioOption"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    padding: 0.56rem 0.85rem !important;
    margin: 0 !important;
    border-radius: 8px !important;
    border-left: 3px solid transparent !important;
    background-color: transparent !important;
    color: var(--tp-sb-text-secondary) !important;
    cursor: pointer !important;
    transition: background-color var(--tp-transition), color var(--tp-transition), border-color var(--tp-transition), box-shadow var(--tp-transition) !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
    color: var(--tp-sb-text-secondary) !important;
    font-size: 0.87rem !important;
    font-weight: 500 !important;
    margin: 0 !important;
    line-height: 1.35 !important;
    transition: color var(--tp-transition) !important;
}
/* Hover nav item state (subtle highlight: 13.19:1 contrast) */
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover,
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-hovered="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background-color: var(--tp-sb-hover-bg) !important;
    color: var(--tp-sb-text) !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-hovered="true"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover p {
    color: var(--tp-sb-text) !important;
}
/* Selected / active nav item state (12.35:1 contrast with #3B82F6 accent) */
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
[data-testid="stSidebar"] [data-selected="true"] > [data-testid="stRadioOption"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: var(--tp-sb-active-bg) !important;
    border-left: 3px solid var(--tp-sb-accent) !important;
    color: var(--tp-sb-active-text) !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-selected="true"] > [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] p,
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
    color: var(--tp-sb-active-text) !important;
    font-weight: 600 !important;
}
/* Focus-visible nav item state */
[data-testid="stSidebar"] [data-testid="stRadioOption"]:focus-visible,
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-focus-visible="true"],
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:focus-visible) {
    outline: none !important;
    box-shadow: var(--tp-sb-focus-ring) !important;
}
/* Disabled nav item state */
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-disabled="true"],
[data-testid="stSidebar"] [data-disabled="true"] > [data-testid="stRadioOption"],
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:disabled) {
    color: var(--tp-sb-text-muted) !important;
    opacity: 0.62 !important;
    cursor: not-allowed !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-disabled="true"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-disabled="true"] > [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {
    color: var(--tp-sb-text-muted) !important;
}

/* Sidebar buttons (isolated dark styling, never affected by light dashboard buttons) */
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button {
    background-color: var(--tp-sb-surface) !important;
    color: var(--tp-sb-text) !important;
    border: 1px solid var(--tp-sb-divider) !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    transition: background-color var(--tp-transition), border-color var(--tp-transition), color var(--tp-transition) !important;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stDownloadButton > button:hover {
    background-color: var(--tp-sb-active-bg) !important;
    border-color: var(--tp-sb-accent) !important;
    color: var(--tp-sb-active-text) !important;
}
[data-testid="stSidebar"] .stButton > button:focus-visible,
[data-testid="stSidebar"] .stDownloadButton > button:focus-visible {
    outline: none !important;
    box-shadow: var(--tp-sb-focus-ring) !important;
}

/* Sidebar status alerts & expanders */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: var(--tp-sb-surface) !important;
    color: var(--tp-sb-text) !important;
    border: 1px solid var(--tp-sb-divider) !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: var(--tp-sb-text) !important;
}

/* Brand header inside sidebar */
.gs-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.2rem 0.35rem 1.0rem 0.35rem;
    border-bottom: 1px solid var(--tp-sb-divider);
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
    background: linear-gradient(135deg, #1253F2 0%, #3B82F6 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--tp-sb-active-text) !important;
    font-weight: 800;
    font-size: 1rem;
    flex-shrink: 0;
}
.gs-brand-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--tp-sb-text) !important;
    line-height: 1.2;
}
.gs-brand-sub {
    font-size: 0.68rem;
    color: var(--tp-sb-text-muted) !important;
    line-height: 1.2;
    margin-top: 2px;
}

/* Bottom sidebar user card */
.gs-profile {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.85rem 0.35rem 0.2rem 0.35rem;
    border-top: 1px solid var(--tp-sb-divider);
    margin-top: 1.2rem;
}
.gs-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: var(--tp-sb-active-bg);
    border: 1.5px solid var(--tp-sb-accent);
    color: var(--tp-sb-active-text) !important;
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
    color: var(--tp-sb-text) !important;
    line-height: 1.2;
}
.gs-profile-role {
    font-size: 0.67rem;
    color: var(--tp-sb-text-muted) !important;
    line-height: 1.2;
    margin-top: 1px;
}

/* ── 3. Main Light Dashboard Layout & Responsive Centering ────────────────── */
[data-testid="stMain"] {
    flex: 1 1 auto !important;
    min-width: 0 !important;
    width: 100% !important;
    background-color: var(--tp-canvas);
    color: var(--tp-text);
    color-scheme: light;
}
[data-testid="stMain"] [data-testid="stMainBlockContainer"],
[data-testid="stAppViewContainer"] > .main .block-container {
    width: 100% !important;
    max-width: 100% !important;
    padding: 2.35rem 1.75rem 2.25rem 1.75rem !important;
    margin-left: auto !important;
    margin-right: auto !important;
    transition: max-width 220ms ease, padding 220ms ease !important;
}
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

/* ── 4. Main Dashboard Buttons & Controls (Strictly Scoped to stMain) ─────── */
[data-testid="stMain"] .stButton > button,
[data-testid="stMain"] .stDownloadButton > button,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] button[data-testid="stBaseButton-tertiary"] {
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    line-height: 1.35 !important;
    min-height: 36px !important;
    padding: 0.42rem 0.9rem !important;
    cursor: pointer !important;
    transition: background-color var(--tp-transition), border-color var(--tp-transition), color var(--tp-transition), box-shadow var(--tp-transition), transform 120ms ease !important;
}
[data-testid="stMain"] .stButton > button *,
[data-testid="stMain"] .stDownloadButton > button *,
[data-testid="stMain"] button[data-testid^="stBaseButton-"] * {
    color: inherit !important;
}

/* Primary buttons — solid TaxPulse navy with crisp white text (15.62:1) */
[data-testid="stMain"] .stButton > button[kind="primary"],
[data-testid="stMain"] .stDownloadButton > button[kind="primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {
    background-color: var(--tp-navy) !important;
    border: 1px solid var(--tp-navy) !important;
    color: #ffffff !important;
    box-shadow: 0 1px 2px rgba(16, 34, 72, 0.14) !important;
}
[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
[data-testid="stMain"] .stDownloadButton > button[kind="primary"]:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--tp-navy-hover) !important;
    border-color: var(--tp-navy-hover) !important;
    color: #ffffff !important;
    box-shadow: 0 3px 10px rgba(16, 34, 72, 0.22) !important;
}
[data-testid="stMain"] .stButton > button[kind="primary"]:active,
[data-testid="stMain"] .stDownloadButton > button[kind="primary"]:active,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:active {
    background-color: var(--tp-navy-active) !important;
    border-color: var(--tp-navy-active) !important;
    transform: translateY(0.5px);
}

/* Secondary & default buttons — white bg + navy text + muted border (15.62:1) */
[data-testid="stMain"] .stButton > button[kind="secondary"],
[data-testid="stMain"] .stDownloadButton > button[kind="secondary"],
[data-testid="stMain"] .stButton > button:not([kind="primary"]):not([kind="tertiary"]),
[data-testid="stMain"] .stDownloadButton > button:not([kind="primary"]):not([kind="tertiary"]),
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] {
    background-color: var(--tp-card) !important;
    border: 1px solid var(--tp-border) !important;
    color: var(--tp-navy) !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}
[data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
[data-testid="stMain"] .stDownloadButton > button[kind="secondary"]:hover,
[data-testid="stMain"] .stButton > button:not([kind="primary"]):not([kind="tertiary"]):hover,
[data-testid="stMain"] .stDownloadButton > button:not([kind="primary"]):not([kind="tertiary"]):hover,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover {
    background-color: var(--tp-surface-hover) !important;
    border-color: var(--tp-electric) !important;
    color: var(--tp-navy) !important;
    box-shadow: 0 2px 6px rgba(18, 83, 242, 0.12) !important;
}
[data-testid="stMain"] .stButton > button[kind="secondary"]:active,
[data-testid="stMain"] .stDownloadButton > button[kind="secondary"]:active,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:active {
    background-color: var(--tp-surface-active) !important;
    border-color: var(--tp-electric-hover) !important;
    color: var(--tp-navy) !important;
    transform: translateY(0.5px);
}

/* Tertiary / ghost buttons */
[data-testid="stMain"] button[data-testid="stBaseButton-tertiary"],
[data-testid="stMain"] .stButton > button[kind="tertiary"] {
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: var(--tp-navy) !important;
}
[data-testid="stMain"] button[data-testid="stBaseButton-tertiary"]:hover,
[data-testid="stMain"] .stButton > button[kind="tertiary"]:hover {
    background-color: var(--tp-surface-subtle) !important;
    color: var(--tp-electric) !important;
}

/* Focus-visible & disabled states (main dashboard) */
[data-testid="stMain"] .stButton > button:focus-visible,
[data-testid="stMain"] .stDownloadButton > button:focus-visible,
[data-testid="stMain"] button[data-testid^="stBaseButton-"]:focus-visible {
    outline: none !important;
    box-shadow: var(--tp-focus-ring) !important;
}
[data-testid="stMain"] .stButton > button:disabled,
[data-testid="stMain"] .stDownloadButton > button:disabled,
[data-testid="stMain"] button[data-testid^="stBaseButton-"]:disabled {
    background-color: var(--tp-surface-subtle) !important;
    border-color: var(--tp-border-soft) !important;
    color: #94a3b8 !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
    opacity: 0.78 !important;
}

/* Main-area inputs, selectboxes & number inputs */
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"] > div,
[data-testid="stMain"] [data-testid="stSelectbox"] [role="group"],
[data-testid="stMain"] input {
    background-color: var(--tp-card) !important;
    color: var(--tp-navy) !important;
    border-color: var(--tp-border) !important;
    border-radius: 8px !important;
}
[data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] svg,
[data-testid="stMain"] [data-testid="stSelectbox"] button[aria-label="Open"] svg {
    color: var(--tp-navy) !important;
    fill: currentColor !important;
}
[data-testid="stMain"] [data-testid="stNumberInput"] button {
    background-color: var(--tp-surface-subtle) !important;
    color: var(--tp-navy) !important;
    border-color: var(--tp-border-soft) !important;
}
[data-testid="stMain"] [data-testid="stNumberInput"] button:hover {
    background-color: var(--tp-surface-hover) !important;
    color: var(--tp-electric) !important;
}

/* Main-area form labels */
[data-testid="stMain"] [data-testid="stSelectbox"] > label p,
[data-testid="stMain"] [data-testid="stTextInput"] > label p,
[data-testid="stMain"] [data-testid="stSlider"] > label p,
[data-testid="stMain"] [data-testid="stNumberInput"] > label p {
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
}

/* Tabs */
[data-testid="stMain"] button[data-baseweb="tab"] {
    color: var(--tp-text-muted) !important;
    font-weight: 600 !important;
    transition: color var(--tp-transition) !important;
}
[data-testid="stMain"] button[data-baseweb="tab"]:hover,
[data-testid="stMain"] button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--tp-navy) !important;
}
[data-testid="stMain"] div[data-baseweb="tab-highlight"] {
    background-color: var(--tp-electric) !important;
}

/* Portal dropdown popovers (rendered outside sidebar/main in React Portal) */
[data-testid="stSelectboxVirtualDropdown"],
[data-baseweb="popover"] ul,
[data-baseweb="menu"],
[role="listbox"] {
    background-color: var(--tp-card) !important;
    color: var(--tp-navy) !important;
    border: 1px solid var(--tp-border-soft) !important;
    border-radius: 8px !important;
    box-shadow: 0 8px 24px rgba(16, 34, 72, 0.12) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"],
[role="listbox"] [role="option"] {
    color: var(--tp-navy) !important;
    background-color: var(--tp-card) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered] [data-item-hl],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused] [data-item-hl],
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
[role="listbox"] [role="option"]:hover,
[role="listbox"] [role="option"][aria-selected="true"] {
    background-color: var(--tp-surface-hover) !important;
    color: var(--tp-navy) !important;
}

/* ── 5. Typography, Cards, KPIs, Tables & Badges ──────────────────────────── */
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
"""


def _compact_css(raw: str) -> str:
    """Strip blank lines and leading indentation so CommonMark never wraps CSS in <pre><code>."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def inject_css() -> None:
    css = _compact_css(_TAX_PULSE_CSS)
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
