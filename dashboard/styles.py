"""
dashboard/styles.py — Visual CSS theme faithfully reproducing the Tax Pulse
reference dashboard (deep navy sidebar #0a192f, crisp white cards, slate canvas #f4f7fb,
teal/amber/crimson semantic accents).
"""

import streamlit as st


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Main canvas */
        .stApp {
            background-color: #f4f7fb;
            color: #0f172a;
        }
        [data-testid="stAppViewContainer"] > .main .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.0rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 100%;
        }

        /* Hide default Streamlit chrome while keeping sidebar toggle */
        header[data-testid="stHeader"] {
            background: transparent;
            height: 2.2rem;
        }
        footer, #MainMenu { visibility: hidden; }

        /* Deep navy sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0a192f !important;
            border-right: 1px solid #162a45;
            min-width: 248px !important;
            max-width: 260px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding: 1.0rem 0.75rem 0.75rem 0.75rem;
            display: flex;
            flex-direction: column;
            min-height: 100vh;
        }
        section[data-testid="stSidebar"] * {
            color: #cbd5e1;
        }

        /* Hide radio circles inside sidebar navigation */
        section[data-testid="stSidebar"] [data-testid="stRadio"] > label {
            display: none !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.18rem;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
            background: transparent;
            border-radius: 8px;
            padding: 0.56rem 0.85rem;
            margin: 0;
            cursor: pointer;
            transition: background 0.15s ease, color 0.15s ease;
            border-left: 3px solid transparent;
            width: 100%;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
            background: rgba(255, 255, 255, 0.06);
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"],
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
            background: #123456 !important;
            border-left: 3px solid #14b8a6 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] p,
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
            font-size: 0.87rem !important;
            color: #cbd5e1;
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

        /* Page header */
        .gs-page-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            letter-spacing: -0.02em;
            display: inline-flex;
            align-items: center;
            gap: 10px;
            line-height: 1.2;
            margin: 0;
        }
        .gs-page-sub {
            font-size: 0.86rem;
            color: #64748b;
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

        /* Meta info pill top right */
        .gs-meta-pill {
            display: inline-block;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 6px 12px;
            font-size: 0.76rem;
            font-weight: 500;
            color: #334155;
            white-space: nowrap;
        }

        /* White card container */
        .gs-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.85rem;
        }
        .gs-card-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 2px 0;
        }
        .gs-card-sub {
            font-size: 0.76rem;
            color: #64748b;
            margin: 0 0 10px 0;
        }

        /* KPI cards */
        .gs-kpi {
            background: #ffffff;
            border: 1px solid #e2e8f0;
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
            color: #64748b;
            line-height: 1.3;
        }
        .gs-kpi-icon {
            font-size: 1.0rem;
            line-height: 1;
            flex-shrink: 0;
        }
        .gs-kpi-val {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.15;
            margin: 8px 0 4px 0;
            letter-spacing: -0.02em;
        }
        .gs-kpi-val-red { color: #b91c1c; }
        .gs-kpi-val-teal { color: #0f766e; }
        .gs-kpi-sub {
            font-size: 0.72rem;
            color: #64748b;
        }

        /* Info notice banner */
        .gs-notice {
            background: #eef4fb;
            border: 1px solid #d5e3f3;
            border-radius: 10px;
            padding: 0.68rem 0.95rem;
            font-size: 0.79rem;
            color: #334155;
            margin-bottom: 0.85rem;
        }

        /* Risk progress bars */
        .gs-bar-row {
            margin-bottom: 0.85rem;
        }
        .gs-bar-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.78rem;
            margin-bottom: 4px;
            color: #0f172a;
            font-weight: 600;
        }
        .gs-bar-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: #e2e8f0;
            overflow: hidden;
        }
        .gs-bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Styled HTML tables inside cards */
        .gs-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.77rem;
        }
        .gs-table th {
            text-align: left;
            padding: 8px 8px;
            background: #f8fafc;
            color: #64748b;
            font-size: 0.67rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid #e2e8f0;
        }
        .gs-table td {
            padding: 8px 8px;
            border-bottom: 1px solid #f1f5f9;
            color: #0f172a;
            vertical-align: middle;
        }
        .gs-table tr:last-child td { border-bottom: none; }
        .gs-table tr:hover td { background: #f8fafc; }

        .gs-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.72rem;
        }

        /* Confusion matrix 2x2 tiles */
        .gs-cm-tile {
            border-radius: 10px;
            padding: 1.05rem 0.9rem;
            text-align: center;
            border: 1px solid #e2e8f0;
        }
        .gs-cm-label {
            font-size: 0.73rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 6px;
        }
        .gs-cm-val {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.1;
        }
        .gs-cm-pct {
            font-size: 0.71rem;
            color: #64748b;
            margin-top: 4px;
        }

        /* Primary buttons matching dark navy aesthetic */
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {
            background-color: #0f2942 !important;
            border-color: #0f2942 !important;
            color: #ffffff !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover {
            background-color: #163b5e !important;
            border-color: #163b5e !important;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 8px !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
        }

        /* Styled Streamlit native bordered containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 0.85rem 1.0rem !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        /* Investigation monospace chain box */
        .gs-chain-box {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 8px 10px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.71rem;
            color: #334155;
            line-height: 1.55;
        }

        /* Subtle dataset active card highlight */
        .gs-ds-active {
            border: 1.5px solid #0d9488 !important;
            background: #f0fdfa !important;
        }

        /* Compact selectboxes inside main area */
        div[data-testid="stSelectbox"] > label p,
        div[data-testid="stTextInput"] > label p,
        div[data-testid="stSlider"] > label p,
        div[data-testid="stNumberInput"] > label p {
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

