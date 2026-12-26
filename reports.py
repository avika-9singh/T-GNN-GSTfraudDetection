"""
reports.py — Real CSV and PDF report generation for Tax Pulse.
Uses fpdf2 (pure Python) for crisp audit-ready PDF summaries.
"""

import io
import os
import time
from typing import Any, Dict, List

import pandas as pd
from fpdf import FPDF

from config import LOGO_PATH, REPORTS_DIR, ensure_directories


def _safe_ascii(text: Any) -> str:
    """Convert text safely for built-in PDF Helvetica font (replace ₹ with INR)."""
    s = str(text)
    replacements = {
        "₹": "INR ",
        "—": "-",
        "–": "-",
        "•": "*",
        "→": "->",
        "≥": ">=",
        "≤": "<=",
        "✓": "OK",
        "\u202f": " ",
        "\xa0": " ",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


class TaxPulsePDF(FPDF):
    def __init__(self, title_text: str, dataset_label: str):
        super().__init__()
        self.title_text = _safe_ascii(title_text)
        self.dataset_label = _safe_ascii(dataset_label)
        self.set_auto_page_break(auto=True, margin=15)

    def header(self):
        self.set_fill_color(10, 25, 47)  # Deep navy #0a192f
        self.rect(0, 0, 210, 22, "F")
        text_x = 12
        if os.path.isfile(LOGO_PATH):
            self.image(LOGO_PATH, x=10, y=3.5, h=15)
            text_x = 28
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 13)
        self.set_xy(text_x, 5)
        self.cell(165, 7, f"Tax Pulse  |  {self.title_text}")
        self.set_font("Helvetica", "", 8)
        self.set_xy(text_x, 12)
        self.set_text_color(180, 210, 230)
        self.cell(170, 5, _safe_ascii(f"Dataset: {self.dataset_label}   |   Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}   |   Fraud Detection • T-GNN"))
        self.ln(14)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 130, 145)
        self.cell(0, 8, f"Page {self.page_no()}  |  Model risk scores are probabilistic indicators, not confirmed legal findings.", align="C")

    def section_title(self, text: str):
        self.ln(4)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(15, 41, 66)
        self.cell(0, 7, _safe_ascii(text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(13, 148, 136)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(2)

    def kv_grid(self, items: List[tuple]):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 41, 59)
        col_w = 95
        for i in range(0, len(items), 2):
            k1, v1 = items[i]
            self.set_font("Helvetica", "B", 9)
            self.cell(42, 6, _safe_ascii(f"{k1}:"))
            self.set_font("Helvetica", "", 9)
            self.cell(col_w - 42, 6, _safe_ascii(v1))
            if i + 1 < len(items):
                k2, v2 = items[i + 1]
                self.set_font("Helvetica", "B", 9)
                self.cell(42, 6, _safe_ascii(f"{k2}:"))
                self.set_font("Helvetica", "", 9)
                self.cell(col_w - 42, 6, _safe_ascii(v2), new_x="LMARGIN", new_y="NEXT")
            else:
                self.ln(6)

    def simple_table(self, headers: List[str], rows: List[List[Any]], col_widths: List[float]):
        self.set_fill_color(241, 245, 249)
        self.set_text_color(15, 41, 66)
        self.set_font("Helvetica", "B", 7.5)
        for h, w in zip(headers, col_widths):
            self.cell(w, 6.5, _safe_ascii(h), border=1, fill=True)
        self.ln()
        self.set_font("Helvetica", "", 7)
        self.set_text_color(30, 41, 59)
        for r in rows:
            for val, w in zip(r, col_widths):
                txt = _safe_ascii(val)
                if len(txt) > int(w * 0.62) and int(w * 0.62) > 4:
                    txt = txt[: int(w * 0.62) - 2] + ".."
                self.cell(w, 5.5, txt, border=1)
            self.ln()


def format_metric(v: Any, pct: bool = True) -> str:
    if v is None:
        return "N/A"
    try:
        fv = float(v)
        if pd.isna(fv):
            return "N/A"
        return f"{fv * 100:.2f}%" if pct else f"{fv:.4f}"
    except Exception:
        return "N/A"


def generate_pdf_report(
    report_type: str,
    dataset_label: str,
    df_comp: pd.DataFrame,
    df_inv: pd.DataFrame,
    cycles: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    comparison_df: pd.DataFrame = None,
) -> bytes:
    """Build a structured PDF bytes object for the requested report type."""
    pdf = TaxPulsePDF(report_type, dataset_label)
    pdf.add_page()

    if report_type == "Fraud Detection Summary":
        flagged = df_inv[df_inv["pred_label"] == 1].sort_values("pred_prob", ascending=False) if "pred_label" in df_inv.columns else df_inv.iloc[0:0]
        pdf.section_title("Executive Summary")
        pdf.kv_grid([
            ("Total Companies", f"{len(df_comp):,}"),
            ("Total Invoices", f"{len(df_inv):,}"),
            ("Ground-Truth Fraud", f"{int(df_inv['is_fraud'].sum()):,}"),
            ("Model Flagged", f"{len(flagged):,}"),
            ("Circular Networks", f"{sum(1 for c in cycles if c.get('is_suspicious'))}"),
            ("Shell Entities (GT)", f"{int(df_comp['is_shell'].sum()):,}"),
        ])
        pdf.section_title("Top Flagged Invoices (Up to 25)")
        rows = []
        for _, r in flagged.head(25).iterrows():
            rows.append([
                r["invoice_no"], r["seller_gstin"], r["buyer_gstin"],
                f"INR {r['total_amount']:,.0f}", r["fraud_category"],
                f"{r['pred_prob']:.2f}", "Fraud" if r["is_fraud"] == 1 else "Normal",
            ])
        pdf.simple_table(
            ["Invoice ID", "Seller GSTIN", "Buyer GSTIN", "Total", "Category", "Risk", "Actual"],
            rows, [28, 34, 34, 28, 30, 16, 20],
        )

    elif report_type == "Circular Trading Investigation Report":
        susp = [c for c in cycles if c.get("is_suspicious")]
        pdf.section_title("Circular Trading Network Overview")
        pdf.kv_grid([
            ("Total Cycles Detected", f"{len(cycles)}"),
            ("Model-Flagged Suspicious", f"{len(susp)}"),
            ("Ordinary / Low-Risk Cycles", f"{len(cycles) - len(susp)}"),
            ("Total Flagged Value", f"INR {sum(c['total_value_inr'] for c in susp):,.2f}"),
        ])
        pdf.section_title("Detected Directed Cycles (Up to 25)")
        rows = []
        for c in cycles[:25]:
            rows.append([
                c["network_id"], c["label"][:24], c["hops"],
                f"INR {c['total_value_inr']:,.0f}", f"{c['duration_hours']:.1f}h",
                f"{c['mean_risk']:.2f}", c["verdict"],
            ])
        pdf.simple_table(
            ["Net ID", "Network", "Hops", "Cycle Value", "Dur.", "Risk", "Verdict"],
            rows, [18, 42, 12, 30, 16, 16, 56],
        )

    elif report_type == "Shell Entity Analysis Report":
        ranked = df_comp.sort_values("shell_prob", ascending=False) if "shell_prob" in df_comp.columns else df_comp
        pdf.section_title("Shell Entity Screening Summary")
        pdf.kv_grid([
            ("Total Registered Entities", f"{len(df_comp):,}"),
            ("Ground-Truth Shell Entities", f"{int(df_comp['is_shell'].sum()):,}"),
            ("Model Flagged Shell (>=0.5)", f"{int((df_comp['shell_prob'] >= 0.5).sum()) if 'shell_prob' in df_comp.columns else 0:,}"),
            ("Mean Compliance Score", f"{df_comp['compliance_score'].mean():.2f}"),
        ])
        pdf.section_title("Highest-Risk Entities (Top 25)")
        rows = []
        for _, r in ranked.head(25).iterrows():
            rows.append([
                r["gstin"], r["company_name"], r["business_type"],
                f"{r['capital_lakhs']:.1f}L", int(r["employee_count"]),
                f"{r['compliance_score']:.1f}", f"{r.get('shell_prob', 0.0):.2f}",
                "Shell" if r["is_shell"] == 1 else "Normal",
            ])
        pdf.simple_table(
            ["GSTIN", "Company", "Type", "Capital", "Staff", "Comp.", "Risk", "Actual"],
            rows, [32, 32, 24, 20, 14, 16, 18, 22],
        )

    elif report_type == "Transaction Analysis Report":
        pdf.section_title("Invoice Ledger Summary")
        pdf.kv_grid([
            ("Total Invoices", f"{len(df_inv):,}"),
            ("Total Taxable Volume", f"INR {df_inv['taxable_amount'].sum():,.2f}"),
            ("Total GST Amount", f"INR {df_inv['gst_amount'].sum():,.2f}"),
            ("Missing E-Way Bills", f"{int((df_inv['has_eway_bill'] == 0).sum()):,}"),
        ])
        pdf.section_title("Recent / High-Value Invoices (Top 30)")
        sub = df_inv.sort_values("total_amount", ascending=False).head(30)
        rows = []
        for _, r in sub.iterrows():
            rows.append([
                r["invoice_no"], r["seller_gstin"], r["buyer_gstin"],
                str(r["timestamp"])[:10], f"INR {r['taxable_amount']:,.0f}",
                f"{r['gst_rate']*100:.0f}%", "Yes" if r["has_eway_bill"] == 1 else "No",
                "Fraud" if r.get("pred_label", 0) == 1 else "Normal",
            ])
        pdf.simple_table(
            ["Invoice", "Seller", "Buyer", "Date", "Taxable", "Rate", "EWB", "Pred"],
            rows, [26, 32, 32, 22, 28, 12, 14, 20],
        )

    elif report_type == "Model Evaluation Report":
        edge_m = metrics.get("edge_metrics", {})
        node_m = metrics.get("node_metrics", {})
        pdf.section_title("Evaluation Configuration")
        pdf.kv_grid([
            ("Split Protocol", metrics.get("split_protocol", "N/A")),
            ("Calibrated Edge Threshold", f"{metrics.get('calibrated_threshold', 0.5):.2f}"),
            ("Epochs Trained", f"{metrics.get('epochs', 'N/A')}"),
            ("Test Edges / Nodes", f"{metrics.get('test_edges', 'N/A')} / {metrics.get('test_nodes', 'N/A')}"),
        ])
        pdf.section_title("Edge-Level Fraud Detection Metrics (is_fraud)")
        pdf.kv_grid([
            ("Accuracy", format_metric(edge_m.get("accuracy"))),
            ("Precision", format_metric(edge_m.get("precision"))),
            ("Recall", format_metric(edge_m.get("recall"))),
            ("F1-Score", format_metric(edge_m.get("f1"))),
            ("ROC-AUC", format_metric(edge_m.get("auc"), pct=False)),
            ("PR-AUC", format_metric(edge_m.get("ap"), pct=False)),
            ("Loop Recall", format_metric(edge_m.get("loop_recall"))),
            ("Latency", f"{edge_m.get('latency_ms', 0):.4f} ms/edge"),
        ])
        pdf.section_title("Node-Level Shell Entity Metrics (is_shell)")
        pdf.kv_grid([
            ("Accuracy", format_metric(node_m.get("accuracy"))),
            ("Precision", format_metric(node_m.get("precision"))),
            ("Recall", format_metric(node_m.get("recall"))),
            ("F1-Score", format_metric(node_m.get("f1"))),
            ("ROC-AUC", format_metric(node_m.get("auc"), pct=False)),
            ("PR-AUC", format_metric(node_m.get("ap"), pct=False)),
        ])

    else:  # Cross-Dataset Comparison Report
        pdf.section_title("Cross-Dataset T-GNN Evaluation Comparison")
        if comparison_df is not None and not comparison_df.empty:
            rows = []
            for _, r in comparison_df.iterrows():
                rows.append([
                    r.get("Dataset", ""),
                    format_metric(r.get("Accuracy")),
                    format_metric(r.get("Precision")),
                    format_metric(r.get("Recall")),
                    format_metric(r.get("F1")),
                    format_metric(r.get("ROC-AUC"), pct=False),
                    format_metric(r.get("PR-AUC"), pct=False),
                ])
            pdf.simple_table(
                ["Dataset", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
                rows, [42, 24, 24, 24, 24, 24, 24],
            )
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 8, "No comparison metrics available yet. Run pipeline first.")

    return bytes(pdf.output())


def build_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame cleanly to UTF-8 CSV bytes."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def save_report_file(filename: str, content: bytes) -> str:
    """Persist a generated report into artifacts/reports/ and return its path."""
    ensure_directories()
    path = os.path.join(REPORTS_DIR, filename)
    with open(path, "wb") as f:
        f.write(content)
    return path

