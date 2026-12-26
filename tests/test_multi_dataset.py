"""
tests/test_multi_dataset.py — End-to-end verification suite for the upgraded
multi-dataset T-GNN GST fraud detection project (Datasets 1–6 only).
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import (
    ALLOWED_DATASET_IDS,
    DATA_ROOT,
    EDGE_BINARY_COLS,
    EDGE_NUMERIC_COLS,
    METRICS_DIR,
    NODE_FEATURE_COLS,
    PREDICTIONS_DIR,
    TARGET_COLUMNS,
)
from dataset_loader import build_graph_data, discover_datasets, get_all_schema_reports
from model_tgnn import TGNN
from reports import build_csv_bytes, generate_pdf_report


def run_all_checks():
    print("\n" + "=" * 70)
    print("  MULTI-DATASET T-GNN VERIFICATION SUITE (DATASETS 1–6 ONLY)")
    print("=" * 70)

    # 1. Six dataset folders detected, Dataset 7 absent
    ds_list = discover_datasets(DATA_ROOT)
    assert ds_list == ALLOWED_DATASET_IDS, f"Expected {ALLOWED_DATASET_IDS}, got {ds_list}"
    assert "dataset_07" not in ds_list
    print(f"[PASS] 1. Strictly six datasets discovered: {ds_list}")

    # 2. Schema compatibility across all six datasets
    reports = get_all_schema_reports(DATA_ROOT)
    assert len(reports) == 6
    for rep in reports:
        assert rep["is_compatible"], f"Incompatible dataset: {rep['dataset_id']}"
        assert rep["company_rows"] == 1080
        assert rep["invoice_rows"] == 5100
        assert rep["company_nulls"] == 0 and rep["invoice_nulls"] == 0
        assert rep["orphan_gstins"] == 0
    print("[PASS] 2. All six datasets verified compatible with 0 nulls and 0 orphan GSTINs.")

    # 3. Target leakage prevention
    feature_cols = set(NODE_FEATURE_COLS + EDGE_NUMERIC_COLS + EDGE_BINARY_COLS)
    assert feature_cols.isdisjoint(TARGET_COLUMNS), f"Leakage detected: {feature_cols & TARGET_COLUMNS}"
    print("[PASS] 3. Input feature columns strictly disjoint from target columns.")

    # 4. Individual dataset graph construction & chronological split integrity
    g1 = build_graph_data("dataset_01", DATA_ROOT)
    assert g1["N"] == 1080 and g1["E"] == 5100
    assert g1["x_node"].shape == (1080, 3)
    assert g1["edge_attr"].shape == (5100, 5)
    df1 = g1["df_inv"]
    assert df1[df1["split"] == "train"]["dt"].max() <= df1[df1["split"] == "val"]["dt"].min()
    assert df1[df1["split"] == "val"]["dt"].max() <= df1[df1["split"] == "test"]["dt"].min()
    assert df1[df1["split"] == "test"]["is_fraud"].sum() > 0
    print("[PASS] 4. Individual graph builder (dataset_01) verified leakage-free.")

    # 5. Combined multi-dataset namespace isolation & per-dataset chronological splits
    g_comb = build_graph_data("combined", DATA_ROOT)
    assert g_comb["N"] == 6480, f"Expected 6480 isolated nodes, got {g_comb['N']}"
    assert g_comb["E"] == 30600, f"Expected 30600 edges, got {g_comb['E']}"
    assert g_comb["df_comp"]["entity_key"].nunique() == 6480
    assert g_comb["df_inv"]["invoice_key"].nunique() == 30600
    for d in ds_list:
        sub = g_comb["df_inv"][g_comb["df_inv"]["source_dataset"] == d]
        assert sub[sub["split"] == "train"]["dt"].max() <= sub[sub["split"] == "val"]["dt"].min()
        assert sub[sub["split"] == "val"]["dt"].max() <= sub[sub["split"] == "test"]["dt"].min()
        assert sub[sub["split"] == "test"]["is_fraud"].sum() > 0
    print("[PASS] 5. Combined multi-dataset graph isolated (6,480 nodes, 30,600 edges) with zero leakage.")

    # 6. Existing TGNN forward pass matches edge_feat_dim=5 cleanly
    model = TGNN(n_nodes=30, node_feat_dim=3, edge_feat_dim=5, mem_dim=16, time_dim=16, msg_dim=16, emb_dim=16, n_heads=2)
    ln, le, z = model(
        torch.randn(30, 3),
        torch.randint(0, 30, (2, 10)),
        torch.randn(10, 5),
        torch.linspace(0, 100, 10),
        torch.randint(0, 30, (30, 4)),
        torch.randn(30, 4, 5),
        torch.rand(30, 4) * 100,
        120.0,
        torch.ones(30, 4, dtype=torch.bool),
    )
    assert ln.shape == (30,) and le.shape == (10,) and z.shape == (30, 16)
    print("[PASS] 6. Existing TGNN model forward pass verified with edge_feat_dim=5.")

    # 7. Saved dataset_01 artifacts + PDF & CSV report exports
    dc = pd.read_csv(os.path.join(PREDICTIONS_DIR, "dataset_01_companies.csv"))
    di = pd.read_csv(os.path.join(PREDICTIONS_DIR, "dataset_01_invoices.csv"))
    with open(os.path.join(PREDICTIONS_DIR, "dataset_01_cycles.json"), "r", encoding="utf-8") as f:
        cy = json.load(f)
    with open(os.path.join(METRICS_DIR, "dataset_01_metrics.json"), "r", encoding="utf-8") as f:
        mt = json.load(f)
    assert len(dc) == 1080 and len(di) == 5100
    assert "pred_prob" in di.columns and "pred_label" in di.columns and "shell_prob" in dc.columns
    assert "accuracy" in mt["edge_metrics"] and "ap" in mt["edge_metrics"] and "auc" in mt["edge_metrics"]

    cdf = pd.DataFrame([{"Dataset": "Dataset 1", "Accuracy": 0.989, "Precision": 0.80, "Recall": 0.60, "F1": 0.686, "ROC-AUC": 0.865, "PR-AUC": 0.700}])
    for rtype in [
        "Fraud Detection Summary",
        "Circular Trading Investigation Report",
        "Shell Entity Analysis Report",
        "Transaction Analysis Report",
        "Model Evaluation Report",
        "Cross-Dataset Comparison Report",
    ]:
        pdf_bytes = generate_pdf_report(rtype, "Dataset 1", dc, di, cy, mt, cdf)
        assert len(pdf_bytes) > 1000 and pdf_bytes[:4] == b"%PDF", f"Invalid PDF for {rtype}"
    csv_bytes = build_csv_bytes(di.head(10))
    assert len(csv_bytes) > 50
    print("[PASS] 7. Saved artifacts + all 6 PDF reports and CSV export verified.")

    print("\n" + "=" * 70)
    print("  ALL 7 MULTI-DATASET VERIFICATION CHECKS PASSED!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    run_all_checks()

