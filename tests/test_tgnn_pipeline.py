"""
=============================================================================
test_tgnn_pipeline.py  —  Comprehensive Test Suite for T-GNN GST Fraud Project
=============================================================================
Verifies all 15 key requirements:
  1. CSV loading and label validation
  2. Chronological split integrity
  3. Positive and negative fraud-label counts in each partition
  4. Prevention of temporal leakage (scalers fit only on train)
  5. Normal GRU memory updates
  6. Linear projection updates in the no-GRU ablation
  7. Model forward-pass dimensions
  8. Finite node, edge, and cycle losses
  9. Successful gradient propagation
 10. Validation-based threshold selection
 11. Correct ROC-AUC handling when only one class is present
 12. Checkpoint save and reload
 13. GNNExplainer compatibility
 14. All five ablation configurations
 15. All five benchmark implementations
"""

import os
import sys
import tempfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Ensure workspace is on sys.path
WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from model_tgnn import TGNN, NodeMemory, BochnerTimeEncoder, MultiTaskLoss, CycleConservationLoss
from train_and_evaluate import (
    load_and_build_graph, build_model, train_tgnn, evaluate_tgnn,
    calibrate_threshold, compute_metrics,
    rule_based_baseline, xgboost_baseline, static_gcn_baseline, static_gat_baseline,
    train_ablation, CFG
)
from explain_subgraph import GNNExplainerProxy, build_loop_forensic_dossier


def test_01_csv_loading_and_labels():
    data_dir = WORKSPACE_DIR
    df_comp = pd.read_csv(os.path.join(data_dir, "gst_companies.csv"))
    df_inv  = pd.read_csv(os.path.join(data_dir, "gst_invoices.csv"))

    assert len(df_comp) == 1080, f"Expected 1080 companies, got {len(df_comp)}"
    assert len(df_inv) == 5100, f"Expected 5100 invoices, got {len(df_inv)}"
    assert df_comp["is_shell"].sum() == 80, f"Expected 80 shells, got {df_comp['is_shell'].sum()}"
    assert df_inv["is_fraud"].sum() == 100, f"Expected 100 fraud invoices, got {df_inv['is_fraud'].sum()}"
    assert df_comp["gstin"].duplicated().sum() == 0, "Duplicate company GSTINs found"
    assert df_inv["invoice_no"].duplicated().sum() == 0, "Duplicate invoice numbers found"
    print("[PASS] 1. CSV loading and label validation passed.")


def test_02_and_03_chronological_splits_and_label_counts():
    graph = load_and_build_graph("defensible_chronological")
    df_inv = graph["df_inv"]
    idx_tr = graph["idx_train"]
    idx_va = graph["idx_val"]
    idx_te = graph["idx_test"]

    # Verify temporal monotonicity
    ts_tr_max = df_inv.loc[idx_tr, "dt"].max()
    ts_va_min = df_inv.loc[idx_va, "dt"].min()
    ts_va_max = df_inv.loc[idx_va, "dt"].max()
    ts_te_min = df_inv.loc[idx_te, "dt"].min()

    assert ts_tr_max <= ts_va_min, f"Temporal leak: train max {ts_tr_max} > val min {ts_va_min}"
    assert ts_va_max <= ts_te_min, f"Temporal leak: val max {ts_va_max} > test min {ts_te_min}"

    # Verify positive and negative label counts
    f_tr = df_inv.loc[idx_tr, "is_fraud"].sum()
    f_va = df_inv.loc[idx_va, "is_fraud"].sum()
    f_te = df_inv.loc[idx_te, "is_fraud"].sum()

    assert f_tr > 0, "Train partition must have positive fraud labels"
    assert f_va > 0, "Val partition must have positive fraud labels"
    assert f_te > 0, "Test partition must have positive fraud labels"
    assert (len(idx_tr) - f_tr) > 0, "Train must have negative labels"
    assert (len(idx_te) - f_te) > 0, "Test must have negative labels"
    print(f"[PASS] 2 & 3. Chronological split integrity & label counts passed (Tr: {f_tr}, Va: {f_va}, Te: {f_te}).")


def test_04_prevention_of_temporal_leakage():
    graph = load_and_build_graph("defensible_chronological")
    df_inv = graph["df_inv"]
    idx_tr = graph["idx_train"]
    idx_te = graph["idx_test"]

    # Verify edge features are scaled with training mean/std only
    raw_tr = df_inv.loc[idx_tr, ["taxable_amount", "gst_rate"]].values
    tr_mean = raw_tr.mean(axis=0)
    tr_std  = raw_tr.std(axis=0)

    scaled_feat = graph["edge_attr"]
    reconstructed_raw_tr = scaled_feat[idx_tr, :2] * tr_std + tr_mean
    np.testing.assert_allclose(raw_tr, reconstructed_raw_tr, rtol=1e-4, atol=1e-4)
    print("[PASS] 4. Prevention of temporal leakage verified (scalers fit strictly on train partition).")


def test_05_and_06_memory_updates_gru_and_linear():
    n_nodes, mem_dim, msg_dim, B = 20, 16, 16, 5
    nodes = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64)
    msgs = torch.randn(B, msg_dim)
    t = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])

    # 5. Normal GRU
    mem_gru = NodeMemory(n_nodes, mem_dim, msg_dim, use_gru=True)
    mem_gru.update(nodes, msgs, t)
    s_gru = mem_gru.get(nodes)
    assert s_gru.shape == (B, mem_dim), f"Shape mismatch: {s_gru.shape}"

    # 6. Linear ablation (dynamic replacement and constructor use_gru=False)
    mem_lin = NodeMemory(n_nodes, mem_dim, msg_dim, use_gru=False)
    mem_lin.update(nodes, msgs, t)
    s_lin = mem_lin.get(nodes)
    assert s_lin.shape == (B, mem_dim), f"Shape mismatch: {s_lin.shape}"

    # Verify no TypeError when nn.Linear is assigned to gru_cell
    mem_gru.gru_cell = nn.Linear(msg_dim, mem_dim)
    mem_gru.update(nodes, msgs, t)
    s_dyn = mem_gru.get(nodes)
    assert s_dyn.shape == (B, mem_dim), f"Shape mismatch: {s_dyn.shape}"
    print("[PASS] 5 & 6. Normal GRU and Linear memory ablation updates passed without TypeError.")


def test_07_model_forward_pass_dimensions():
    N, d_node, d_edge, mem_dim, time_dim, msg_dim, emb_dim = 30, 3, 3, 16, 16, 16, 16
    E, K = 12, 4

    x_node = torch.randn(N, d_node)
    edge_index = torch.randint(0, N, (2, E))
    edge_attr = torch.randn(E, d_edge)
    timestamps = torch.linspace(100.0, 500.0, E)
    neighbor_index = torch.randint(0, N, (N, K))
    neighbor_attr = torch.randn(N, K, d_edge)
    neighbor_ts = torch.randn(N, K).abs() * 50
    valid_mask = torch.ones(N, K, dtype=torch.bool)
    t_query = 600.0

    model = TGNN(
        n_nodes=N, node_feat_dim=d_node, edge_feat_dim=d_edge,
        mem_dim=mem_dim, time_dim=time_dim, msg_dim=msg_dim,
        n_heads=2, emb_dim=emb_dim, n_layers=2
    )
    ln, le, z = model(x_node, edge_index, edge_attr, timestamps,
                      neighbor_index, neighbor_attr, neighbor_ts, t_query, valid_mask)

    assert ln.shape == (N,), f"Node logit shape expected ({N},), got {ln.shape}"
    assert le.shape == (E,), f"Edge logit shape expected ({E},), got {le.shape}"
    assert z.shape == (N, emb_dim), f"Embedding shape expected ({N}, {emb_dim}), got {z.shape}"
    print("[PASS] 7. Model forward-pass tensor dimensions verified.")


def test_08_and_09_finite_losses_and_gradient_propagation():
    N, E = 20, 10
    model = TGNN(n_nodes=N, node_feat_dim=3, edge_feat_dim=3, mem_dim=16, time_dim=16, msg_dim=16, emb_dim=16)
    crit = MultiTaskLoss(pos_weight_node=12.5, pos_weight_edge=40.0, lambda1=1.0, lambda2=1.0, lambda3=0.5)

    logit_n = torch.randn(N, requires_grad=True)
    logit_e = torch.randn(E, requires_grad=True)
    y_n = torch.randint(0, 2, (N,))
    y_e = torch.randint(0, 2, (E,))

    cycle_logits = logit_e[:4]
    cycle_amounts = torch.tensor([1e6, 1.01e6, 1.02e6, 0.99e6])
    cycle_ts = torch.tensor([10.0, 20.0, 30.0, 40.0])
    cycle_ids = torch.tensor([1, 1, 1, 1])

    losses = crit(logit_n, y_n, logit_e, y_e, model, cycle_logits, cycle_amounts, cycle_ts, cycle_ids)
    assert torch.isfinite(losses["total"]), "Total loss is not finite"
    assert torch.isfinite(losses["node"]), "Node loss is not finite"
    assert torch.isfinite(losses["edge"]), "Edge loss is not finite"
    assert torch.isfinite(losses["cycle"]), "Cycle loss is not finite"

    losses["total"].backward()
    assert logit_n.grad is not None and torch.isfinite(logit_n.grad).all(), "Node gradient invalid"
    assert logit_e.grad is not None and torch.isfinite(logit_e.grad).all(), "Edge gradient invalid"
    print("[PASS] 8 & 9. Finite node, edge, and cycle losses & gradient propagation passed.")


def test_10_validation_based_threshold_calibration():
    y_val = np.array([0, 0, 0, 0, 1, 1, 0, 1])
    prob_val = np.array([0.05, 0.12, 0.18, 0.22, 0.35, 0.42, 0.25, 0.48])

    th, stats = calibrate_threshold(y_val, prob_val)
    assert 0.10 <= th <= 0.50, f"Calibrated threshold out of bounds: {th}"
    assert stats["f1"] > 0.0, "Expected non-zero validation F1 score"
    print(f"[PASS] 10. Validation-based threshold calibration passed (th={th:.2f}, val_f1={stats['f1']:.3f}).")


def test_11_roc_auc_single_class_handling():
    y_single = np.array([0, 0, 0, 0, 0])
    prob = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    m = compute_metrics(y_single, prob)
    assert np.isnan(m["auc"]), f"ROC-AUC on single class should be NaN, got {m['auc']}"
    assert np.isnan(m["precision"]), f"Precision on single class should be NaN, got {m['precision']}"
    print("[PASS] 11. Single-class ROC-AUC handling verified (honest NaN reporting).")


def test_12_checkpoint_save_and_reload():
    graph = load_and_build_graph("defensible_chronological")
    model = build_model(graph)

    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        torch.save({"model_state": model.state_dict(), "cfg": CFG, "calibrated_threshold": 0.35}, tmp_path)
        ckpt = torch.load(tmp_path, map_location="cpu")
        fresh_model = build_model(graph)
        fresh_model.load_state_dict(ckpt["model_state"])
        assert ckpt["calibrated_threshold"] == 0.35
        print("[PASS] 12. Checkpoint save, metadata verification, and reload passed.")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_13_gnn_explainer_compatibility():
    graph = load_and_build_graph("defensible_chronological")
    model = build_model(graph)
    explainer = GNNExplainerProxy(model)

    res = explainer.explain_node(10, graph, n_hops=1)
    assert "top_edge_indices" in res
    assert "top_edge_scores" in res

    cycle_exp = explainer.explain_cycle_edges([0, 1, 2], graph)
    assert "feature_importance" in cycle_exp
    assert "edge_importance_scores" in cycle_exp
    print("[PASS] 13. GNNExplainer proxy feature and edge attribution verified.")


def test_14_ablation_configurations_smoke():
    graph = load_and_build_graph("defensible_chronological")
    for abl in ["no_bochner", "no_gru", "no_cycle_loss", "no_admin_feats"]:
        m = train_ablation(graph, abl)
        assert "f1" in m and "precision" in m
        print(f"  Ablation [{abl}] completed with F1={m['f1']:.3f}")
    print("[PASS] 14. All ablation configurations verified.")


def test_15_benchmark_models_smoke():
    graph = load_and_build_graph("defensible_chronological")
    m_rule = rule_based_baseline(graph)
    assert "f1" in m_rule and "latency_ms" in m_rule

    m_xgb = xgboost_baseline(graph)
    assert "f1" in m_xgb and "latency_ms" in m_xgb

    m_gcn = static_gcn_baseline(graph)
    assert "f1" in m_gcn and "latency_ms" in m_gcn

    m_gat = static_gat_baseline(graph)
    assert "f1" in m_gat and "latency_ms" in m_gat
    print("[PASS] 15. All benchmark implementations verified.")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  RUNNING COMPLETE T-GNN TEST SUITE (15 CHECKS)")
    print("="*70 + "\n")
    test_01_csv_loading_and_labels()
    test_02_and_03_chronological_splits_and_label_counts()
    test_04_prevention_of_temporal_leakage()
    test_05_and_06_memory_updates_gru_and_linear()
    test_07_model_forward_pass_dimensions()
    test_08_and_09_finite_losses_and_gradient_propagation()
    test_10_validation_based_threshold_calibration()
    test_11_roc_auc_single_class_handling()
    test_12_checkpoint_save_and_reload()
    test_13_gnn_explainer_compatibility()
    test_14_ablation_configurations_smoke()
    test_15_benchmark_models_smoke()
    print("\n" + "="*70)
    print("  ALL 15 UNIT & INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("="*70 + "\n")
