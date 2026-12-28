"""
pipeline.py — Multi-dataset T-GNN training, evaluation, inference, and artifact persistence.

Uses the EXISTING `TGNN` and `MultiTaskLoss` architecture from `model_tgnn.py`.
Supports:
  - Mode A: Individual datasets (`dataset_01` .. `dataset_06`)
  - Mode B: Combined multi-dataset (`combined`) with isolated entity/invoice namespaces
            and per-dataset chronological splitting.

All outputs are persisted under:
  artifacts/models/<id>_tgnn.pth
  artifacts/metrics/<id>_metrics.json
  artifacts/metrics/comparison_summary.json
  artifacts/predictions/<id>_invoices.csv
  artifacts/predictions/<id>_companies.csv
  artifacts/predictions/<id>_cycles.json
  artifacts/predictions/<id>_schema.json
  logs/pipeline.log
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    ALLOWED_DATASET_IDS,
    DATA_ROOT,
    DATASET_DISPLAY_NAMES,
    DEFAULT_MODEL_CFG,
    LOGS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    ensure_directories,
    to_relative_path,
)
from dataset_loader import (
    build_graph_data,
    detect_circular_networks,
    discover_datasets,
    get_all_schema_reports,
    validate_schema,
)
from model_tgnn import MultiTaskLoss, TGNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _setup_logger() -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger("tgnn_pipeline")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(os.path.join(LOGS_DIR, "pipeline.log"), encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


def _to_tensor(arr, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(arr, dtype=dtype, device=DEVICE)


def _split_tensors(graph: Dict[str, Any], split: str):
    idx = graph[f"idx_{split}"]
    return (
        _to_tensor(graph["edge_index"][:, idx], torch.int64),
        _to_tensor(graph["edge_attr"][idx]),
        _to_tensor(graph["timestamps"][idx]),
        _to_tensor(graph["y_edge"][idx], torch.int64),
    )


def _neighbor_tensors(graph: Dict[str, Any], split: str):
    return (
        _to_tensor(graph[f"ni_{split}"], torch.int64),
        _to_tensor(graph[f"na_{split}"]),
        _to_tensor(graph[f"nt_{split}"]),
        _to_tensor(graph[f"vm_{split}"], torch.bool),
    )


def calibrate_threshold(y_val: np.ndarray, prob_val: np.ndarray, thresholds=None) -> Tuple[float, Dict[str, float]]:
    """Select decision threshold strictly on VALIDATION predictions to maximize F1."""
    if thresholds is None:
        thresholds = np.linspace(0.10, 0.95, 86)
    y_val_np = np.asarray(y_val, dtype=int)
    p_np = np.asarray(prob_val, dtype=float)
    if y_val_np.sum() == 0:
        return 0.50, {"threshold": 0.50, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    best_th, best_f1, best_prec, best_rec = 0.50, -1.0, 0.0, 0.0
    for th in thresholds:
        pred = (p_np >= th).astype(int)
        prec = float(precision_score(y_val_np, pred, zero_division=0))
        rec = float(recall_score(y_val_np, pred, zero_division=0))
        f1 = float(f1_score(y_val_np, pred, zero_division=0))
        if (f1 > best_f1) or (
            abs(f1 - best_f1) < 1e-6 and (
                (prec > best_prec) or (abs(prec - best_prec) < 1e-6 and abs(th - 0.50) < abs(best_th - 0.50))
            )
        ):
            best_f1, best_prec, best_rec, best_th = f1, prec, rec, float(th)
    return best_th, {"threshold": best_th, "precision": best_prec, "recall": best_rec, "f1": best_f1}


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    df_split: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute honest classification metrics without fabricating undefined values."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_hat = (y_p >= threshold).astype(int)

    acc = float(accuracy_score(y_t, y_hat)) if len(y_t) else None
    n_pos = int(y_t.sum())
    n_neg = int((y_t == 0).sum())

    tn = int(((y_t == 0) & (y_hat == 0)).sum())
    fp = int(((y_t == 0) & (y_hat == 1)).sum())
    fn = int(((y_t == 1) & (y_hat == 0)).sum())
    tp = int(((y_t == 1) & (y_hat == 1)).sum())

    if n_pos == 0 or n_neg == 0:
        return {
            "accuracy": acc,
            "precision": None,
            "recall": None,
            "f1": None,
            "auc": None,
            "ap": None,
            "loop_recall": None,
            "threshold": round(float(threshold), 4),
            "support_pos": n_pos,
            "support_neg": n_neg,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    prec = float(precision_score(y_t, y_hat, zero_division=0))
    rec = float(recall_score(y_t, y_hat, zero_division=0))
    f1 = float(f1_score(y_t, y_hat, zero_division=0))
    try:
        auc = float(roc_auc_score(y_t, y_p))
    except Exception:
        auc = None
    try:
        ap = float(average_precision_score(y_t, y_p))
    except Exception:
        ap = None

    loop_rec = None
    if df_split is not None and "fraud_category" in df_split.columns:
        circ_mask = df_split["fraud_category"].astype(str).str.startswith("Circular", na=False).values
        if circ_mask.sum() > 0:
            loop_rec = float(y_hat[circ_mask].mean())

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "ap": ap,
        "loop_recall": loop_rec,
        "threshold": round(float(threshold), 4),
        "support_pos": n_pos,
        "support_neg": n_neg,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _json_clean(obj):
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) or np.isinf(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _build_tgnn(graph: Dict[str, Any], cfg: Dict[str, Any]) -> TGNN:
    return TGNN(
        n_nodes=graph["N"],
        node_feat_dim=graph["node_feat_dim"],
        edge_feat_dim=graph["edge_feat_dim"],
        mem_dim=cfg["mem_dim"],
        time_dim=cfg["time_dim"],
        msg_dim=cfg["msg_dim"],
        n_heads=cfg["n_heads"],
        emb_dim=cfg["emb_dim"],
        dropout=cfg["dropout"],
        n_layers=cfg["n_layers"],
        use_gru=True,
        disable_time_enc=False,
    ).to(DEVICE)


def train_and_evaluate_dataset(
    dataset_id: str,
    epochs: int = 35,
    data_root: str = DATA_ROOT,
    split_protocol: str = "defensible_chronological",
    seed: int = 42,
    risk_threshold_cycles: float = 0.40,
    max_cycles: int = 60,
    progress_cb=None,
) -> Dict[str, Any]:
    """
    Full end-to-end T-GNN run for a single dataset (`dataset_01`..`dataset_06`)
    or `combined` (all 6 datasets with isolated namespaces).
    """
    ensure_directories()
    logger = _setup_logger()

    if dataset_id != "combined":
        available_ds = discover_datasets(data_root)
        if dataset_id not in available_ds:
            raise ValueError(f"Dataset '{dataset_id}' not found in '{data_root}'. Available: {available_ds}")

    cfg = dict(DEFAULT_MODEL_CFG)
    cfg["epochs"] = int(epochs)
    cfg["seed"] = int(seed)
    cfg["split_protocol"] = split_protocol

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    t_start = time.time()
    logger.info(f"[{dataset_id}] Building temporal graph (split={split_protocol})...")
    graph = build_graph_data(
        dataset_id=dataset_id,
        data_root=data_root,
        split_protocol=split_protocol,
        seed=cfg["seed"],
        k_neighbors=cfg["K_neighbors"],
    )

    model = _build_tgnn(graph, cfg)
    criterion = MultiTaskLoss(
        pos_weight_node=graph["pos_weight_node"],
        pos_weight_edge=graph["pos_weight_edge"],
        lambda1=cfg["lambda1"],
        lambda2=cfg["lambda2"],
        lambda3=cfg["lambda3"],
        lambda4=cfg["lambda4"],
        use_focal=False,
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-5)

    x_node = _to_tensor(graph["x_node"])
    y_node = _to_tensor(graph["y_node"], torch.int64)
    mask_node_tr = _to_tensor(graph["mask_node_train"], torch.bool)
    mask_node_va = _to_tensor(graph["mask_node_val"], torch.bool)

    ei_tr, ea_tr, ts_tr, ye_tr = _split_tensors(graph, "train")
    ni_tr, na_tr, nt_tr, vm_tr = _neighbor_tensors(graph, "train")

    ei_va, ea_va, ts_va, ye_va = _split_tensors(graph, "val")
    ni_va, na_va, nt_va, vm_va = _neighbor_tensors(graph, "val")

    cycle_local_idx = _to_tensor(graph["cycle_local_idx_tr"], torch.int64)
    has_cycle = len(cycle_local_idx) > 0
    if has_cycle:
        cycle_amounts_t = _to_tensor(graph["cycle_amounts_tr"])
        cycle_ts_t = _to_tensor(graph["cycle_ts_tr"])
        cycle_ids_t = _to_tensor(graph["cycle_ids_tr"], torch.int64)
    else:
        cycle_amounts_t = cycle_ts_t = cycle_ids_t = None

    t_q_train = float(ts_tr.max().item())
    t_q_val = float(ts_va.max().item())

    history = {
        "epoch": [],
        "train_loss": [],
        "train_node_loss": [],
        "train_edge_loss": [],
        "train_cycle_loss": [],
        "val_loss": [],
        "val_f1": [],
        "val_pr_auc": [],
    }

    best_score = -1.0
    best_weights = None
    best_edge_th = 0.50
    best_node_th = 0.50
    best_epoch = 1

    logger.info(
        f"[{dataset_id}] Training T-GNN for {cfg['epochs']} epochs on {DEVICE} "
        f"(N={graph['N']}, E={graph['E']}, pos_w_edge={graph['pos_weight_edge']:.1f}, pos_w_node={graph['pos_weight_node']:.1f})..."
    )

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        model.memory.reset()
        optimizer.zero_grad()

        ln_tr, le_tr, _ = model(x_node, ei_tr, ea_tr, ts_tr, ni_tr, na_tr, nt_tr, t_q_train, vm_tr)

        if has_cycle and cfg["lambda3"] > 0:
            cycle_logits = le_tr[cycle_local_idx]
            cl = criterion(
                ln_tr, y_node, le_tr, ye_tr, model,
                cycle_logits, cycle_amounts_t, cycle_ts_t, cycle_ids_t,
                node_mask=mask_node_tr,
            )
        else:
            cl = criterion(ln_tr, y_node, le_tr, ye_tr, model, node_mask=mask_node_tr)

        cl["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Validation forward pass every epoch for complete training/validation loss curves
        model.eval()
        with torch.no_grad():
            model.memory.reset()
            ln_v, le_v, _ = model(x_node, ei_va, ea_va, ts_va, ni_va, na_va, nt_va, t_q_val, vm_va)
            vl = criterion(ln_v, y_node, le_v, ye_va, model, node_mask=mask_node_va)

            prob_edge_v = torch.sigmoid(le_v).cpu().numpy()
            prob_node_v = torch.sigmoid(ln_v[mask_node_va]).cpu().numpy()
            ye_v_np = ye_va.cpu().numpy()
            yn_v_np = y_node[mask_node_va].cpu().numpy()

            th_edge, cal_e = calibrate_threshold(ye_v_np, prob_edge_v)
            th_node, _ = calibrate_threshold(yn_v_np, prob_node_v)
            try:
                val_ap = float(average_precision_score(ye_v_np, prob_edge_v)) if ye_v_np.sum() > 0 else 0.0
            except Exception:
                val_ap = 0.0

        val_f1 = float(cal_e["f1"])
        history["epoch"].append(epoch)
        history["train_loss"].append(float(cl["total"].item()))
        history["train_node_loss"].append(float(cl["node"].item()))
        history["train_edge_loss"].append(float(cl["edge"].item()))
        history["train_cycle_loss"].append(float(cl["cycle"].item()))
        history["val_loss"].append(float(vl["total"].item()))
        history["val_f1"].append(val_f1)
        history["val_pr_auc"].append(val_ap)

        # Checkpoint selection based strictly on validation F1 (+ PR-AUC tiebreaker)
        selection_score = val_f1 + 0.05 * val_ap
        if selection_score > best_score:
            best_score = selection_score
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_edge_th = th_edge
            best_node_th = th_node
            best_epoch = epoch

        if progress_cb is not None:
            progress_cb(epoch / cfg["epochs"], f"{DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id)}: Epoch {epoch}/{cfg['epochs']} — val F1={val_f1:.3f}")

    if best_weights is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_weights.items()})

    # ── Held-Out Test Evaluation ──────────────────────────────────────────
    model.eval()
    ei_te, ea_te, ts_te, ye_te = _split_tensors(graph, "test")
    ni_te, na_te, nt_te, vm_te = _neighbor_tensors(graph, "test")
    t_q_test = float(ts_te.max().item())

    # Warm-up + latency timing
    with torch.no_grad():
        model.memory.reset()
        _ = model(x_node, ei_te, ea_te, ts_te, ni_te, na_te, nt_te, t_q_test, vm_te)

    n_runs = 5
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model.memory.reset()
            ln_te, le_te, _ = model(x_node, ei_te, ea_te, ts_te, ni_te, na_te, nt_te, t_q_test, vm_te)
    latency_ms = (time.perf_counter() - t0) * 1000.0 / max(len(graph["idx_test"]) * n_runs, 1)

    prob_node_te_all = torch.sigmoid(ln_te).cpu().numpy()
    prob_edge_te = torch.sigmoid(le_te).cpu().numpy()

    mask_te_n = graph["mask_node_test"]
    node_metrics = compute_metrics(graph["y_node"][mask_te_n], prob_node_te_all[mask_te_n], threshold=best_node_th)
    df_test_inv = graph["df_inv"].iloc[graph["idx_test"]]
    edge_metrics = compute_metrics(ye_te.cpu().numpy(), prob_edge_te, threshold=best_edge_th, df_split=df_test_inv)
    edge_metrics["latency_ms"] = float(latency_ms)

    # ── Full-Dataset Inference (chronological replay, strictly no retraining) ──
    # Save exact held-out probabilities for val/test rows and replay train rows sequentially
    with torch.no_grad():
        model.memory.reset()
        _, le_tr_eval, _ = model(x_node, ei_tr, ea_tr, ts_tr, ni_tr, na_tr, nt_tr, t_q_train, vm_tr)
        prob_edge_tr = torch.sigmoid(le_tr_eval).cpu().numpy()

        model.memory.reset()
        _, le_va_eval, _ = model(x_node, ei_va, ea_va, ts_va, ni_va, na_va, nt_va, t_q_val, vm_va)
        prob_edge_va = torch.sigmoid(le_va_eval).cpu().numpy()

    df_inv_out = graph["df_inv"].copy()
    edge_probs_full = np.zeros(len(df_inv_out), dtype=np.float32)
    edge_probs_full[graph["idx_train"]] = prob_edge_tr
    edge_probs_full[graph["idx_val"]] = prob_edge_va
    edge_probs_full[graph["idx_test"]] = prob_edge_te

    df_inv_out["pred_prob"] = np.round(edge_probs_full, 5)
    df_inv_out["pred_label"] = (df_inv_out["pred_prob"] >= best_edge_th).astype(int)
    df_inv_out["pred_status"] = np.where(
        df_inv_out["pred_label"] == df_inv_out["is_fraud"],
        np.where(df_inv_out["is_fraud"] == 1, "True Positive", "True Negative"),
        np.where(df_inv_out["pred_label"] == 1, "False Positive", "False Negative"),
    )

    df_comp_out = graph["df_comp"].copy()
    node_ids_comp = df_comp_out["node_id"].values
    df_comp_out["shell_prob"] = np.round(prob_node_te_all[node_ids_comp], 5)
    df_comp_out["pred_is_shell"] = (df_comp_out["shell_prob"] >= best_node_th).astype(int)

    # ── Topological Circular Trading Network Detection ───────────────────
    cycles = detect_circular_networks(
        df_inv_out, df_comp_out,
        risk_threshold=risk_threshold_cycles,
        max_cycles=max_cycles,
    )

    # ── Save Artifacts ───────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, f"{dataset_id}_tgnn.pth")
    torch.save({
        "model_state": best_weights,
        "cfg": cfg,
        "dataset_id": dataset_id,
        "best_epoch": best_epoch,
        "calibrated_threshold": best_edge_th,
        "calibrated_node_threshold": best_node_th,
        "n_nodes": graph["N"],
        "node_feat_dim": graph["node_feat_dim"],
        "edge_feat_dim": graph["edge_feat_dim"],
        "pos_weight_edge": graph["pos_weight_edge"],
        "pos_weight_node": graph["pos_weight_node"],
        "edge_metrics_test": _json_clean(edge_metrics),
        "node_metrics_test": _json_clean(node_metrics),
    }, model_path)

    inv_cols_save = [
        "invoice_no", "invoice_key", "seller_gstin", "buyer_gstin",
        "seller_key", "buyer_key", "timestamp", "taxable_amount",
        "gst_rate", "gst_amount", "expected_gst_amount", "gst_discrepancy",
        "total_amount", "has_eway_bill", "fraud_category", "is_fraud",
        "source_dataset", "split", "pred_prob", "pred_label", "pred_status",
    ]
    inv_out_path = os.path.join(PREDICTIONS_DIR, f"{dataset_id}_invoices.csv")
    df_inv_out[[c for c in inv_cols_save if c in df_inv_out.columns]].to_csv(inv_out_path, index=False)

    comp_cols_save = [
        "gstin", "entity_key", "company_name", "registration_date",
        "capital_lakhs", "employee_count", "business_type", "compliance_score",
        "is_shell", "source_dataset", "node_split", "shell_prob", "pred_is_shell",
    ]
    comp_out_path = os.path.join(PREDICTIONS_DIR, f"{dataset_id}_companies.csv")
    df_comp_out[[c for c in comp_cols_save if c in df_comp_out.columns]].to_csv(comp_out_path, index=False)

    cycles_path = os.path.join(PREDICTIONS_DIR, f"{dataset_id}_cycles.json")
    with open(cycles_path, "w", encoding="utf-8") as f:
        json.dump(_json_clean(cycles), f, indent=2)

    elapsed_s = round(time.time() - t_start, 2)
    metrics_payload = _json_clean({
        "dataset_id": dataset_id,
        "display_name": DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id),
        "source_datasets": graph["source_datasets"],
        "namespace_ids": graph["namespace_ids"],
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": elapsed_s,
        "device": str(DEVICE),
        "split_protocol": split_protocol,
        "epochs": cfg["epochs"],
        "best_epoch": best_epoch,
        "calibrated_threshold": round(float(best_edge_th), 4),
        "calibrated_node_threshold": round(float(best_node_th), 4),
        "total_companies": int(len(df_comp_out)),
        "total_invoices": int(len(df_inv_out)),
        "train_edges": int(len(graph["idx_train"])),
        "val_edges": int(len(graph["idx_val"])),
        "test_edges": int(len(graph["idx_test"])),
        "train_nodes": int(graph["mask_node_train"].sum()),
        "val_nodes": int(graph["mask_node_val"].sum()),
        "test_nodes": int(graph["mask_node_test"].sum()),
        "edge_fraud_count": int(df_inv_out["is_fraud"].sum()),
        "node_shell_count": int(df_comp_out["is_shell"].sum()),
        "cycles_detected": int(len(cycles)),
        "suspicious_cycles": int(sum(1 for c in cycles if c["is_suspicious"])),
        "pos_weight_edge": round(graph["pos_weight_edge"], 3),
        "pos_weight_node": round(graph["pos_weight_node"], 3),
        "edge_metrics": edge_metrics,
        "node_metrics": node_metrics,
        "history": history,
        "artifacts": {
            "model_path": to_relative_path(model_path),
            "invoices_path": to_relative_path(inv_out_path),
            "companies_path": to_relative_path(comp_out_path),
            "cycles_path": to_relative_path(cycles_path),
        },
    })

    metrics_path = os.path.join(METRICS_DIR, f"{dataset_id}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if dataset_id != "combined":
        schema_rep = validate_schema(dataset_id, data_root)
        schema_path = os.path.join(PREDICTIONS_DIR, f"{dataset_id}_schema.json")
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(_json_clean(schema_rep), f, indent=2)

    update_comparison_summary()

    e_f1 = edge_metrics["f1"]
    e_pr = edge_metrics["ap"]
    n_f1 = node_metrics["f1"]
    logger.info(
        f"[{dataset_id}] DONE in {elapsed_s:.1f}s | Edge F1={e_f1 if e_f1 is not None else 'N/A'} "
        f"PR-AUC={e_pr if e_pr is not None else 'N/A'} Acc={edge_metrics['accuracy']:.4f} | "
        f"Node Shell F1={n_f1 if n_f1 is not None else 'N/A'} | Cycles={len(cycles)} (susp={metrics_payload['suspicious_cycles']})"
    )
    return metrics_payload


def update_comparison_summary() -> List[Dict[str, Any]]:
    """Aggregate all completed evaluation JSONs into artifacts/metrics/comparison_summary.json."""
    ensure_directories()
    ordered_ids = discover_datasets(DATA_ROOT) + ["combined"]
    rows = []
    for ds_id in ordered_ids:
        mp = os.path.join(METRICS_DIR, f"{ds_id}_metrics.json")
        if os.path.isfile(mp):
            with open(mp, "r", encoding="utf-8") as f:
                data = json.load(f)
            em = data.get("edge_metrics", {})
            nm = data.get("node_metrics", {})
            rows.append({
                "dataset_id": ds_id,
                "display_name": data.get("display_name", DATASET_DISPLAY_NAMES.get(ds_id, ds_id)),
                "companies": data.get("total_companies"),
                "invoices": data.get("total_invoices"),
                "fraud_count": data.get("edge_fraud_count"),
                "shell_count": data.get("node_shell_count"),
                "threshold": data.get("calibrated_threshold"),
                "accuracy": em.get("accuracy"),
                "precision": em.get("precision"),
                "recall": em.get("recall"),
                "f1": em.get("f1"),
                "roc_auc": em.get("auc"),
                "pr_auc": em.get("ap"),
                "loop_recall": em.get("loop_recall"),
                "node_accuracy": nm.get("accuracy"),
                "node_precision": nm.get("precision"),
                "node_recall": nm.get("recall"),
                "node_f1": nm.get("f1"),
                "node_roc_auc": nm.get("auc"),
                "node_pr_auc": nm.get("ap"),
                "suspicious_cycles": data.get("suspicious_cycles"),
                "trained_at": data.get("trained_at"),
                "elapsed_seconds": data.get("elapsed_seconds"),
            })

    summary_path = os.path.join(METRICS_DIR, "comparison_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Multi-Dataset T-GNN GST Fraud Pipeline (Dynamic Discovery)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Dataset IDs to run (defaults to all discovered datasets in data set 6 plus combined)",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="defensible_chronological")
    args = parser.parse_args()

    logger = _setup_logger()
    available = discover_datasets(DATA_ROOT)
    logger.info(f"Discovered datasets in '{DATA_ROOT}': {available}")

    # Save master schema comparison report
    schema_reports = get_all_schema_reports(DATA_ROOT)
    with open(os.path.join(METRICS_DIR, "schema_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(_json_clean(schema_reports), f, indent=2)

    run_list = args.datasets if args.datasets else (available + ["combined"])
    for ds_id in run_list:
        if ds_id != "combined" and ds_id not in available:
            logger.warning(f"Skipping '{ds_id}' (not found in '{DATA_ROOT}').")
            continue
        train_and_evaluate_dataset(
            dataset_id=ds_id,
            epochs=args.epochs,
            data_root=DATA_ROOT,
            split_protocol=args.split,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

