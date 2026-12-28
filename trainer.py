"""
trainer.py — Scalable, leakage-free, multi-mode T-GNN training, replay, resume,
inference, and evaluation engine for Tax Pulse.

Preserves the EXACT `TGNN` and `MultiTaskLoss` architecture from `model_tgnn.py`.
Modes supported:
  - fresh              : New model trained on selected training datasets.
  - incremental        : Load compatible checkpoint, train on new/selected train datasets.
  - incremental_replay : Load compatible checkpoint, train on new train datasets PLUS
                         a coherent subgraph/temporal-window replay buffer sampled
                         STRICTLY from previous training datasets (never val/test).
  - resume             : Restore weights, optimizer, scheduler, epoch, RNG state & config.
  - inference          : Score new/unlabelled datasets strictly without retraining.
  - evaluate           : Frozen-weight evaluation on validation or authorized test datasets.
"""

import hashlib
import json
import math
import os
import random
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from config import (
    CACHE_DIR,
    DEFAULT_MODEL_CFG,
    EDGE_BINARY_COLS,
    EDGE_NUMERIC_COLS,
    MODELS_DIR,
    NODE_FEATURE_COLS,
    PREDICTIONS_DIR,
    REPLAY_DIR,
    ensure_directories,
)
from model_tgnn import MultiTaskLoss, TGNN
from registry import (
    get_dataset,
    get_model,
    init_db,
    link_dataset_model,
    mark_dataset_preprocessed,
    next_model_version,
    register_experiment,
    register_model,
)

FEATURE_SCHEMA_VERSION = "v2_node3_edge5"
FEATURE_HASH = hashlib.sha256(
    json.dumps({"node": NODE_FEATURE_COLS, "edge_num": EDGE_NUMERIC_COLS, "edge_bin": EDGE_BINARY_COLS}, sort_keys=True).encode()
).hexdigest()[:12]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _resolve_device(req: str = "auto") -> torch.device:
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _config_hash(cfg: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    return obj


# ── Metrics (Separate Edge & Node Tasks, Honest Reporting) ────────────────────

def compute_rich_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Compute full research-grade binary metrics:
      accuracy, always_normal_accuracy, precision, recall, f1, pr_auc (AP),
      roc_auc, mcc, fpr, confusion_matrix, support counts, prevalence, threshold.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    n = int(len(y_t))
    if n == 0:
        return {"n": 0, "positives": 0, "negatives": 0, "prevalence": None, "accuracy": None}

    n_pos = int(y_t.sum())
    n_neg = n - n_pos
    prevalence = float(n_pos / n)
    always_normal_acc = float(n_neg / n)
    y_hat = (y_p >= threshold).astype(int)

    tn = int(((y_t == 0) & (y_hat == 0)).sum())
    fp = int(((y_t == 0) & (y_hat == 1)).sum())
    fn = int(((y_t == 1) & (y_hat == 0)).sum())
    tp = int(((y_t == 1) & (y_hat == 1)).sum())

    acc = float(accuracy_score(y_t, y_hat))
    fpr = float(fp / n_neg) if n_neg > 0 else None

    if n_pos == 0 or n_neg == 0:
        return {
            "n": n,
            "positives": n_pos,
            "negatives": n_neg,
            "prevalence": prevalence,
            "accuracy": acc,
            "always_normal_accuracy": always_normal_acc,
            "precision": None,
            "recall": None,
            "f1": None,
            "pr_auc": None,
            "ap": None,
            "roc_auc": None,
            "auc": None,
            "mcc": None,
            "fpr": fpr,
            "threshold": round(float(threshold), 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    prec = float(precision_score(y_t, y_hat, zero_division=0))
    rec = float(recall_score(y_t, y_hat, zero_division=0))
    f1 = float(f1_score(y_t, y_hat, zero_division=0))
    try:
        ap = float(average_precision_score(y_t, y_p))
    except Exception:
        ap = None
    try:
        auc = float(roc_auc_score(y_t, y_p))
    except Exception:
        auc = None
    try:
        mcc = float(matthews_corrcoef(y_t, y_hat))
    except Exception:
        mcc = None

    return {
        "n": n,
        "positives": n_pos,
        "negatives": n_neg,
        "prevalence": prevalence,
        "accuracy": acc,
        "always_normal_accuracy": always_normal_acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pr_auc": ap,
        "ap": ap,
        "roc_auc": auc,
        "auc": auc,
        "mcc": mcc,
        "fpr": fpr,
        "threshold": round(float(threshold), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def calibrate_threshold_val(y_val: np.ndarray, prob_val: np.ndarray, metric: str = "f1") -> Tuple[float, Dict[str, Any]]:
    """Calibrate binary threshold strictly on VALIDATION predictions."""
    y_v = np.asarray(y_val, dtype=int)
    p_v = np.asarray(prob_val, dtype=float)
    if len(y_v) == 0 or y_v.sum() == 0 or y_v.sum() == len(y_v):
        return 0.50, compute_rich_metrics(y_v, p_v, 0.50)

    # Candidate grid combining quantiles and uniform steps so skewed probs are handled accurately
    grid = np.unique(np.concatenate([
        np.linspace(0.05, 0.95, 91),
        np.quantile(p_v, np.linspace(0.50, 0.995, 25)),
    ]))
    best_th, best_score = 0.50, -1.0
    for th in grid:
        pred = (p_v >= th).astype(int)
        if metric == "mcc":
            s = float(matthews_corrcoef(y_v, pred))
        else:
            s = float(f1_score(y_v, pred, zero_division=0))
        if s > best_score:
            best_score = s
            best_th = float(th)
    return best_th, compute_rich_metrics(y_v, p_v, best_th)


# ── Hash-Keyed Preprocessing Cache (Per Independent Dataset Graph) ────────────

def load_raw_graph_arrays(dataset_id: str) -> Dict[str, Any]:
    """
    Load & normalize one independent dataset graph (unscaled raw numeric features!)
    with automatic SHA-256 + feature-hash caching under `artifacts/cache/`.
    NEVER leaks labels, GSTINs, invoice IDs, or company names into feature arrays!
    """
    ensure_directories()
    ds = get_dataset(dataset_id)
    if ds is None:
        raise KeyError(f"Dataset '{dataset_id}' not found in SQLite registry.")
    if ds["validation_status"] == "incompatible":
        raise ValueError(f"Dataset '{dataset_id}' is incompatible and cannot be processed.")

    safe_id = dataset_id.replace("::", "__").replace("/", "_").replace("\\", "_")
    cache_path = os.path.join(CACHE_DIR, f"{safe_id}_{ds['combined_hash'][:12]}_{FEATURE_HASH}.npz")

    if os.path.isfile(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        return {
            "dataset_id": dataset_id,
            "collection": ds["collection"],
            "name": ds["name"],
            "hash": ds["combined_hash"],
            "N": int(z["N"]),
            "E": int(z["E"]),
            "x_node_raw": z["x_node_raw"],
            "y_node": z["y_node"],
            "has_node_labels": bool(z["has_node_labels"]),
            "src": z["src"],
            "dst": z["dst"],
            "timestamps": z["timestamps"],
            "edge_num_raw": z["edge_num_raw"],
            "edge_bin": z["edge_bin"],
            "y_edge": z["y_edge"],
            "has_edge_labels": bool(z["has_edge_labels"]),
            "is_circular": z["is_circular"],
            "cached": True,
        }

    comp_path = os.path.join(ds["folder_path"], ds["companies_file"])
    inv_path = os.path.join(ds["folder_path"], ds["invoices_file"])
    df_c = pd.read_csv(comp_path)
    df_i = pd.read_csv(inv_path)

    # Strictly clean ID keys (used ONLY for graph indexing — NEVER as predictor features!)
    df_c["gstin"] = df_c["gstin"].astype(str).str.strip()
    df_i["seller_gstin"] = df_i["seller_gstin"].astype(str).str.strip()
    df_i["buyer_gstin"] = df_i["buyer_gstin"].astype(str).str.strip()

    all_gstins = pd.Index(
        pd.concat([df_c["gstin"], df_i["seller_gstin"], df_i["buyer_gstin"]], ignore_index=True).unique()
    )
    g2id = {g: i for i, g in enumerate(all_gstins)}
    N = len(g2id)

    df_i["dt"] = pd.to_datetime(df_i["timestamp"], errors="coerce")
    # Fill any rare bad timestamps with earliest valid time so sorting stays stable
    valid_min = df_i["dt"].min()
    if pd.isna(valid_min):
        valid_min = pd.Timestamp("2024-01-01")
    df_i["dt"] = df_i["dt"].fillna(valid_min)
    df_i = df_i.sort_values("dt", kind="mergesort").reset_index(drop=True)

    # Coerce observed numeric fields (no label usage!)
    for c in NODE_FEATURE_COLS:
        df_c[c] = pd.to_numeric(df_c[c], errors="coerce").fillna(0.0)
    x_node_raw = np.zeros((N, len(NODE_FEATURE_COLS)), dtype=np.float32)
    y_node = np.zeros(N, dtype=np.int64)
    has_node_labels = ("is_shell" in df_c.columns and df_c["is_shell"].notna().any())
    c_nids = df_c["gstin"].map(g2id).values
    x_node_raw[c_nids] = df_c[NODE_FEATURE_COLS].values.astype(np.float32)
    if has_node_labels:
        y_node[c_nids] = pd.to_numeric(df_c["is_shell"], errors="coerce").fillna(0).astype(np.int64).values

    # Observed invoice tax-consistency features (derived strictly from observed invoice values!)
    taxable = pd.to_numeric(df_i["taxable_amount"], errors="coerce").fillna(0.0)
    rate = pd.to_numeric(df_i["gst_rate"], errors="coerce").fillna(0.0)
    gst_amt = pd.to_numeric(df_i["gst_amount"], errors="coerce").fillna(taxable * rate) if "gst_amount" in df_i.columns else taxable * rate
    gst_diff = (gst_amt - taxable * rate).abs()
    df_i["gst_mismatch_log"] = np.log1p(gst_diff.clip(lower=0.0))
    df_i["gst_mismatch_ratio"] = gst_diff / taxable.clip(lower=1.0)
    df_i["taxable_amount"] = taxable
    df_i["gst_rate"] = rate

    edge_num_raw = df_i[EDGE_NUMERIC_COLS].values.astype(np.float32)
    edge_bin = pd.to_numeric(df_i["has_eway_bill"], errors="coerce").fillna(0).values.astype(np.float32).reshape(-1, len(EDGE_BINARY_COLS))
    src = df_i["seller_gstin"].map(g2id).values.astype(np.int64)
    dst = df_i["buyer_gstin"].map(g2id).values.astype(np.int64)
    t0 = df_i["dt"].min()
    timestamps = (df_i["dt"] - t0).dt.total_seconds().values.astype(np.float32)

    has_edge_labels = ("is_fraud" in df_i.columns and df_i["is_fraud"].notna().any())
    y_edge = pd.to_numeric(df_i["is_fraud"], errors="coerce").fillna(0).astype(np.int64).values if has_edge_labels else np.zeros(len(df_i), dtype=np.int64)
    if "fraud_category" in df_i.columns:
        is_circ = df_i["fraud_category"].astype(str).str.startswith("Circular", na=False).values.astype(np.int8)
    else:
        is_circ = np.zeros(len(df_i), dtype=np.int8)

    np.savez_compressed(
        cache_path,
        N=np.int64(N),
        E=np.int64(len(df_i)),
        x_node_raw=x_node_raw,
        y_node=y_node,
        has_node_labels=np.bool_(has_node_labels),
        src=src,
        dst=dst,
        timestamps=timestamps,
        edge_num_raw=edge_num_raw,
        edge_bin=edge_bin,
        y_edge=y_edge,
        has_edge_labels=np.bool_(has_edge_labels),
        is_circular=is_circ,
    )
    mark_dataset_preprocessed(dataset_id)

    return {
        "dataset_id": dataset_id,
        "collection": ds["collection"],
        "name": ds["name"],
        "hash": ds["combined_hash"],
        "N": N,
        "E": len(df_i),
        "x_node_raw": x_node_raw,
        "y_node": y_node,
        "has_node_labels": has_node_labels,
        "src": src,
        "dst": dst,
        "timestamps": timestamps,
        "edge_num_raw": edge_num_raw,
        "edge_bin": edge_bin,
        "y_edge": y_edge,
        "has_edge_labels": has_edge_labels,
        "is_circular": is_circ,
        "cached": False,
    }


def _fit_scalers_from_graphs(graphs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fit StandardScalers STRICTLY on training graphs only."""
    xn = np.vstack([g["x_node_raw"] for g in graphs])
    en = np.vstack([g["edge_num_raw"] for g in graphs])
    sn = StandardScaler().fit(xn)
    se = StandardScaler().fit(en)
    return {
        "node_mean": sn.mean_.astype(np.float32),
        "node_scale": np.where(sn.scale_ == 0, 1.0, sn.scale_).astype(np.float32),
        "edge_mean": se.mean_.astype(np.float32),
        "edge_scale": np.where(se.scale_ == 0, 1.0, se.scale_).astype(np.float32),
    }


def _apply_scalers(g: Dict[str, Any], scalers: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    x_node = ((g["x_node_raw"] - scalers["node_mean"]) / scalers["node_scale"]).astype(np.float32)
    e_num = ((g["edge_num_raw"] - scalers["edge_mean"]) / scalers["edge_scale"]).astype(np.float32)
    edge_attr = np.hstack([e_num, g["edge_bin"]]).astype(np.float32)
    return x_node, edge_attr


# ── Strict Chronological Chunking (Same-Timestamp Safe!) ──────────────────────

def _build_chronological_chunks(timestamps: np.ndarray, target_batch_size: int) -> List[Tuple[int, int]]:
    """
    Partition sorted edges [0..E) into contiguous chronological slices such that
    edges sharing the EXACT same timestamp are ALWAYS kept in the same chunk.
    """
    E = len(timestamps)
    if E == 0:
        return []
    chunks = []
    start = 0
    while start < E:
        end = min(start + max(target_batch_size, 1), E)
        # Advance end if next edge shares timestamp with end-1
        while end < E and timestamps[end] == timestamps[end - 1]:
            end += 1
        chunks.append((start, end))
        start = end
    return chunks


class _RollingNeighborState:
    """Fast CPU-side rolling K-most-recent temporal neighbor tracker (strictly prior!)."""

    def __init__(self, n_nodes: int, k: int, edge_dim: int):
        self.n_nodes = n_nodes
        self.k = k
        self.edge_dim = edge_dim
        self.buf = [deque(maxlen=k) for _ in range(n_nodes)]
        self.neigh_idx = np.zeros((n_nodes, k), dtype=np.int64)
        self.neigh_attr = np.zeros((n_nodes, k, edge_dim), dtype=np.float32)
        self.neigh_ts = np.zeros((n_nodes, k), dtype=np.float32)
        self.valid = np.zeros((n_nodes, k), dtype=bool)

    def get_tensors(self, device: torch.device):
        return (
            torch.tensor(self.neigh_idx, dtype=torch.int64, device=device),
            torch.tensor(self.neigh_attr, dtype=torch.float32, device=device),
            torch.tensor(self.neigh_ts, dtype=torch.float32, device=device),
            torch.tensor(self.valid, dtype=torch.bool, device=device),
        )

    def update(self, src_c: np.ndarray, dst_c: np.ndarray, ts_c: np.ndarray, ea_c: np.ndarray):
        touched = set()
        for i in range(len(src_c)):
            s, d, t, a = int(src_c[i]), int(dst_c[i]), float(ts_c[i]), ea_c[i]
            self.buf[s].appendleft((t, d, a))
            self.buf[d].appendleft((t, s, a))
            touched.add(s)
            touched.add(d)
        for u in touched:
            q = self.buf[u]
            self.valid[u, :] = False
            for j, (t, nbr, a) in enumerate(q):
                self.neigh_idx[u, j] = nbr
                self.neigh_attr[u, j] = a
                self.neigh_ts[u, j] = t
                self.valid[u, j] = True


def _ensure_memory_size(model: TGNN, n_nodes: int, device: torch.device) -> None:
    """
    Resize the non-parameter NodeMemory buffers to fit an independent dataset graph
    without touching ANY learned model weights (GRU/MLP/TGAT/heads stay identical!).
    """
    if model.memory.n_nodes != n_nodes or model.memory.memory.shape[0] != n_nodes:
        model.memory.n_nodes = n_nodes
        model.n_nodes = n_nodes
        model.memory.memory = torch.zeros(n_nodes, model.mem_dim, device=device)
        model.memory.last_update = torch.zeros(n_nodes, device=device)
    else:
        model.memory.reset()


def _forward_prior_state(
    model: TGNN,
    x_node: torch.Tensor,
    ei_c: torch.Tensor,
    ea_c: torch.Tensor,
    ni_p: torch.Tensor,
    na_p: torch.Tensor,
    nt_p: torch.Tensor,
    vm_p: torch.Tensor,
    t_query: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Score a chunk of edges strictly using PRIOR node memory and PRIOR temporal neighbors
    (zero same-timestamp or future leakage!), reusing the exact existing TGNN modules.
    """
    device = x_node.device
    N = x_node.size(0)
    t_q = torch.tensor(t_query, device=device, dtype=torch.float32)

    x_proj = model.node_proj(x_node)
    all_ids = torch.arange(N, device=device)
    s_mem = model.memory.get(all_ids)
    s = s_mem + x_proj

    z = s
    z_proj = s
    for layer_idx, tgat in enumerate(model.tgat_layers):
        K = ni_p.size(1)
        nid_flat = ni_p.reshape(-1).clamp(0, N - 1)
        s_neigh = s[nid_flat].view(N, K, model.mem_dim)
        phi_zero = model.time_enc(torch.zeros(N, device=device))
        dt_neigh = (t_q - nt_p).clamp(min=0.0)
        phi_delta = model.time_enc(dt_neigh.reshape(-1)).view(N, K, model.time_dim)
        z_new = tgat(z if layer_idx == 0 else z_proj, s_neigh, phi_zero, phi_delta, na_p, vm_p)
        if layer_idx < model.n_layers - 1:
            z_proj = model.layer_proj[layer_idx](z_new)
        z = z_new

    logit_node = model.node_head(torch.cat([z, s_mem], dim=-1)).squeeze(-1)
    edge_in = torch.cat([z[ei_c[0]], z[ei_c[1]], ea_c], dim=-1)
    logit_edge = model.edge_head(edge_in).squeeze(-1)
    return logit_node, logit_edge


def _update_memory_with_chunk(
    model: TGNN,
    x_node: torch.Tensor,
    ei_c: torch.Tensor,
    ea_c: torch.Tensor,
    ts_c: torch.Tensor,
) -> None:
    """Update dynamic GRU node memory AFTER scoring the timestamp chunk."""
    with torch.no_grad():
        N = x_node.size(0)
        x_proj = model.node_proj(x_node)
        all_ids = torch.arange(N, device=x_node.device)
        s = model.memory.get(all_ids) + x_proj
        src_ids, dst_ids = ei_c[0], ei_c[1]
        dt_src = (ts_c - model.memory.get_last_update(src_ids)).clamp(min=0.0)
        dt_dst = (ts_c - model.memory.get_last_update(dst_ids)).clamp(min=0.0)
        m_src, m_dst = model.msg_mlp(s[src_ids], s[dst_ids], model.time_enc(dt_src), model.time_enc(dt_dst), ea_c)
        agg = model._scatter_mean(m_src, src_ids, N) + model._scatter_mean(m_dst, dst_ids, N)
        active = torch.unique(torch.cat([src_ids, dst_ids]))
        model.memory.update(active, agg[active], ts_c.float().mean().expand(len(active)))


# ── Subgraph-Preserving Experience Replay Buffer ──────────────────────────────

def build_replay_windows(
    prev_train_ids: List[str],
    replay_ratio: float = 0.25,
    max_edges_per_ds: int = 4000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Construct a training-only experience replay set that PRESERVES temporal sequences,
    entity relationships, fraud transactions, circular patterns, and hard negatives
    by sampling contiguous chronological subgraph windows (never isolated random edges!).
    """
    rng = np.random.RandomState(seed)
    replay_graphs: List[Dict[str, Any]] = []
    meta = {"source_datasets": [], "replay_edges": 0, "replay_fraud": 0, "replay_circular": 0, "replay_ratio": replay_ratio}

    for ds_id in prev_train_ids:
        ds = get_dataset(ds_id)
        if not ds or ds["role"] == "test" or ds["role"] == "validation":
            continue  # HARD GUARD: replay NEVER contains validation or test data!
        if not ds["has_invoice_labels"]:
            continue
        g = load_raw_graph_arrays(ds_id)
        E = g["E"]
        target_e = min(int(max(E * replay_ratio, 512)), max_edges_per_ds, E)
        if target_e >= E:
            sub_g = g
        else:
            # Choose contiguous temporal window prioritizing high fraud + circular density
            win_len = target_e
            n_cand = min(6, max(1, (E - win_len) // max(win_len // 3, 1) + 1))
            best_score, best_start = -1.0, 0
            for _ in range(n_cand):
                st_idx = int(rng.randint(0, max(1, E - win_len + 1)))
                score = float(g["y_edge"][st_idx : st_idx + win_len].sum() + 2.0 * g["is_circular"][st_idx : st_idx + win_len].sum())
                # Mix random jitter so legitimate/hard-negative windows are represented too
                score += float(rng.uniform(0, 0.25 * max(score, 1.0)))
                if score > best_score:
                    best_score = score
                    best_start = st_idx
            sl = slice(best_start, best_start + win_len)
            sub_g = dict(g)
            sub_g["E"] = win_len
            sub_g["src"] = g["src"][sl]
            sub_g["dst"] = g["dst"][sl]
            sub_g["timestamps"] = g["timestamps"][sl] - g["timestamps"][sl][0]
            sub_g["edge_num_raw"] = g["edge_num_raw"][sl]
            sub_g["edge_bin"] = g["edge_bin"][sl]
            sub_g["y_edge"] = g["y_edge"][sl]
            sub_g["is_circular"] = g["is_circular"][sl]
            sub_g["dataset_id"] = f"{ds_id}[replay_window]"

        replay_graphs.append(sub_g)
        meta["source_datasets"].append(ds_id)
        meta["replay_edges"] += int(sub_g["E"])
        meta["replay_fraud"] += int(sub_g["y_edge"].sum())
        meta["replay_circular"] += int(sub_g["is_circular"].sum())

    return replay_graphs, meta


# ── Evaluate One or More Independent Graphs Strictly Chronologically ──────────

def evaluate_graphs(
    model: TGNN,
    graphs: List[Dict[str, Any]],
    scalers: Dict[str, Any],
    device: torch.device,
    batch_size: int = 2048,
    k_neighbors: int = 10,
    edge_threshold: Optional[float] = None,
    node_threshold: Optional[float] = None,
    calibrate: bool = False,
) -> Dict[str, Any]:
    """
    Strictly causal chronological inference & evaluation across independent dataset graphs.
    Resets memory before each dataset graph and scores each timestamp chunk strictly
    from PRIOR history before updating memory.
    """
    model.eval()
    all_ye, all_pe, all_yn, all_pn = [], [], [], []
    per_ds = {}
    total_edges = 0
    t_infer_start = time.perf_counter()

    with torch.no_grad():
        for g in graphs:
            _ensure_memory_size(model, g["N"], device)
            x_np, ea_np = _apply_scalers(g, scalers)
            x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
            nbr_state = _RollingNeighborState(g["N"], k_neighbors, ea_np.shape[1])

            chunks = _build_chronological_chunks(g["timestamps"], batch_size)
            pe_ds = np.zeros(g["E"], dtype=np.float32)

            for s_i, e_i in chunks:
                ei_c = torch.tensor(np.stack([g["src"][s_i:e_i], g["dst"][s_i:e_i]]), dtype=torch.int64, device=device)
                ea_c = torch.tensor(ea_np[s_i:e_i], dtype=torch.float32, device=device)
                ts_c = torch.tensor(g["timestamps"][s_i:e_i], dtype=torch.float32, device=device)
                ni_p, na_p, nt_p, vm_p = nbr_state.get_tensors(device)
                t_q = float(g["timestamps"][e_i - 1])

                ln_c, le_c = _forward_prior_state(model, x_t, ei_c, ea_c, ni_p, na_p, nt_p, vm_p, t_q)
                pe_ds[s_i:e_i] = torch.sigmoid(le_c).cpu().numpy()

                # Update memory & rolling neighbor state ONLY AFTER scoring this timestamp chunk
                _update_memory_with_chunk(model, x_t, ei_c, ea_c, ts_c)
                nbr_state.update(g["src"][s_i:e_i], g["dst"][s_i:e_i], g["timestamps"][s_i:e_i], ea_np[s_i:e_i])

            # Node shell probabilities measured strictly at end of observed horizon
            ni_p, na_p, nt_p, vm_p = nbr_state.get_tensors(device)
            t_end = float(g["timestamps"][-1]) if g["E"] > 0 else 0.0
            dummy_ei = torch.zeros((2, 1), dtype=torch.int64, device=device)
            dummy_ea = torch.zeros((1, ea_np.shape[1]), dtype=torch.float32, device=device)
            ln_end, _ = _forward_prior_state(model, x_t, dummy_ei, dummy_ea, ni_p, na_p, nt_p, vm_p, t_end)
            pn_ds = torch.sigmoid(ln_end).cpu().numpy()

            total_edges += g["E"]
            if g["has_edge_labels"]:
                all_ye.append(g["y_edge"])
                all_pe.append(pe_ds)
            if g["has_node_labels"]:
                all_yn.append(g["y_node"])
                all_pn.append(pn_ds)

            per_ds[g["dataset_id"]] = {
                "edge_probs": pe_ds,
                "node_probs": pn_ds,
                "has_edge_labels": g["has_edge_labels"],
                "has_node_labels": g["has_node_labels"],
            }

    elapsed_ms = (time.perf_counter() - t_infer_start) * 1000.0
    lat_ms = elapsed_ms / max(total_edges, 1)

    ye_cat = np.concatenate(all_ye) if all_ye else np.array([], dtype=np.int64)
    pe_cat = np.concatenate(all_pe) if all_pe else np.array([], dtype=np.float32)
    yn_cat = np.concatenate(all_yn) if all_yn else np.array([], dtype=np.int64)
    pn_cat = np.concatenate(all_pn) if all_pn else np.array([], dtype=np.float32)

    if calibrate:
        edge_th, edge_metrics = calibrate_threshold_val(ye_cat, pe_cat)
        node_th, node_metrics = calibrate_threshold_val(yn_cat, pn_cat)
    else:
        edge_th = 0.50 if edge_threshold is None else float(edge_threshold)
        node_th = 0.50 if node_threshold is None else float(node_threshold)
        edge_metrics = compute_rich_metrics(ye_cat, pe_cat, edge_th)
        node_metrics = compute_rich_metrics(yn_cat, pn_cat, node_th)

    edge_metrics["latency_ms"] = float(lat_ms)

    # Per-dataset summary metrics using chosen threshold
    per_ds_metrics = {}
    for g in graphs:
        p = per_ds[g["dataset_id"]]
        per_ds_metrics[g["dataset_id"]] = {
            "edge": compute_rich_metrics(g["y_edge"], p["edge_probs"], edge_th) if g["has_edge_labels"] else None,
            "node": compute_rich_metrics(g["y_node"], p["node_probs"], node_th) if g["has_node_labels"] else None,
        }

    return {
        "edge_metrics": edge_metrics,
        "node_metrics": node_metrics,
        "edge_threshold": edge_th,
        "node_threshold": node_th,
        "per_dataset_metrics": per_ds_metrics,
        "predictions": per_ds,
        "total_edges": total_edges,
        "latency_ms": float(lat_ms),
    }


def _compute_val_loss(
    model: TGNN,
    graphs: List[Dict[str, Any]],
    scalers: Dict[str, Any],
    criterion: MultiTaskLoss,
    device: torch.device,
    batch_size: int = 2048,
    k_neighbors: int = 10,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for g in graphs:
            if not g["has_edge_labels"]:
                continue
            _ensure_memory_size(model, g["N"], device)
            x_np, ea_np = _apply_scalers(g, scalers)
            x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
            y_n_t = torch.tensor(g["y_node"], dtype=torch.int64, device=device)
            nbr_state = _RollingNeighborState(g["N"], k_neighbors, ea_np.shape[1])
            for s_i, e_i in _build_chronological_chunks(g["timestamps"], batch_size):
                ei_c = torch.tensor(np.stack([g["src"][s_i:e_i], g["dst"][s_i:e_i]]), dtype=torch.int64, device=device)
                ea_c = torch.tensor(ea_np[s_i:e_i], dtype=torch.float32, device=device)
                ts_c = torch.tensor(g["timestamps"][s_i:e_i], dtype=torch.float32, device=device)
                ye_c = torch.tensor(g["y_edge"][s_i:e_i], dtype=torch.int64, device=device)
                ni_p, na_p, nt_p, vm_p = nbr_state.get_tensors(device)
                ln_c, le_c = _forward_prior_state(model, x_t, ei_c, ea_c, ni_p, na_p, nt_p, vm_p, float(g["timestamps"][e_i - 1]))
                ld = criterion(ln_c, y_n_t, le_c, ye_c, model)
                losses.append(float(ld["total"].item()))
                _update_memory_with_chunk(model, x_t, ei_c, ea_c, ts_c)
                nbr_state.update(g["src"][s_i:e_i], g["dst"][s_i:e_i], g["timestamps"][s_i:e_i], ea_np[s_i:e_i])
    return float(np.mean(losses)) if losses else 0.0


# ── Build / Load Compatible TGNN Checkpoint ───────────────────────────────────

def _create_tgnn(arch: Dict[str, Any], node_dim: int, edge_dim: int, device: torch.device) -> TGNN:
    return TGNN(
        n_nodes=10,  # resized per independent graph before each pass
        node_feat_dim=node_dim,
        edge_feat_dim=edge_dim,
        mem_dim=int(arch.get("mem_dim", 64)),
        time_dim=int(arch.get("time_dim", 64)),
        msg_dim=int(arch.get("msg_dim", 64)),
        n_heads=int(arch.get("n_heads", 4)),
        emb_dim=int(arch.get("emb_dim", 64)),
        dropout=float(arch.get("dropout", 0.2)),
        n_layers=int(arch.get("n_layers", 2)),
    ).to(device)


def _load_checkpoint_compat(model_id: str, device: torch.device) -> Tuple[TGNN, Dict[str, Any]]:
    rec = get_model(model_id)
    if rec is None:
        raise KeyError(f"Base model '{model_id}' not found in Model Registry.")
    ckpt_path = rec["checkpoint_path"]
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file missing: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    node_dim = int(ckpt.get("node_feat_dim", rec.get("node_feat_dim", 3)))
    edge_dim = int(ckpt.get("edge_feat_dim", rec.get("edge_feat_dim", 5)))
    arch = ckpt.get("arch") or ckpt.get("cfg") or rec.get("arch") or {}

    if edge_dim != (len(EDGE_NUMERIC_COLS) + len(EDGE_BINARY_COLS)) or node_dim != len(NODE_FEATURE_COLS):
        raise ValueError(
            f"Incompatible feature dimensions in checkpoint '{model_id}': "
            f"expected (node={len(NODE_FEATURE_COLS)}, edge={len(EDGE_NUMERIC_COLS)+len(EDGE_BINARY_COLS)}), "
            f"got (node={node_dim}, edge={edge_dim})."
        )

    model = _create_tgnn(arch, node_dim, edge_dim, device)
    state = ckpt["model_state"]
    # Ignore memory buffer shape mismatch (memory is resized per independent graph!)
    filtered = {k: v for k, v in state.items() if not k.startswith("memory.memory") and not k.startswith("memory.last_update")}
    model.load_state_dict(filtered, strict=False)
    return model, ckpt


# ── Strict Role Guards ────────────────────────────────────────────────────────

def _enforce_role_guards(mode: str, train_ids: List[str], val_ids: List[str], eval_ids: List[str]) -> None:
    if mode in ("fresh", "incremental", "incremental_replay", "resume"):
        seen_hashes: Dict[str, str] = {}
        for dsid in train_ids:
            rec = get_dataset(dsid)
            if rec is None:
                raise KeyError(f"Training dataset '{dsid}' is not registered.")
            if rec["role"] == "test":
                raise ValueError(f"DATA LEAKAGE BLOCKED: Test dataset '{dsid}' CANNOT be used for training!")
            if rec["role"] == "validation":
                raise ValueError(f"DATA LEAKAGE BLOCKED: Validation dataset '{dsid}' CANNOT be used for training!")
            if not rec["has_invoice_labels"]:
                raise ValueError(f"Unlabelled dataset '{dsid}' cannot be used for supervised training (use Inference Only).")
            if rec["validation_status"] == "incompatible":
                raise ValueError(f"Incompatible dataset '{dsid}' cannot be used for training.")
            ch = rec.get("combined_hash") or ""
            if ch and ch in seen_hashes:
                raise ValueError(
                    f"DUPLICATE DATASET BLOCKED: '{dsid}' has identical SHA-256 hash ({ch[:12]}) to '{seen_hashes[ch]}'!"
                )
            if ch:
                seen_hashes[ch] = dsid
        for dsid in val_ids:
            rec = get_dataset(dsid)
            if rec is None:
                raise KeyError(f"Validation dataset '{dsid}' is not registered.")
            if rec["role"] == "test":
                raise ValueError(f"DATA LEAKAGE BLOCKED: Test dataset '{dsid}' CANNOT be used for validation/early stopping!")
            if not rec["has_invoice_labels"]:
                raise ValueError(f"Unlabelled dataset '{dsid}' cannot be used for validation.")
            ch = rec.get("combined_hash") or ""
            if ch and ch in seen_hashes:
                raise ValueError(
                    f"DATA LEAKAGE BLOCKED: Validation dataset '{dsid}' duplicates training dataset '{seen_hashes[ch]}'!"
                )
    elif mode == "evaluate":
        for dsid in eval_ids:
            rec = get_dataset(dsid)
            if rec is None:
                raise KeyError(f"Evaluation dataset '{dsid}' is not registered.")
            if not rec["has_invoice_labels"]:
                raise ValueError(f"Unlabelled dataset '{dsid}' cannot be evaluated with ground-truth metrics (use Inference Only).")


# ── Main Unified Runner (All 6 Modes) ─────────────────────────────────────────

def run_experiment(
    config: Dict[str, Any],
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_flag_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute any of the 6 supported platform modes:
      fresh | incremental | incremental_replay | resume | inference | evaluate
    Returns structured result dictionary and persists all artifacts in SQLite + disk.
    """
    init_db()
    ensure_directories()

    mode = str(config.get("mode", "fresh")).lower()
    if mode not in ("fresh", "incremental", "incremental_replay", "resume", "inference", "evaluate"):
        raise ValueError(f"Unsupported mode: '{mode}'.")

    train_ids: List[str] = list(config.get("train_datasets", []))
    val_ids: List[str] = list(config.get("val_datasets", []))
    eval_ids: List[str] = list(config.get("eval_datasets", []))
    base_model_id: Optional[str] = config.get("base_model_id")
    collection = str(config.get("collection", "custom"))
    seed = int(config.get("seed", 42))
    device = _resolve_device(str(config.get("device", "auto")))
    max_epochs = int(config.get("max_epochs", 40))
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))
    batch_size = int(config.get("batch_size", 2048))
    k_neighbors = int(config.get("k_neighbors", 10))
    opt_name = str(config.get("optimizer", "adamw")).lower()
    ckpt_freq = int(config.get("checkpoint_freq", 5))
    es_cfg = config.get("early_stopping", {}) or {}
    es_enabled = bool(es_cfg.get("enabled", True))
    es_patience = int(es_cfg.get("patience", 10))
    es_monitor = str(es_cfg.get("monitor", "pr_auc")).lower()  # pr_auc | f1 | val_loss
    replay_cfg = config.get("replay", {}) or {}
    replay_ratio = float(replay_cfg.get("ratio", 0.25))
    replay_max_edges = int(replay_cfg.get("max_edges_per_dataset", 4000))
    is_exploratory = bool(config.get("is_exploratory", False))
    notes = str(config.get("notes", ""))

    arch = {
        "mem_dim": int(config.get("mem_dim", DEFAULT_MODEL_CFG["mem_dim"])),
        "time_dim": int(config.get("time_dim", DEFAULT_MODEL_CFG["time_dim"])),
        "msg_dim": int(config.get("msg_dim", DEFAULT_MODEL_CFG["msg_dim"])),
        "n_heads": int(config.get("n_heads", DEFAULT_MODEL_CFG["n_heads"])),
        "emb_dim": int(config.get("emb_dim", DEFAULT_MODEL_CFG["emb_dim"])),
        "n_layers": int(config.get("n_layers", DEFAULT_MODEL_CFG["n_layers"])),
        "dropout": float(config.get("dropout", DEFAULT_MODEL_CFG["dropout"])),
    }

    _enforce_role_guards(mode, train_ids, val_ids, eval_ids)
    _set_seed(seed)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    exp_id = str(config.get("exp_id") or f"exp_{mode}_{stamp}")
    t0 = time.time()

    # ── MODE E: INFERENCE ONLY ────────────────────────────────────────────
    if mode == "inference":
        if not base_model_id:
            raise ValueError("Inference mode requires 'base_model_id'.")
        if not eval_ids:
            raise ValueError("Inference mode requires at least one dataset in 'eval_datasets'.")
        model, ckpt = _load_checkpoint_compat(base_model_id, device)
        graphs = [load_raw_graph_arrays(d) for d in eval_ids]
        scalers = ckpt.get("scalers") or _fit_scalers_from_graphs(graphs)
        e_th = float(ckpt.get("calibrated_threshold", 0.50))
        n_th = float(ckpt.get("calibrated_node_threshold", 0.50))

        ev = evaluate_graphs(model, graphs, scalers, device, batch_size=batch_size, k_neighbors=k_neighbors, edge_threshold=e_th, node_threshold=n_th, calibrate=False)
        out_dir = os.path.join(PREDICTIONS_DIR, exp_id)
        os.makedirs(out_dir, exist_ok=True)
        for dsid, p in ev["predictions"].items():
            safe = dsid.replace("::", "__")
            pd.DataFrame({
                "edge_risk_prob": np.round(p["edge_probs"], 6),
                "pred_is_fraud": (p["edge_probs"] >= e_th).astype(int),
            }).to_csv(os.path.join(out_dir, f"{safe}_edges.csv"), index=False)
            pd.DataFrame({
                "node_shell_prob": np.round(p["node_probs"], 6),
                "pred_is_shell": (p["node_probs"] >= n_th).astype(int),
            }).to_csv(os.path.join(out_dir, f"{safe}_nodes.csv"), index=False)

        dur = time.time() - t0
        register_experiment({
            "exp_id": exp_id,
            "model_id": base_model_id,
            "mode": "inference",
            "dataset_collection": collection,
            "dataset_roles": {"inference": eval_ids},
            "n_test_records": ev["total_edges"],
            "hyperparams": {"edge_threshold": e_th, "node_threshold": n_th, "batch_size": batch_size},
            "duration_seconds": dur,
            "edge_metrics": ev["edge_metrics"],
            "node_metrics": ev["node_metrics"],
            "status": "completed",
            "evaluation_target": ", ".join(eval_ids),
            "is_exploratory": 1,
            "notes": notes or f"Inference-only run saved to {out_dir}",
        })
        return {"exp_id": exp_id, "mode": mode, "model_id": base_model_id, "output_dir": out_dir, "results": _json_safe(ev)}

    # ── MODE F: INDEPENDENT EVALUATION (WEIGHTS FROZEN) ───────────────────
    if mode == "evaluate":
        if not base_model_id:
            raise ValueError("Evaluate mode requires 'base_model_id'.")
        if not eval_ids:
            raise ValueError("Evaluate mode requires at least one dataset in 'eval_datasets'.")
        model, ckpt = _load_checkpoint_compat(base_model_id, device)
        graphs = [load_raw_graph_arrays(d) for d in eval_ids]
        scalers = ckpt.get("scalers") or _fit_scalers_from_graphs(graphs)
        e_th = float(ckpt.get("calibrated_threshold", 0.50))
        n_th = float(ckpt.get("calibrated_node_threshold", 0.50))

        ev = evaluate_graphs(model, graphs, scalers, device, batch_size=batch_size, k_neighbors=k_neighbors, edge_threshold=e_th, node_threshold=n_th, calibrate=False)
        dur = time.time() - t0
        register_experiment({
            "exp_id": exp_id,
            "model_id": base_model_id,
            "mode": "evaluate",
            "dataset_collection": collection,
            "dataset_roles": {"evaluation": eval_ids},
            "n_test_records": ev["total_edges"],
            "hyperparams": {"edge_threshold": e_th, "node_threshold": n_th},
            "duration_seconds": dur,
            "edge_metrics": ev["edge_metrics"],
            "node_metrics": ev["node_metrics"],
            "status": "completed",
            "evaluation_target": ", ".join(eval_ids),
            "is_exploratory": int(is_exploratory),
            "notes": notes or "Frozen-weight independent evaluation.",
        })
        return {
            "exp_id": exp_id,
            "mode": mode,
            "model_id": base_model_id,
            "duration_seconds": dur,
            "edge_metrics": _json_safe(ev["edge_metrics"]),
            "node_metrics": _json_safe(ev["node_metrics"]),
            "per_dataset_metrics": _json_safe(ev["per_dataset_metrics"]),
        }

    # ── TRAINING MODES: fresh | incremental | incremental_replay | resume ─
    if not train_ids:
        raise ValueError("Training requires at least one training dataset in 'train_datasets'.")

    version = next_model_version()
    model_id = f"tgnn_{version}_{mode}_{stamp}"
    ckpt_out_path = os.path.join(MODELS_DIR, f"{model_id}.pth")
    node_dim = len(NODE_FEATURE_COLS)
    edge_dim = len(EDGE_NUMERIC_COLS) + len(EDGE_BINARY_COLS)

    new_train_graphs = [load_raw_graph_arrays(d) for d in train_ids]
    val_graphs = [load_raw_graph_arrays(d) for d in val_ids] if val_ids else []

    replay_graphs: List[Dict[str, Any]] = []
    replay_meta: Dict[str, Any] = {}
    pre_update_val: Optional[Dict[str, Any]] = None
    start_epoch = 1
    prior_ckpt: Dict[str, Any] = {}

    if mode == "fresh":
        model = _create_tgnn(arch, node_dim, edge_dim, device)
        scalers = _fit_scalers_from_graphs(new_train_graphs)
    else:
        if not base_model_id:
            raise ValueError(f"Mode '{mode}' requires 'base_model_id'.")
        model, prior_ckpt = _load_checkpoint_compat(base_model_id, device)
        arch = prior_ckpt.get("arch") or arch
        # Use saved scalers for compatibility; fall back to training graphs only if legacy checkpoint lacked them
        scalers = prior_ckpt.get("scalers") or _fit_scalers_from_graphs(new_train_graphs)

        if val_graphs:
            # Capture pre-update validation score for catastrophic forgetting measurement!
            pre_update_val = evaluate_graphs(
                model, val_graphs, scalers, device, batch_size=batch_size, k_neighbors=k_neighbors,
                edge_threshold=float(prior_ckpt.get("calibrated_threshold", 0.50)),
                node_threshold=float(prior_ckpt.get("calibrated_node_threshold", 0.50)),
                calibrate=False,
            )

        if mode == "incremental_replay":
            base_rec = get_model(base_model_id)
            prev_ds = [d for d in (base_rec.get("train_datasets") or []) if d not in train_ids]
            replay_graphs, replay_meta = build_replay_windows(prev_ds, replay_ratio=replay_ratio, max_edges_per_ds=replay_max_edges, seed=seed)
            replay_meta_path = os.path.join(REPLAY_DIR, f"{exp_id}_replay.json")
            with open(replay_meta_path, "w", encoding="utf-8") as rf:
                json.dump(_json_safe(replay_meta), rf, indent=2)

    all_train_graphs = new_train_graphs + replay_graphs
    total_pos_e = sum(int(g["y_edge"].sum()) for g in all_train_graphs)
    total_e = sum(int(g["E"]) for g in all_train_graphs)
    total_pos_n = sum(int(g["y_node"].sum()) for g in all_train_graphs)
    total_n = sum(int(g["N"]) for g in all_train_graphs)

    pos_w_edge = float((total_e - total_pos_e) / max(total_pos_e, 1))
    pos_w_node = float((total_n - total_pos_n) / max(total_pos_n, 1))

    criterion = MultiTaskLoss(
        pos_weight_node=pos_w_node,
        pos_weight_edge=pos_w_edge,
        lambda1=1.0,
        lambda2=1.0,
        lambda3=0.0,  # CycleConservationLoss disabled cleanly unless sub-6h cycles exist (documented in audit!)
        lambda4=0.0,
        use_focal=False,
    ).to(device)

    if opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_epochs, 1), eta_min=1e-5)

    # Restore exact optimizer / scheduler / RNG / epoch when resuming
    if mode == "resume" and prior_ckpt:
        if prior_ckpt.get("optimizer_state"):
            optimizer.load_state_dict(prior_ckpt["optimizer_state"])
        if prior_ckpt.get("scheduler_state"):
            scheduler.load_state_dict(prior_ckpt["scheduler_state"])
        start_epoch = int(prior_ckpt.get("last_epoch", 0)) + 1
        if prior_ckpt.get("rng_torch") is not None:
            torch.set_rng_state(prior_ckpt["rng_torch"].cpu())
        if prior_ckpt.get("rng_numpy") is not None:
            np.random.set_state(prior_ckpt["rng_numpy"])
        if prior_ckpt.get("rng_python") is not None:
            random.setstate(prior_ckpt["rng_python"])

    history: Dict[str, List[float]] = {
        "epoch": [], "train_loss": [], "val_loss": [],
        "val_precision": [], "val_recall": [], "val_f1": [], "val_pr_auc": [], "lr": [],
    }
    best_monitor_val = -1e9 if es_monitor != "val_loss" else 1e9
    best_epoch = start_epoch
    best_weights = None
    best_edge_th, best_node_th = 0.50, 0.50
    best_val_metrics: Dict[str, Any] = {}
    patience_left = es_patience
    stopped_early = False
    stopped_by_user = False
    last_epoch_done = start_epoch - 1

    # Register initial running checkpoint metadata
    for epoch in range(start_epoch, max_epochs + 1):
        if stop_flag_path and os.path.isfile(stop_flag_path):
            stopped_by_user = True
            break

        model.train()
        ep_losses = []
        ep_order = list(range(len(all_train_graphs)))
        random.shuffle(ep_order)

        for gi in ep_order:
            g = all_train_graphs[gi]
            _ensure_memory_size(model, g["N"], device)
            x_np, ea_np = _apply_scalers(g, scalers)
            x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
            y_n_t = torch.tensor(g["y_node"], dtype=torch.int64, device=device)
            nbr_state = _RollingNeighborState(g["N"], k_neighbors, ea_np.shape[1])

            for s_i, e_i in _build_chronological_chunks(g["timestamps"], batch_size):
                ei_c = torch.tensor(np.stack([g["src"][s_i:e_i], g["dst"][s_i:e_i]]), dtype=torch.int64, device=device)
                ea_c = torch.tensor(ea_np[s_i:e_i], dtype=torch.float32, device=device)
                ts_c = torch.tensor(g["timestamps"][s_i:e_i], dtype=torch.float32, device=device)
                ye_c = torch.tensor(g["y_edge"][s_i:e_i], dtype=torch.int64, device=device)
                ni_p, na_p, nt_p, vm_p = nbr_state.get_tensors(device)

                optimizer.zero_grad()
                ln_c, le_c = _forward_prior_state(model, x_t, ei_c, ea_c, ni_p, na_p, nt_p, vm_p, float(g["timestamps"][e_i - 1]))
                ld = criterion(ln_c, y_n_t, le_c, ye_c, model)
                loss = ld["total"]

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Numerical instability detected: non-finite loss ({loss.item()}) at epoch {epoch}.")

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                ep_losses.append(float(loss.item()))

                # Update memory & neighbors AFTER backward on strictly causal chunk
                _update_memory_with_chunk(model, x_t, ei_c, ea_c, ts_c)
                nbr_state.update(g["src"][s_i:e_i], g["dst"][s_i:e_i], g["timestamps"][s_i:e_i], ea_np[s_i:e_i])

        scheduler.step()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        tr_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        last_epoch_done = epoch

        # Validation evaluation
        if val_graphs:
            val_loss = _compute_val_loss(model, val_graphs, scalers, criterion, device, batch_size=batch_size, k_neighbors=k_neighbors)
            ev_v = evaluate_graphs(model, val_graphs, scalers, device, batch_size=batch_size, k_neighbors=k_neighbors, calibrate=True)
            em_v = ev_v["edge_metrics"]
            v_prec = em_v.get("precision") or 0.0
            v_rec = em_v.get("recall") or 0.0
            v_f1 = em_v.get("f1") or 0.0
            v_ap = em_v.get("pr_auc") or 0.0
            cur_monitor = val_loss if es_monitor == "val_loss" else (v_f1 if es_monitor == "f1" else v_ap)
            improved = (cur_monitor < best_monitor_val) if es_monitor == "val_loss" else (cur_monitor > best_monitor_val)
            if improved:
                best_monitor_val = cur_monitor
                best_epoch = epoch
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_edge_th = ev_v["edge_threshold"]
                best_node_th = ev_v["node_threshold"]
                best_val_metrics = em_v
                patience_left = es_patience
            else:
                patience_left -= 1
        else:
            val_loss, v_prec, v_rec, v_f1, v_ap = 0.0, 0.0, 0.0, 0.0, 0.0
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_precision"].append(v_prec)
        history["val_recall"].append(v_rec)
        history["val_f1"].append(v_f1)
        history["val_pr_auc"].append(v_ap)
        history["lr"].append(cur_lr)

        if progress_cb:
            progress_cb({
                "epoch": epoch,
                "max_epochs": max_epochs,
                "train_loss": tr_loss,
                "val_loss": val_loss,
                "val_precision": v_prec,
                "val_recall": v_rec,
                "val_f1": v_f1,
                "val_pr_auc": v_ap,
                "lr": cur_lr,
                "best_epoch": best_epoch,
                "patience_left": patience_left,
                "elapsed_seconds": round(time.time() - t0, 2),
                "history": history,
            })

        # Periodic resumable checkpoint saving
        if epoch % max(ckpt_freq, 1) == 0:
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "last_epoch": epoch,
                "best_epoch": best_epoch,
                "rng_torch": torch.get_rng_state(),
                "rng_numpy": np.random.get_state(),
                "rng_python": random.getstate(),
                "arch": arch,
                "scalers": scalers,
                "node_feat_dim": node_dim,
                "edge_feat_dim": edge_dim,
                "calibrated_threshold": best_edge_th,
                "calibrated_node_threshold": best_node_th,
                "config": config,
            }, ckpt_out_path)

        if es_enabled and val_graphs and patience_left <= 0:
            stopped_early = True
            break

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    # Final validation evaluation & catastrophic forgetting check
    final_edge_m: Dict[str, Any] = {}
    final_node_m: Dict[str, Any] = {}
    forgetting_report: Dict[str, Any] = {}
    if val_graphs:
        ev_final = evaluate_graphs(model, val_graphs, scalers, device, batch_size=batch_size, k_neighbors=k_neighbors, edge_threshold=best_edge_th, node_threshold=best_node_th, calibrate=False)
        final_edge_m = ev_final["edge_metrics"]
        final_node_m = ev_final["node_metrics"]
        if pre_update_val is not None:
            p_ap = pre_update_val["edge_metrics"].get("pr_auc")
            n_ap = final_edge_m.get("pr_auc")
            p_f1 = pre_update_val["edge_metrics"].get("f1")
            n_f1 = final_edge_m.get("f1")
            forgetting_report = {
                "base_model_id": base_model_id,
                "prev_val_pr_auc": p_ap,
                "new_val_pr_auc": n_ap,
                "delta_pr_auc": (n_ap - p_ap) if (p_ap is not None and n_ap is not None) else None,
                "prev_val_f1": p_f1,
                "new_val_f1": n_f1,
                "delta_f1": (n_f1 - p_f1) if (p_f1 is not None and n_f1 is not None) else None,
            }

    # Save final immutable versioned checkpoint (includes optimizer/scheduler/RNG for future resume!)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "last_epoch": last_epoch_done,
        "best_epoch": best_epoch,
        "rng_torch": torch.get_rng_state(),
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
        "arch": arch,
        "scalers": scalers,
        "node_feat_dim": node_dim,
        "edge_feat_dim": edge_dim,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "calibrated_threshold": best_edge_th,
        "calibrated_node_threshold": best_node_th,
        "config": config,
        "history": history,
        "forgetting_report": forgetting_report,
        "note_on_memory_resume": "NodeMemory GRU state is reset per independent graph on replay by design; weights, optimizer, scheduler, epoch, and RNG states are restored exactly.",
    }, ckpt_out_path)

    dur = round(time.time() - t0, 2)
    final_status = "stopped" if stopped_by_user else ("completed_early_stop" if stopped_early else "completed")
    all_linked_train = sorted(set(train_ids + replay_meta.get("source_datasets", [])))
    if mode in ("incremental", "incremental_replay") and base_model_id:
        b_rec = get_model(base_model_id)
        if b_rec:
            all_linked_train = sorted(set(all_linked_train + (b_rec.get("train_datasets") or [])))

    register_model({
        "model_id": model_id,
        "version": version,
        "base_model_id": base_model_id,
        "training_mode": mode,
        "dataset_collection": collection,
        "train_datasets": all_linked_train,
        "val_datasets": val_ids,
        "config": config,
        "config_hash": _config_hash(config),
        "best_epoch": best_epoch,
        "best_val_metric": final_edge_m.get("pr_auc"),
        "val_metrics": _json_safe(final_edge_m),
        "checkpoint_path": ckpt_out_path,
        "duration_seconds": dur,
        "status": final_status,
        "is_legacy": 0,
        "node_feat_dim": node_dim,
        "edge_feat_dim": edge_dim,
        "arch": arch,
    })

    register_experiment({
        "exp_id": exp_id,
        "model_id": model_id,
        "mode": mode,
        "dataset_collection": collection,
        "dataset_roles": {"train": train_ids, "validation": val_ids, "replay_sources": replay_meta.get("source_datasets", [])},
        "n_train_records": sum(g["E"] for g in new_train_graphs),
        "n_val_records": sum(g["E"] for g in val_graphs),
        "n_test_records": 0,
        "hyperparams": {
            "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
            "max_epochs": max_epochs, "best_epoch": best_epoch, "optimizer": opt_name,
            "seed": seed, "early_stopping": es_cfg, "arch": arch,
            "edge_threshold": best_edge_th, "node_threshold": best_node_th,
        },
        "replay_config": replay_meta,
        "duration_seconds": dur,
        "edge_metrics": _json_safe(final_edge_m),
        "node_metrics": _json_safe(final_node_m),
        "status": final_status,
        "evaluation_target": f"Validation ({', '.join(val_ids)})" if val_ids else "No validation set",
        "is_exploratory": int(is_exploratory),
        "notes": notes or f"History & forgetting: {'delta PR-AUC=' + str(round(forgetting_report.get('delta_pr_auc') or 0.0, 4)) if forgetting_report else 'N/A'} | CycleConservationLoss inactive (horizon > 6h).",
    })

    for dsid in train_ids:
        ds_rec = get_dataset(dsid)
        if ds_rec:
            link_dataset_model(dsid, ds_rec["combined_hash"], model_id, exp_id, "train")
    for dsid in val_ids:
        ds_rec = get_dataset(dsid)
        if ds_rec:
            link_dataset_model(dsid, ds_rec["combined_hash"], model_id, exp_id, "validation")

    return _json_safe({
        "exp_id": exp_id,
        "model_id": model_id,
        "version": version,
        "mode": mode,
        "status": final_status,
        "best_epoch": best_epoch,
        "last_epoch": last_epoch_done,
        "duration_seconds": dur,
        "checkpoint_path": ckpt_out_path,
        "edge_metrics": final_edge_m,
        "node_metrics": final_node_m,
        "replay_meta": replay_meta,
        "forgetting_report": forgetting_report,
        "history": history,
    })

