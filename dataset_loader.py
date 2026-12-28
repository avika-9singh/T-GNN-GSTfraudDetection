"""
dataset_loader.py — Multi-dataset discovery, schema verification, normalization,
and leakage-free temporal graph construction for Tax Pulse (Datasets 1–6 only).

Strictly reads ONLY `data set 6/dataset_01` through `dataset_06` without modifying,
moving, or duplicating any original CSV files.
"""

import json
import os
from typing import Dict, List, Optional, Tuple, Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import (
    ALLOWED_DATASET_IDS,
    DATA_ROOT,
    DATASET_DISPLAY_NAMES,
    DEFAULT_MODEL_CFG,
    EDGE_BINARY_COLS,
    EXPECTED_COMPANY_COLUMNS,
    EXPECTED_INVOICE_COLUMNS,
    NODE_FEATURE_COLS,
    EDGE_NUMERIC_COLS,
)


def _find_csv_file(folder: str, candidates: List[str]) -> Optional[str]:
    """Locate a CSV file inside a dataset folder matching any candidate name."""
    for name in candidates:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def discover_datasets(data_root: str = DATA_ROOT) -> List[str]:
    """
    Dynamically discover ALL compatible dataset subfolders inside `data set 6`
    (Dataset 1..18 and ANY future dataset folders — NO hardcoded 6-dataset limit!).
    """
    import re
    if not os.path.isdir(data_root):
        return []
    found = []
    for ds_id in os.listdir(data_root):
        ds_dir = os.path.join(data_root, ds_id)
        if not os.path.isdir(ds_dir):
            continue
        comp_path = _find_csv_file(ds_dir, ["companies.csv", "gst_companies.csv"])
        inv_path = _find_csv_file(ds_dir, ["invoices.csv", "gst_invoices.csv"])
        if comp_path and inv_path:
            found.append(ds_id)

    def _sort_key(name: str):
        m = re.match(r"^dataset_(\d+)$", name)
        return (0, int(m.group(1)), name) if m else (1, 0, name)

    return sorted(found, key=_sort_key)


def load_summary_csv(data_root: str = DATA_ROOT) -> pd.DataFrame:
    """Load data set 6/summary.csv if present."""
    summary_path = os.path.join(data_root, "summary.csv")
    if os.path.isfile(summary_path):
        return pd.read_csv(summary_path)
    return pd.DataFrame()


def load_raw_dataset(dataset_id: str, data_root: str = DATA_ROOT) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Read a single dataset's raw CSVs and metadata.json strictly read-only.
    Portable across Linux and Windows — handles stale Windows paths or prefixed IDs.
    """
    from pathlib import Path
    from config import BENCHMARK_V2_ROOT, CUSTOM_DATASETS_DIR, extract_folder_name, format_dataset_display

    clean_id = extract_folder_name(dataset_id)
    candidates = [
        Path(data_root) / clean_id,
        Path(CUSTOM_DATASETS_DIR) / clean_id,
        Path(BENCHMARK_V2_ROOT) / clean_id,
    ]
    ds_dir = None
    for cand in candidates:
        if cand.is_dir():
            ds_dir = str(cand)
            break
    if ds_dir is None:
        raise FileNotFoundError(
            f"Dataset folder '{clean_id}' not found in data set 6, custom_datasets, or gst_benchmark_v2."
        )

    comp_path = _find_csv_file(ds_dir, ["companies.csv", "gst_companies.csv"])
    inv_path = _find_csv_file(ds_dir, ["invoices.csv", "gst_invoices.csv"])

    if not comp_path or not inv_path:
        raise FileNotFoundError(
            f"Missing companies.csv or invoices.csv inside '{clean_id}'."
        )

    df_comp = pd.read_csv(comp_path)
    df_inv = pd.read_csv(inv_path)

    meta_path = os.path.join(ds_dir, "metadata.json")
    metadata: Dict[str, Any] = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as e:
            metadata = {"read_error": str(e)}

    metadata["folder_name"] = clean_id
    metadata["display_name"] = format_dataset_display(clean_id)
    metadata["companies_file"] = os.path.basename(comp_path)
    metadata["invoices_file"] = os.path.basename(inv_path)
    return df_comp, df_inv, metadata


def validate_schema(dataset_id: str, data_root: str = DATA_ROOT) -> Dict[str, Any]:
    """
    Inspect a single dataset's schema, missing values, duplicates, types,
    GSTIN integrity, timestamp formatting, and discrepancies vs legacy code expectations.
    """
    df_comp, df_inv, meta = load_raw_dataset(dataset_id, data_root)

    comp_cols = list(df_comp.columns)
    inv_cols = list(df_inv.columns)

    missing_comp_cols = [c for c in EXPECTED_COMPANY_COLUMNS if c not in comp_cols]
    extra_comp_cols = [c for c in comp_cols if c not in EXPECTED_COMPANY_COLUMNS]
    missing_inv_cols = [c for c in EXPECTED_INVOICE_COLUMNS if c not in inv_cols]
    extra_inv_cols = [c for c in inv_cols if c not in EXPECTED_INVOICE_COLUMNS]

    comp_nulls = int(df_comp.isnull().sum().sum())
    inv_nulls = int(df_inv.isnull().sum().sum())
    comp_dups = int(df_comp["gstin"].duplicated().sum()) if "gstin" in df_comp.columns else -1
    inv_dups = int(df_inv["invoice_no"].duplicated().sum()) if "invoice_no" in df_inv.columns else -1

    comp_gstins = set(df_comp["gstin"].astype(str)) if "gstin" in df_comp.columns else set()
    inv_gstins = (
        (set(df_inv["seller_gstin"].astype(str)) | set(df_inv["buyer_gstin"].astype(str)))
        if {"seller_gstin", "buyer_gstin"}.issubset(df_inv.columns)
        else set()
    )
    orphan_gstins = len(inv_gstins - comp_gstins)
    self_loops = (
        int((df_inv["seller_gstin"] == df_inv["buyer_gstin"]).sum())
        if {"seller_gstin", "buyer_gstin"}.issubset(df_inv.columns)
        else 0
    )

    dt = pd.to_datetime(df_inv["timestamp"], errors="coerce") if "timestamp" in df_inv.columns else pd.Series(dtype="datetime64[ns]")
    rd = pd.to_datetime(df_comp["registration_date"], dayfirst=True, errors="coerce") if "registration_date" in df_comp.columns else pd.Series(dtype="datetime64[ns]")

    differences = []
    if meta.get("companies_file") != "gst_companies.csv" or meta.get("invoices_file") != "gst_invoices.csv":
        differences.append("Filenames are companies.csv / invoices.csv (legacy code expected gst_companies.csv / gst_invoices.csv)")
    if missing_comp_cols:
        differences.append(f"Missing company cols: {missing_comp_cols}")
    if extra_comp_cols:
        differences.append(f"Extra company cols: {extra_comp_cols}")
    if missing_inv_cols:
        differences.append(f"Missing invoice cols: {missing_inv_cols}")
    if extra_inv_cols:
        differences.append(f"Extra invoice cols: {extra_inv_cols}")
    if meta.get("dataset") and meta.get("dataset") != dataset_id:
        differences.append(f"metadata.json label mismatch: internal 'dataset'='{meta.get('dataset')}' in folder '{dataset_id}'")
    if "fraud_category" in df_inv.columns:
        circ_vals = sorted(
            df_inv.loc[df_inv["fraud_category"].astype(str).str.startswith("Circular", na=False), "fraud_category"]
            .astype(str).unique().tolist()
        )
        if circ_vals == ["Circular_Trading"]:
            differences.append("fraud_category uses 'Circular_Trading' (no numeric cycle suffix expected by legacy regex)")

    gst_mismatch_count = 0
    if {"taxable_amount", "gst_rate", "gst_amount"}.issubset(df_inv.columns):
        diff = (df_inv["gst_amount"] - df_inv["taxable_amount"] * df_inv["gst_rate"]).abs()
        gst_mismatch_count = int((diff > 0.05).sum())

    if missing_comp_cols or missing_inv_cols:
        compatibility = "Incompatible (missing required columns)"
    elif differences:
        compatibility = "Compatible via normalization layer"
    else:
        compatibility = "Fully Compatible"

    fraud_count = int(df_inv["is_fraud"].sum()) if "is_fraud" in df_inv.columns else 0
    shell_count = int(df_comp["is_shell"].sum()) if "is_shell" in df_comp.columns else 0

    return {
        "dataset_id": dataset_id,
        "display_name": DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id),
        "companies_file": meta.get("companies_file", ""),
        "invoices_file": meta.get("invoices_file", ""),
        "company_rows": int(len(df_comp)),
        "invoice_rows": int(len(df_inv)),
        "company_columns": comp_cols,
        "invoice_columns": inv_cols,
        "company_dtypes": {k: str(v) for k, v in df_comp.dtypes.items()},
        "invoice_dtypes": {k: str(v) for k, v in df_inv.dtypes.items()},
        "company_nulls": comp_nulls,
        "invoice_nulls": inv_nulls,
        "company_dup_gstin": comp_dups,
        "invoice_dup_no": inv_dups,
        "orphan_gstins": orphan_gstins,
        "self_loops": self_loops,
        "shell_count": shell_count,
        "fraud_count": fraud_count,
        "fraud_rate": float(fraud_count / max(len(df_inv), 1)),
        "invalid_timestamps": int(dt.isna().sum()),
        "invalid_reg_dates": int(rd.isna().sum()),
        "ts_min": str(dt.min()) if len(dt) else "",
        "ts_max": str(dt.max()) if len(dt) else "",
        "reg_date_format": "DD-MM-YYYY",
        "timestamp_format": "YYYY-MM-DD HH:MM:SS",
        "fraud_categories": df_inv["fraud_category"].value_counts().to_dict() if "fraud_category" in df_inv.columns else {},
        "gst_amount_mismatches": gst_mismatch_count,
        "metadata_internal_label": meta.get("dataset", ""),
        "metadata_seed": meta.get("seed", None),
        "differences": differences,
        "compatibility": compatibility,
        "is_compatible": not (missing_comp_cols or missing_inv_cols),
    }


def get_all_schema_reports(data_root: str = DATA_ROOT) -> List[Dict[str, Any]]:
    """Return schema reports for all discovered Datasets 1–6."""
    return [validate_schema(ds_id, data_root) for ds_id in discover_datasets(data_root)]


def normalize_dataset_frames(
    df_comp: pd.DataFrame,
    df_inv: pd.DataFrame,
    dataset_id: str,
    namespace_ids: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Common preprocessing/normalization layer.
    Does NOT modify source CSVs. Keeps raw GSTIN & invoice_no columns intact while
    optionally attaching isolated graph keys (`entity_key`, `invoice_key`, `source_dataset`).
    """
    comp = df_comp.copy()
    inv = df_inv.copy()

    # Ensure string identifiers
    comp["gstin"] = comp["gstin"].astype(str).str.strip()
    inv["invoice_no"] = inv["invoice_no"].astype(str).str.strip()
    inv["seller_gstin"] = inv["seller_gstin"].astype(str).str.strip()
    inv["buyer_gstin"] = inv["buyer_gstin"].astype(str).str.strip()

    # Parse dates safely without altering raw columns
    comp["reg_dt"] = pd.to_datetime(comp["registration_date"], dayfirst=True, errors="coerce")
    inv["dt"] = pd.to_datetime(inv["timestamp"], errors="coerce")

    # Numeric coercion for safety
    for col in NODE_FEATURE_COLS:
        comp[col] = pd.to_numeric(comp[col], errors="coerce").fillna(0.0)
    comp["is_shell"] = pd.to_numeric(comp["is_shell"], errors="coerce").fillna(0).astype(int)

    for col in ["taxable_amount", "gst_rate", "gst_amount", "total_amount"]:
        if col in inv.columns:
            inv[col] = pd.to_numeric(inv[col], errors="coerce").fillna(0.0)
    inv["has_eway_bill"] = pd.to_numeric(inv["has_eway_bill"], errors="coerce").fillna(0).astype(int)
    inv["is_fraud"] = pd.to_numeric(inv["is_fraud"], errors="coerce").fillna(0).astype(int)
    inv["fraud_category"] = inv["fraud_category"].fillna("Normal").astype(str)

    # Derived diagnostic fields (computed strictly from observed invoice values; ZERO label leakage)
    inv["expected_gst_amount"] = (inv["taxable_amount"] * inv["gst_rate"]).round(2)
    inv["gst_discrepancy"] = (inv["gst_amount"] - inv["expected_gst_amount"]).abs().round(2)
    inv["gst_mismatch_log"] = np.log1p(inv["gst_discrepancy"].clip(lower=0.0))
    inv["gst_mismatch_ratio"] = inv["gst_discrepancy"] / inv["taxable_amount"].clip(lower=1.0)

    # Dataset identity & collision-proof namespacing
    comp["source_dataset"] = dataset_id
    inv["source_dataset"] = dataset_id

    if namespace_ids:
        comp["entity_key"] = dataset_id + "::" + comp["gstin"]
        inv["invoice_key"] = dataset_id + "::" + inv["invoice_no"]
        inv["seller_key"] = dataset_id + "::" + inv["seller_gstin"]
        inv["buyer_key"] = dataset_id + "::" + inv["buyer_gstin"]
    else:
        comp["entity_key"] = comp["gstin"]
        inv["invoice_key"] = inv["invoice_no"]
        inv["seller_key"] = inv["seller_gstin"]
        inv["buyer_key"] = inv["buyer_gstin"]

    return comp, inv


def _assign_cycle_ids_for_training(df_inv_train: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Group TRAINING-ONLY Circular_Trading edges into weakly-connected components so
    CycleConservationLoss receives valid integer cycle_ids even when `fraud_category`
    is literally 'Circular_Trading' (without trailing numeric IDs).
    Never accesses validation or test rows.
    """
    circ_mask = df_inv_train["fraud_category"].astype(str).str.startswith("Circular", na=False)
    df_circ = df_inv_train[circ_mask]
    if df_circ.empty:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.int64),
        )

    G = nx.Graph()
    for _, row in df_circ.iterrows():
        G.add_edge(row["seller_key"], row["buyer_key"])

    comp_map: Dict[str, int] = {}
    for cid, nodes in enumerate(nx.connected_components(G), start=1):
        for n in nodes:
            comp_map[n] = cid

    local_idx = df_circ["local_tr_pos"].values.astype(np.int64)
    amounts = df_circ["taxable_amount"].values.astype(np.float32)
    ts = df_circ["epoch"].values.astype(np.float32)
    cids = df_circ["seller_key"].map(comp_map).fillna(0).values.astype(np.int64)
    return local_idx, amounts, ts, cids


def _build_neighbor_index(
    N: int,
    K: int,
    edge_slice: np.ndarray,
    src_arr: np.ndarray,
    dst_arr: np.ndarray,
    ts_arr: np.ndarray,
    edge_attr_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly time-bounded K-most-recent temporal neighbor tensors."""
    D = edge_attr_np.shape[1]
    neigh_idx = np.zeros((N, K), dtype=np.int64)
    neigh_attr = np.zeros((N, K, D), dtype=np.float32)
    neigh_ts = np.zeros((N, K), dtype=np.float32)
    valid = np.zeros((N, K), dtype=bool)

    recent = [[] for _ in range(N)]
    for e in edge_slice:
        s = int(src_arr[e])
        d = int(dst_arr[e])
        t = float(ts_arr[e])
        a = edge_attr_np[e]
        recent[s].append((t, d, a))
        recent[d].append((t, s, a))

    for i in range(N):
        if not recent[i]:
            continue
        entries = sorted(recent[i], key=lambda x: -x[0])[:K]
        for k_idx, (t, j, a) in enumerate(entries):
            neigh_idx[i, k_idx] = j
            neigh_attr[i, k_idx] = a
            neigh_ts[i, k_idx] = t
            valid[i, k_idx] = True

    return neigh_idx, neigh_attr, neigh_ts, valid


def build_graph_data(
    dataset_id: str,
    data_root: str = DATA_ROOT,
    split_protocol: str = "defensible_chronological",
    seed: int = 42,
    k_neighbors: int = 10,
) -> Dict[str, Any]:
    """
    Build a leakage-free temporal graph dictionary for EITHER:
      - Mode A: Individual dataset (`dataset_01` .. `dataset_06`)
      - Mode B: Combined multi-dataset (`combined`) with isolated entity/invoice
                namespaces and per-dataset chronological splitting.
    """
    if dataset_id == "combined":
        ds_list = discover_datasets(data_root)
        if not ds_list:
            raise FileNotFoundError(f"No datasets found in '{data_root}'.")
        namespace_ids = True
    else:
        ds_list = [dataset_id]
        namespace_ids = False

    comp_parts = []
    inv_parts = []
    split_edge_tr_keys = set()
    split_edge_va_keys = set()
    split_edge_te_keys = set()

    for ds in ds_list:
        raw_c, raw_i, _ = load_raw_dataset(ds, data_root)
        norm_c, norm_i = normalize_dataset_frames(raw_c, raw_i, ds, namespace_ids=namespace_ids)
        norm_i = norm_i.sort_values("dt").reset_index(drop=True)

        E_ds = len(norm_i)
        if split_protocol == "defensible_chronological":
            c_tr = int(0.65 * E_ds)
            c_va = int(0.80 * E_ds)
        else:
            c_tr = int(0.70 * E_ds)
            c_va = int(0.85 * E_ds)

        norm_i["split"] = "test"
        norm_i.loc[: c_tr - 1, "split"] = "train"
        norm_i.loc[c_tr : c_va - 1, "split"] = "val"

        split_edge_tr_keys.update(norm_i.loc[norm_i["split"] == "train", "invoice_key"])
        split_edge_va_keys.update(norm_i.loc[norm_i["split"] == "val", "invoice_key"])
        split_edge_te_keys.update(norm_i.loc[norm_i["split"] == "test", "invoice_key"])

        comp_parts.append(norm_c)
        inv_parts.append(norm_i)

    df_comp = pd.concat(comp_parts, ignore_index=True)
    df_inv = pd.concat(inv_parts, ignore_index=True)
    # Sort globally by timestamp for temporal message passing order
    df_inv = df_inv.sort_values(["dt", "source_dataset", "invoice_no"]).reset_index(drop=True)

    # Entity mapping using collision-proof entity_key
    all_keys = pd.Index(
        pd.concat([df_comp["entity_key"], df_inv["seller_key"], df_inv["buyer_key"]], ignore_index=True).unique()
    )
    key2id = {k: i for i, k in enumerate(all_keys)}
    N = len(key2id)

    df_comp["node_id"] = df_comp["entity_key"].map(key2id).astype(int)
    df_inv["src_id"] = df_inv["seller_key"].map(key2id).astype(int)
    df_inv["dst_id"] = df_inv["buyer_key"].map(key2id).astype(int)

    t0 = df_inv["dt"].min()
    df_inv["epoch"] = (df_inv["dt"] - t0).dt.total_seconds().astype(np.float32)

    idx_train = np.where(df_inv["split"].values == "train")[0]
    idx_val = np.where(df_inv["split"].values == "val")[0]
    idx_test = np.where(df_inv["split"].values == "test")[0]

    # Leakage-free edge feature scaling (fit ONLY on training split)
    scaler_edge = StandardScaler()
    scaler_edge.fit(df_inv.iloc[idx_train][EDGE_NUMERIC_COLS].values.astype(float))
    edge_feats_norm = scaler_edge.transform(df_inv[EDGE_NUMERIC_COLS].values.astype(float))
    edge_attr_np = np.column_stack([
        edge_feats_norm,
        df_inv[EDGE_BINARY_COLS].values.astype(np.float32),
    ]).astype(np.float32)

    y_edge_np = df_inv["is_fraud"].values.astype(np.int64)

    # Entity-aware stratified node split (per dataset for combined mode)
    rng = np.random.RandomState(seed)
    tr_nodes, va_nodes, te_nodes = [], [], []
    for ds in ds_list:
        sub = df_comp[df_comp["source_dataset"] == ds]
        shells = sub[sub["is_shell"] == 1]["node_id"].values.copy()
        legits = sub[sub["is_shell"] == 0]["node_id"].values.copy()
        rng.shuffle(shells)
        rng.shuffle(legits)
        ns_tr, ns_va = int(0.70 * len(shells)), int(0.15 * len(shells))
        nl_tr, nl_va = int(0.70 * len(legits)), int(0.15 * len(legits))
        tr_nodes.extend(shells[:ns_tr])
        tr_nodes.extend(legits[:nl_tr])
        va_nodes.extend(shells[ns_tr : ns_tr + ns_va])
        va_nodes.extend(legits[nl_tr : nl_tr + nl_va])
        te_nodes.extend(shells[ns_tr + ns_va :])
        te_nodes.extend(legits[nl_tr + nl_va :])

    node_idx_train = np.array(tr_nodes, dtype=np.int64)
    node_idx_val = np.array(va_nodes, dtype=np.int64)
    node_idx_test = np.array(te_nodes, dtype=np.int64)

    mask_node_train = np.zeros(N, dtype=bool)
    mask_node_val = np.zeros(N, dtype=bool)
    mask_node_test = np.zeros(N, dtype=bool)
    mask_node_train[node_idx_train] = True
    mask_node_val[node_idx_val] = True
    mask_node_test[node_idx_test] = True

    df_comp["node_split"] = "test"
    df_comp.loc[df_comp["node_id"].isin(node_idx_train), "node_split"] = "train"
    df_comp.loc[df_comp["node_id"].isin(node_idx_val), "node_split"] = "val"

    # Leakage-free node feature scaling (fit ONLY on training nodes)
    scaler_node = StandardScaler()
    train_comp_rows = df_comp[df_comp["node_id"].isin(node_idx_train)]
    scaler_node.fit(train_comp_rows[NODE_FEATURE_COLS].values.astype(float))
    node_vals = scaler_node.transform(df_comp[NODE_FEATURE_COLS].values.astype(float))

    x_node_np = np.zeros((N, len(NODE_FEATURE_COLS)), dtype=np.float32)
    y_node_np = np.zeros(N, dtype=np.int64)
    node_ids_arr = df_comp["node_id"].values
    x_node_np[node_ids_arr] = node_vals.astype(np.float32)
    y_node_np[node_ids_arr] = df_comp["is_shell"].values.astype(np.int64)

    # Strictly time-bounded neighbor indices
    src_arr = df_inv["src_id"].values
    dst_arr = df_inv["dst_id"].values
    ts_arr = df_inv["epoch"].values

    ni_train, na_train, nt_train, vm_train = _build_neighbor_index(
        N, k_neighbors, idx_train, src_arr, dst_arr, ts_arr, edge_attr_np
    )
    ni_val, na_val, nt_val, vm_val = _build_neighbor_index(
        N, k_neighbors, np.concatenate([idx_train, idx_val]), src_arr, dst_arr, ts_arr, edge_attr_np
    )
    ni_test, na_test, nt_test, vm_test = _build_neighbor_index(
        N, k_neighbors, np.concatenate([idx_train, idx_val, idx_test]), src_arr, dst_arr, ts_arr, edge_attr_np
    )

    # Training-only circular cycle grouping for CycleConservationLoss
    df_inv_tr = df_inv.iloc[idx_train].copy()
    df_inv_tr["local_tr_pos"] = np.arange(len(idx_train), dtype=np.int64)
    cycle_local_idx_tr, cycle_amounts_tr, cycle_ts_tr, cycle_ids_tr = _assign_cycle_ids_for_training(df_inv_tr)

    # Dynamic class imbalance weights computed strictly from training split
    n_neg_edge_tr = int((y_edge_np[idx_train] == 0).sum())
    n_pos_edge_tr = int((y_edge_np[idx_train] == 1).sum())
    pos_weight_edge = float(n_neg_edge_tr / max(n_pos_edge_tr, 1))

    n_neg_node_tr = int((y_node_np[node_idx_train] == 0).sum())
    n_pos_node_tr = int((y_node_np[node_idx_train] == 1).sum())
    pos_weight_node = float(n_neg_node_tr / max(n_pos_node_tr, 1))

    return {
        "dataset_id": dataset_id,
        "display_name": DATASET_DISPLAY_NAMES.get(dataset_id, dataset_id),
        "source_datasets": ds_list,
        "namespace_ids": namespace_ids,
        "N": N,
        "E": len(df_inv),
        "x_node": x_node_np,
        "y_node": y_node_np,
        "edge_index": np.stack([src_arr, dst_arr], axis=0).astype(np.int64),
        "edge_attr": edge_attr_np,
        "timestamps": ts_arr.astype(np.float32),
        "y_edge": y_edge_np,
        "df_inv": df_inv,
        "df_comp": df_comp,
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "mask_node_train": mask_node_train,
        "mask_node_val": mask_node_val,
        "mask_node_test": mask_node_test,
        "ni_train": ni_train, "na_train": na_train, "nt_train": nt_train, "vm_train": vm_train,
        "ni_val": ni_val, "na_val": na_val, "nt_val": nt_val, "vm_val": vm_val,
        "ni_test": ni_test, "na_test": na_test, "nt_test": nt_test, "vm_test": vm_test,
        "cycle_local_idx_tr": cycle_local_idx_tr,
        "cycle_amounts_tr": cycle_amounts_tr,
        "cycle_ts_tr": cycle_ts_tr,
        "cycle_ids_tr": cycle_ids_tr,
        "pos_weight_edge": pos_weight_edge,
        "pos_weight_node": pos_weight_node,
        "node_feat_dim": len(NODE_FEATURE_COLS),
        "edge_feat_dim": edge_attr_np.shape[1],
        "gstin2id": key2id,
        "split_protocol": split_protocol,
    }


def detect_circular_networks(
    df_inv_pred: pd.DataFrame,
    df_comp_pred: pd.DataFrame,
    risk_threshold: float = 0.40,
    max_cycles: int = 60,
    max_len: int = 6,
) -> List[Dict[str, Any]]:
    """
    Discover actual directed trading cycles purely from transaction graph topology
    (NOT from ground-truth labels), focusing on non-trivial SCCs of high-risk edges
    plus a small sample of ordinary cycles so the UI can distinguish suspicious loops
    from ordinary business cycles!
    """
    df = df_inv_pred.copy()
    if "seller_key" not in df.columns:
        df["seller_key"] = df["seller_gstin"].astype(str)
    if "buyer_key" not in df.columns:
        df["buyer_key"] = df["buyer_gstin"].astype(str)
    if "pred_prob" not in df.columns:
        df["pred_prob"] = 0.0

    df["dt"] = pd.to_datetime(df["timestamp"], errors="coerce")

    comp_lookup = {}
    key_col = "entity_key" if "entity_key" in df_comp_pred.columns else "gstin"
    for _, r in df_comp_pred.iterrows():
        comp_lookup[str(r[key_col])] = {
            "gstin": str(r["gstin"]),
            "company_name": str(r.get("company_name", "")),
            "business_type": str(r.get("business_type", "")),
            "capital_lakhs": float(r.get("capital_lakhs", 0.0)),
            "employee_count": int(r.get("employee_count", 0)),
            "compliance_score": float(r.get("compliance_score", 0.0)),
            "shell_prob": float(r.get("shell_prob", 0.0)),
            "is_shell": int(r.get("is_shell", 0)),
        }

    # Build directed multigraph lookup for edges
    edge_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for _, r in df.iterrows():
        u, v = str(r["seller_key"]), str(r["buyer_key"])
        edge_map.setdefault((u, v), []).append({
            "invoice_no": str(r["invoice_no"]),
            "seller_gstin": str(r["seller_gstin"]),
            "buyer_gstin": str(r["buyer_gstin"]),
            "seller_key": u,
            "buyer_key": v,
            "timestamp": str(r["timestamp"]),
            "taxable_amount": float(r["taxable_amount"]),
            "gst_amount": float(r.get("gst_amount", 0.0)),
            "total_amount": float(r.get("total_amount", r["taxable_amount"])),
            "has_eway_bill": int(r.get("has_eway_bill", 1)),
            "pred_prob": float(r.get("pred_prob", 0.0)),
            "pred_label": int(r.get("pred_label", 0)),
            "is_fraud": int(r.get("is_fraud", 0)),
            "fraud_category": str(r.get("fraud_category", "Normal")),
            "source_dataset": str(r.get("source_dataset", "")),
            "split": str(r.get("split", "")),
        })

    # Pass 1: Search directed cycles within the candidate suspicious subgraph
    # (cap to top 400 edges by risk so dense/combined graphs remain fast)
    high_df = (
        df[df["pred_prob"] >= max(risk_threshold * 0.75, 0.25)]
        .sort_values("pred_prob", ascending=False)
        .head(400)
    )
    G_high = nx.DiGraph()
    for _, r in high_df.iterrows():
        G_high.add_edge(str(r["seller_key"]), str(r["buyer_key"]))

    discovered_tuples = set()
    raw_cycles: List[Tuple[List[str], str]] = []

    for scc in nx.strongly_connected_components(G_high):
        if len(scc) < 2:
            continue
        sub = G_high.subgraph(scc)
        for cyc in nx.simple_cycles(sub, length_bound=max_len):
            # Canonical rotation to deduplicate
            min_i = int(np.argmin(cyc))
            canon = tuple(cyc[min_i:] + cyc[:min_i])
            if canon not in discovered_tuples:
                discovered_tuples.add(canon)
                raw_cycles.append((list(canon), "model_candidate"))
            if len(raw_cycles) >= max_cycles:
                break
        if len(raw_cycles) >= max_cycles:
            break

    # Pass 2: Also check top-K edges by amount & missing e-Way bill to include ordinary cycles for comparison
    if len(raw_cycles) < 12:
        G_small = nx.DiGraph()
        # Focus on edges between entities appearing in 2-cycles or 3-cycles rapidly (within 14 days)
        for _, r in df.iterrows():
            G_small.add_edge(str(r["seller_key"]), str(r["buyer_key"]))
        # Find fast mutual pairs (length 2) or bounded search with strict budget
        checked = 0
        for u, v in G_small.edges():
            if u < v and G_small.has_edge(v, u):
                canon = (u, v)
                if canon not in discovered_tuples:
                    discovered_tuples.add(canon)
                    raw_cycles.append(([u, v], "ordinary_check"))
                    checked += 1
            if len(raw_cycles) >= max_cycles or checked >= 8:
                break

    networks = []
    for idx, (nodes, source_tag) in enumerate(raw_cycles, start=1):
        cycle_edges = []
        for i in range(len(nodes)):
            u = nodes[i]
            v = nodes[(i + 1) % len(nodes)]
            candidates = edge_map.get((u, v), [])
            if not candidates:
                continue
            # Pick highest-risk edge on this hop
            best_edge = max(candidates, key=lambda e: e["pred_prob"])
            cycle_edges.append(best_edge)

        if len(cycle_edges) < 2:
            continue

        # Sort chronologically
        cycle_edges_sorted = sorted(cycle_edges, key=lambda e: e["timestamp"])
        ts_list = pd.to_datetime([e["timestamp"] for e in cycle_edges_sorted], errors="coerce")
        duration_hours = float((ts_list.max() - ts_list.min()).total_seconds() / 3600.0) if len(ts_list) >= 2 else 0.0

        total_val = float(sum(e["total_amount"] for e in cycle_edges_sorted))
        amounts = np.array([e["taxable_amount"] for e in cycle_edges_sorted], dtype=float)
        val_spread_pct = float((amounts.max() - amounts.min()) / max(amounts.mean(), 1.0) * 100.0)
        missing_ewb = int(sum(1 for e in cycle_edges_sorted if e["has_eway_bill"] == 0))
        mean_risk = float(np.mean([e["pred_prob"] for e in cycle_edges_sorted]))
        max_risk = float(np.max([e["pred_prob"] for e in cycle_edges_sorted]))
        flagged_edges = int(sum(1 for e in cycle_edges_sorted if e["pred_label"] == 1))
        actual_fraud_edges = int(sum(1 for e in cycle_edges_sorted if e["is_fraud"] == 1))
        actual_circ_edges = int(sum(1 for e in cycle_edges_sorted if e["fraud_category"].startswith("Circular")))

        # Context edges (1-hop non-cycle edges touching nodes, capped at 6 for clean UI)
        node_set = set(nodes)
        context_edges = []
        for (u, v), elist in edge_map.items():
            if (u in node_set) ^ (v in node_set):
                context_edges.append(max(elist, key=lambda e: e["pred_prob"]))
            if len(context_edges) >= 6:
                break

        # Do NOT automatically classify every cycle as fraudulent — use model score!
        is_suspicious_network = (mean_risk >= risk_threshold) or (flagged_edges >= max(1, len(cycle_edges_sorted) // 2))
        verdict = "Model-Flagged Suspicious" if is_suspicious_network else "Low-Risk / Ordinary Cycle"

        node_profiles = []
        for nk in nodes:
            prof = dict(comp_lookup.get(nk, {"gstin": nk.split("::")[-1], "company_name": nk}))
            prof["entity_key"] = nk
            node_profiles.append(prof)

        first_name = node_profiles[0].get("company_name") or node_profiles[0]["gstin"][:8]
        second_name = node_profiles[1].get("company_name") or node_profiles[1]["gstin"][:8]
        networks.append({
            "network_id": f"CYC-{idx:03d}",
            "label": f"{first_name}–{second_name} Ring",
            "verdict": verdict,
            "is_suspicious": bool(is_suspicious_network),
            "hops": len(cycle_edges_sorted),
            "entity_count": len(nodes),
            "total_value_inr": round(total_val, 2),
            "mean_risk": round(mean_risk, 4),
            "max_risk": round(max_risk, 4),
            "duration_hours": round(duration_hours, 2),
            "amount_spread_pct": round(val_spread_pct, 2),
            "missing_ewb_count": missing_ewb,
            "flagged_edge_count": flagged_edges,
            "actual_fraud_edge_count": actual_fraud_edges,
            "actual_circular_edge_count": actual_circ_edges,
            "start_time": cycle_edges_sorted[0]["timestamp"],
            "end_time": cycle_edges_sorted[-1]["timestamp"],
            "source_tag": source_tag,
            "source_dataset": cycle_edges_sorted[0].get("source_dataset", ""),
            "nodes": node_profiles,
            "edges": cycle_edges_sorted,
            "context_edges": context_edges,
        })

    # Rank suspicious networks first by mean risk descending
    networks.sort(key=lambda x: (-int(x["is_suspicious"]), -x["mean_risk"], -x["total_value_inr"]))
    # Re-index cleanly after sorting
    for i, net in enumerate(networks, start=1):
        net["network_id"] = f"CYC-{i:03d}"
    return networks

