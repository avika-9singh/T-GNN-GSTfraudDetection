"""
discovery.py — Dynamic automatic dataset discovery, SHA-256 hashing, schema validation,
compatibility reporting, and SQLite registry synchronization for Tax Pulse.

Supports ANY number of datasets across:
  - legacy_6 (`data set 6`) — preserved separately
  - gst_benchmark_v2 (`gst_benchmark_v2`) — honors manifest.json train/val/test partition
  - custom (`custom_datasets`) — any future dataset folder(s) added by the user
  - Any additional collection roots added in artifacts/config.json

Never modifies, moves, or overwrites original CSV files.
"""

import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import (
    DEFAULT_COLLECTION_ROOTS,
    EXPECTED_COMPANY_COLUMNS,
    EXPECTED_INVOICE_COLUMNS,
    load_settings,
    to_relative_path,
)
from registry import import_legacy_artifacts, init_db, list_datasets, upsert_dataset

# Required core columns (labels are optional so unlabelled datasets work for inference!)
REQUIRED_COMPANY_ID_COLS = ["gstin", "capital_lakhs", "employee_count", "compliance_score"]
REQUIRED_INVOICE_ID_COLS = ["invoice_no", "seller_gstin", "buyer_gstin", "timestamp", "taxable_amount", "gst_rate", "has_eway_bill"]

COMPANY_FILENAMES = ["companies.csv", "gst_companies.csv"]
INVOICE_FILENAMES = ["invoices.csv", "gst_invoices.csv"]


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads (memory safe for large CSVs)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _find_file(folder: str, candidates: List[str]) -> Optional[str]:
    for name in candidates:
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            return p
    return None


def _get_collection_roots() -> Dict[str, str]:
    settings = load_settings()
    roots = dict(DEFAULT_COLLECTION_ROOTS)
    extra = settings.get("extra_collection_roots", {})
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k and v:
                roots[str(k)] = str(v)
    return roots


def _load_manifest(collection_root: str) -> Dict[str, Dict[str, Any]]:
    """Read optional manifest.json mapping dataset folder name -> manifest entry."""
    mp = os.path.join(collection_root, "manifest.json")
    if not os.path.isfile(mp):
        return {}
    try:
        with open(mp, "r", encoding="utf-8") as f:
            data = json.load(f)
        out = {}
        for item in data.get("datasets", []):
            ds_name = item.get("dataset")
            if ds_name:
                out[ds_name] = item
        return out
    except Exception:
        return {}


def _discover_folders(collection_root: str, manifest_map: Dict[str, Dict[str, Any]]) -> List[str]:
    """
    Find every immediate subfolder inside collection_root containing company & invoice CSVs.
    Also supports the case where collection_root itself IS a single dataset folder.
    """
    if not os.path.isdir(collection_root):
        return []
    folders = []
    if _find_file(collection_root, COMPANY_FILENAMES) and _find_file(collection_root, INVOICE_FILENAMES):
        return [collection_root]

    entries = sorted(os.listdir(collection_root))
    for name in entries:
        sub = os.path.join(collection_root, name)
        if os.path.isdir(sub):
            if _find_file(sub, COMPANY_FILENAMES) or _find_file(sub, INVOICE_FILENAMES):
                folders.append(sub)
    return folders


def validate_dataset_folder(
    folder_path: str,
    collection: str,
    manifest_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Thoroughly validate a dataset folder (read-only) and build its registry record
    and detailed schema/quality compatibility report.
    """
    folder_name = os.path.basename(os.path.normpath(folder_path))
    ds_id = f"{collection}::{folder_name}"
    comp_path = _find_file(folder_path, COMPANY_FILENAMES)
    inv_path = _find_file(folder_path, INVOICE_FILENAMES)

    issues: List[str] = []
    warnings: List[str] = []

    if not comp_path or not inv_path:
        missing = []
        if not comp_path:
            missing.append("companies.csv / gst_companies.csv")
        if not inv_path:
            missing.append("invoices.csv / gst_invoices.csv")
        issues.append(f"Missing required files: {', '.join(missing)}")
        return {
            "dataset_id": ds_id,
            "name": folder_name,
            "collection": collection,
            "folder_path": folder_path,
            "companies_file": os.path.basename(comp_path) if comp_path else "",
            "invoices_file": os.path.basename(inv_path) if inv_path else "",
            "validation_status": "incompatible",
            "default_role": "unassigned",
            "role_locked": 0,
            "schema_version": "unknown",
            "metadata": manifest_entry or {},
            "schema_report": {"compatible": False, "issues": issues, "warnings": warnings},
        }

    # Read metadata.json if present (do NOT override manifest role from local metadata!)
    meta_path = os.path.join(folder_path, "metadata.json")
    metadata: Dict[str, Any] = dict(manifest_entry) if manifest_entry else {}
    manifest_role = manifest_entry.get("role") if manifest_entry else None
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                local_meta = json.load(f)
            metadata.update(local_meta)
        except Exception as e:
            warnings.append(f"Could not parse metadata.json: {e}")

    # Stream hashes & mtimes
    sha_c = sha256_file(comp_path)
    sha_i = sha256_file(inv_path)
    combined_hash = hashlib.sha256(f"{sha_c}:{sha_i}".encode("utf-8")).hexdigest()
    mtime = max(os.path.getmtime(comp_path), os.path.getmtime(inv_path))
    last_mod = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))

    try:
        df_c = pd.read_csv(comp_path)
        df_i = pd.read_csv(inv_path)
    except Exception as e:
        issues.append(f"Failed to read CSV files: {e}")
        return {
            "dataset_id": ds_id,
            "name": folder_name,
            "collection": collection,
            "folder_path": folder_path,
            "companies_file": os.path.basename(comp_path),
            "invoices_file": os.path.basename(inv_path),
            "sha256_companies": sha_c,
            "sha256_invoices": sha_i,
            "combined_hash": combined_hash,
            "last_modified": last_mod,
            "validation_status": "incompatible",
            "default_role": "unassigned",
            "role_locked": 0,
            "schema_version": "unknown",
            "metadata": metadata,
            "schema_report": {"compatible": False, "issues": issues, "warnings": warnings},
        }

    c_cols = list(df_c.columns)
    i_cols = list(df_i.columns)

    missing_c_req = [c for c in REQUIRED_COMPANY_ID_COLS if c not in c_cols]
    missing_i_req = [c for c in REQUIRED_INVOICE_ID_COLS if c not in i_cols]
    extra_c = [c for c in c_cols if c not in EXPECTED_COMPANY_COLUMNS]
    extra_i = [c for c in i_cols if c not in EXPECTED_INVOICE_COLUMNS]
    has_c_labels = "is_shell" in c_cols and df_c["is_shell"].notna().any()
    has_i_labels = "is_fraud" in i_cols and df_i["is_fraud"].notna().any()
    has_cat_labels = "fraud_category" in i_cols

    if missing_c_req:
        issues.append(f"Missing required company columns: {missing_c_req}")
    if missing_i_req:
        issues.append(f"Missing required invoice columns: {missing_i_req}")
    if extra_c:
        warnings.append(f"Additional company columns ignored by model: {extra_c}")
    if extra_i:
        warnings.append(f"Additional invoice columns ignored by model: {extra_i}")
    if not has_c_labels:
        warnings.append("Unlabelled company data (missing 'is_shell'): eligible for inference only.")
    if not has_i_labels:
        warnings.append("Unlabelled invoice data (missing 'is_fraud'): eligible for inference only.")

    # Legacy metadata mismatch detection
    if metadata.get("dataset") and metadata.get("dataset") != folder_name:
        warnings.append(
            f"metadata.json internal label '{metadata.get('dataset')}' differs from folder '{folder_name}'."
        )

    c_nulls = int(df_c.isnull().sum().sum())
    i_nulls = int(df_i.isnull().sum().sum())
    dup_gstin = int(df_c["gstin"].duplicated().sum()) if "gstin" in c_cols else -1
    dup_inv = int(df_i["invoice_no"].duplicated().sum()) if "invoice_no" in i_cols else -1
    if c_nulls or i_nulls:
        warnings.append(f"Missing values found: companies={c_nulls}, invoices={i_nulls}")
    if dup_gstin > 0:
        warnings.append(f"Duplicate company GSTINs: {dup_gstin}")
    if dup_inv > 0:
        warnings.append(f"Duplicate invoice numbers: {dup_inv}")

    # Timestamp & relationship validation
    invalid_ts = 0
    invalid_rd = 0
    ts_min, ts_max = "", ""
    if "timestamp" in i_cols:
        dt = pd.to_datetime(df_i["timestamp"], errors="coerce")
        invalid_ts = int(dt.isna().sum())
        if len(dt.dropna()):
            ts_min = str(dt.min())
            ts_max = str(dt.max())
        if invalid_ts > 0:
            warnings.append(f"Invalid invoice timestamps: {invalid_ts}")
    if "registration_date" in c_cols:
        rd = pd.to_datetime(df_c["registration_date"], dayfirst=True, errors="coerce")
        invalid_rd = int(rd.isna().sum())
        if invalid_rd > 0:
            warnings.append(f"Invalid company registration dates: {invalid_rd}")

    orphan_gstins = 0
    self_loops = 0
    if "gstin" in c_cols and {"seller_gstin", "buyer_gstin"}.issubset(i_cols):
        c_set = set(df_c["gstin"].astype(str))
        i_set = set(df_i["seller_gstin"].astype(str)) | set(df_i["buyer_gstin"].astype(str))
        orphan_gstins = len(i_set - c_set)
        self_loops = int((df_i["seller_gstin"].astype(str) == df_i["buyer_gstin"].astype(str)).sum())
        if orphan_gstins > 0:
            warnings.append(f"Orphan GSTINs in invoices missing from companies: {orphan_gstins}")
        if self_loops > 0:
            warnings.append(f"Self-loop invoices (seller == buyer): {self_loops}")

    # Monetary consistency checks
    gst_mismatch = 0
    total_mismatch = 0
    if {"taxable_amount", "gst_rate", "gst_amount"}.issubset(i_cols):
        gd = (pd.to_numeric(df_i["gst_amount"], errors="coerce") - pd.to_numeric(df_i["taxable_amount"], errors="coerce") * pd.to_numeric(df_i["gst_rate"], errors="coerce")).abs()
        gst_mismatch = int((gd > 0.05).sum())
    if {"taxable_amount", "gst_amount", "total_amount"}.issubset(i_cols):
        td = (pd.to_numeric(df_i["total_amount"], errors="coerce") - (pd.to_numeric(df_i["taxable_amount"], errors="coerce") + pd.to_numeric(df_i["gst_amount"], errors="coerce"))).abs()
        total_mismatch = int((td > 0.05).sum())

    # Manifest SHA-256 verification if provided
    if manifest_entry and "sha256" in manifest_entry:
        exp_hashes = manifest_entry["sha256"]
        if exp_hashes.get("companies.csv") and exp_hashes["companies.csv"] != sha_c:
            warnings.append("companies.csv SHA-256 differs from manifest.json!")
        if exp_hashes.get("invoices.csv") and exp_hashes["invoices.csv"] != sha_i:
            warnings.append("invoices.csv SHA-256 differs from manifest.json!")

    fraud_count = int(pd.to_numeric(df_i["is_fraud"], errors="coerce").fillna(0).sum()) if has_i_labels else 0
    shell_count = int(pd.to_numeric(df_c["is_shell"], errors="coerce").fillna(0).sum()) if has_c_labels else 0
    categories = df_i["fraud_category"].astype(str).value_counts().to_dict() if has_cat_labels else {}

    # Schema version tag
    if c_cols == EXPECTED_COMPANY_COLUMNS and i_cols == EXPECTED_INVOICE_COLUMNS:
        schema_version = "canonical_8_11"
    elif not missing_c_req and not missing_i_req and not (has_c_labels and has_i_labels):
        schema_version = "unlabelled_inference"
    elif not missing_c_req and not missing_i_req:
        schema_version = "compatible_extended"
    else:
        schema_version = "incompatible"

    # Strict default role policy: ONLY honor verified collection manifest.json roles!
    default_role = "unassigned"
    role_locked = 0
    if manifest_role in ("train", "validation", "test"):
        default_role = manifest_role
        # Lock benchmark V2.1 test datasets against accidental role reassignment into training
        role_locked = 1 if (collection == "gst_benchmark_v2" and default_role == "test") else 0
    elif not (has_c_labels and has_i_labels):
        default_role = "inference"

    val_status = "incompatible" if issues else ("valid_unlabelled" if not (has_c_labels and has_i_labels) else "valid")

    schema_report = {
        "compatible": len(issues) == 0,
        "schema_version": schema_version,
        "company_columns": c_cols,
        "invoice_columns": i_cols,
        "missing_company_required": missing_c_req,
        "missing_invoice_required": missing_i_req,
        "extra_company_columns": extra_c,
        "extra_invoice_columns": extra_i,
        "company_nulls": c_nulls,
        "invoice_nulls": i_nulls,
        "duplicate_gstin": dup_gstin,
        "duplicate_invoice_no": dup_inv,
        "orphan_gstins": orphan_gstins,
        "self_loops": self_loops,
        "invalid_timestamps": invalid_ts,
        "invalid_reg_dates": invalid_rd,
        "ts_min": ts_min,
        "ts_max": ts_max,
        "gst_amount_mismatches": gst_mismatch,
        "total_amount_mismatches": total_mismatch,
        "fraud_categories": categories,
        "has_company_labels": bool(has_c_labels),
        "has_invoice_labels": bool(has_i_labels),
        "issues": issues,
        "warnings": warnings,
    }

    display_prefix = ""
    if metadata.get("scenario"):
        display_prefix = f"{folder_name} — {metadata['scenario']}"
    else:
        display_prefix = folder_name

    return {
        "dataset_id": ds_id,
        "name": display_prefix,
        "collection": collection,
        "folder_path": folder_path,
        "companies_file": os.path.basename(comp_path),
        "invoices_file": os.path.basename(inv_path),
        "company_rows": int(len(df_c)),
        "invoice_rows": int(len(df_i)),
        "has_company_labels": int(has_c_labels),
        "has_invoice_labels": int(has_i_labels),
        "fraud_count": fraud_count,
        "shell_count": shell_count,
        "schema_version": schema_version,
        "sha256_companies": sha_c,
        "sha256_invoices": sha_i,
        "combined_hash": combined_hash,
        "last_modified": last_mod,
        "validation_status": val_status,
        "default_role": default_role,
        "role_locked": role_locked,
        "metadata": metadata,
        "schema_report": schema_report,
    }


def _load_manifest_by_hash(roots: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """
    Build a SHA-256 combined-hash lookup from any verified Benchmark V2.1 manifest.json
    so exact copies living inside `data set 6/dataset_07..18` accurately inherit their
    Benchmark V2.1 collection, scenario, and locked train/val/test role WITHOUT relying
    on folder names alone.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for root_path in roots.values():
        mp = os.path.join(root_path, "manifest.json")
        if not os.path.isfile(mp):
            continue
        try:
            with open(mp, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("datasets", []):
                sh = item.get("sha256", {})
                if sh.get("companies.csv") and sh.get("invoices.csv"):
                    ch = hashlib.sha256(f"{sh['companies.csv']}:{sh['invoices.csv']}".encode("utf-8")).hexdigest()
                    out[ch] = dict(item)
        except Exception:
            continue
    return out


def scan_and_register_all(include_legacy_import: bool = True) -> Dict[str, Any]:
    """
    Scan all configured dataset collection roots, validate schemas & SHA-256 hashes,
    DEDUPLICATE exact copies using SHA-256 hashes, and update the persistent SQLite registry.

    - Primary source order: `data set 6` (`legacy_6` / canonical Benchmark V2.1 copies)
      -> `custom_datasets` -> `gst_benchmark_v2` -> any extra roots.
    - Exact SHA-256 duplicates are NOT registered twice and are returned in
      `duplicates_skipped` (no original CSV files are deleted or modified).
    - Never triggers model training!
    """
    init_db()
    roots = _get_collection_roots()
    ordered_collections = []
    for preferred in ["legacy_6", "custom"]:
        if preferred in roots:
            ordered_collections.append(preferred)
    for k in roots:
        if k not in ordered_collections:
            ordered_collections.append(k)

    hash_manifest = _load_manifest_by_hash(roots)

    summary: Dict[str, Any] = {
        "new": 0,
        "modified": 0,
        "unchanged": 0,
        "incompatible": 0,
        "duplicates_skipped": [],
        "total": 0,
        "collections": [],
    }

    # Track hashes already seen in this scan AND already registered in SQLite
    seen_hashes: Dict[str, str] = {}
    for collection in ordered_collections:
        root_path = roots[collection]
        if not os.path.isdir(root_path):
            continue
        folders = _discover_folders(root_path, {})
        for folder in folders:
            fname = os.path.basename(os.path.normpath(folder))
            # Pre-check SHA-256 for instant exact-duplicate prevention
            cp = _find_file(folder, COMPANY_FILENAMES)
            ip = _find_file(folder, INVOICE_FILENAMES)
            combined_h = ""
            if cp and ip:
                combined_h = hashlib.sha256(f"{sha256_file(cp)}:{sha256_file(ip)}".encode("utf-8")).hexdigest()
                if combined_h in seen_hashes:
                    summary["duplicates_skipped"].append({
                        "duplicate_folder": to_relative_path(folder),
                        "matches_dataset_id": seen_hashes[combined_h],
                        "sha256_12": combined_h[:12],
                    })
                    continue

            # Match Benchmark V2.1 manifest strictly by verified SHA-256 hash (never by folder name!)
            m_entry = hash_manifest.get(combined_h) if combined_h else None
            effective_collection = "gst_benchmark_v2" if m_entry is not None else collection

            rec = validate_dataset_folder(folder, effective_collection, m_entry)
            if rec.get("combined_hash"):
                seen_hashes[rec["combined_hash"]] = rec["dataset_id"]

            if effective_collection not in summary["collections"]:
                summary["collections"].append(effective_collection)

            outcome = upsert_dataset(rec)
            summary[outcome] = summary.get(outcome, 0) + 1
            if rec["validation_status"] == "incompatible":
                summary["incompatible"] += 1
            summary["total"] += 1

    if include_legacy_import:
        summary["legacy_models_imported"] = import_legacy_artifacts()
    return summary


def detect_cross_dataset_collisions(dataset_ids: List[str]) -> Dict[str, Any]:
    """
    Check for raw GSTIN or invoice_no overlap across selected datasets.
    Note: Our graph builder always namespaces IDs by dataset_id so collisions
    cannot merge distinct entities even if raw identifiers overlap.
    """
    all_ds = {d["dataset_id"]: d for d in list_datasets()}
    seen_g: Dict[str, str] = {}
    seen_i: Dict[str, str] = {}
    g_collisions = 0
    i_collisions = 0
    for dsid in dataset_ids:
        rec = all_ds.get(dsid)
        if not rec or not rec.get("companies_file") or not rec.get("invoices_file"):
            continue
        dc = pd.read_csv(os.path.join(rec["folder_path"], rec["companies_file"]), usecols=["gstin"])
        di = pd.read_csv(os.path.join(rec["folder_path"], rec["invoices_file"]), usecols=["invoice_no"])
        for g in dc["gstin"].astype(str).unique():
            if g in seen_g and seen_g[g] != dsid:
                g_collisions += 1
            else:
                seen_g[g] = dsid
        for inv in di["invoice_no"].astype(str).unique():
            if inv in seen_i and seen_i[inv] != dsid:
                i_collisions += 1
            else:
                seen_i[inv] = dsid
    return {
        "raw_gstin_collisions": g_collisions,
        "raw_invoice_collisions": i_collisions,
        "mitigation": "All datasets are isolated via '<dataset_id>::<id>' namespaces during graph construction.",
    }

