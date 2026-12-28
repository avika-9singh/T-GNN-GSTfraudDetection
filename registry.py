"""
registry.py — Persistent SQLite registry for Tax Pulse datasets, versioned models,
experiment histories, dataset-model lineage links, and background training jobs.

Never modifies raw datasets, never overwrites previous model checkpoints, and links
every training history entry to both the dataset SHA-256 hash and the model version.
"""

import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

from config import (
    DATASET_DISPLAY_NAMES,
    METRICS_DIR,
    MODELS_DIR,
    REGISTRY_DB_PATH,
    VALID_ROLES,
    ensure_directories,
    resolve_project_path,
    to_relative_path,
)


def _connect() -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(REGISTRY_DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Create registry tables if they do not already exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                collection TEXT NOT NULL,
                folder_path TEXT NOT NULL,
                companies_file TEXT,
                invoices_file TEXT,
                company_rows INTEGER DEFAULT 0,
                invoice_rows INTEGER DEFAULT 0,
                has_company_labels INTEGER DEFAULT 0,
                has_invoice_labels INTEGER DEFAULT 0,
                fraud_count INTEGER DEFAULT 0,
                shell_count INTEGER DEFAULT 0,
                schema_version TEXT DEFAULT 'v1',
                sha256_companies TEXT DEFAULT '',
                sha256_invoices TEXT DEFAULT '',
                combined_hash TEXT DEFAULT '',
                date_added TEXT NOT NULL,
                last_modified TEXT NOT NULL,
                role TEXT DEFAULT 'unassigned',
                role_locked INTEGER DEFAULT 0,
                validation_status TEXT DEFAULT 'pending',
                preprocessing_status TEXT DEFAULT 'not_started',
                status TEXT DEFAULT 'New',
                last_processed TEXT,
                metadata_json TEXT DEFAULT '{}',
                schema_report_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS models (
                model_id TEXT PRIMARY KEY,
                version TEXT NOT NULL,
                base_model_id TEXT,
                training_mode TEXT NOT NULL,
                dataset_collection TEXT NOT NULL,
                train_datasets_json TEXT DEFAULT '[]',
                val_datasets_json TEXT DEFAULT '[]',
                config_json TEXT DEFAULT '{}',
                config_hash TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                best_epoch INTEGER,
                best_val_metric REAL,
                val_metrics_json TEXT DEFAULT '{}',
                checkpoint_path TEXT NOT NULL,
                duration_seconds REAL DEFAULT 0.0,
                status TEXT DEFAULT 'completed',
                is_legacy INTEGER DEFAULT 0,
                node_feat_dim INTEGER DEFAULT 3,
                edge_feat_dim INTEGER DEFAULT 5,
                arch_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS experiments (
                exp_id TEXT PRIMARY KEY,
                model_id TEXT,
                mode TEXT NOT NULL,
                dataset_collection TEXT NOT NULL,
                dataset_roles_json TEXT DEFAULT '{}',
                n_train_records INTEGER DEFAULT 0,
                n_val_records INTEGER DEFAULT 0,
                n_test_records INTEGER DEFAULT 0,
                hyperparams_json TEXT DEFAULT '{}',
                replay_config_json TEXT DEFAULT '{}',
                duration_seconds REAL DEFAULT 0.0,
                edge_metrics_json TEXT DEFAULT '{}',
                node_metrics_json TEXT DEFAULT '{}',
                status TEXT DEFAULT 'completed',
                evaluation_target TEXT DEFAULT '',
                is_exploratory INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS dataset_model_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                model_id TEXT NOT NULL,
                exp_id TEXT,
                role_used TEXT NOT NULL,
                linked_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                exp_id TEXT,
                model_id TEXT,
                pid INTEGER,
                mode TEXT NOT NULL,
                status TEXT NOT NULL,
                current_epoch INTEGER DEFAULT 0,
                max_epochs INTEGER DEFAULT 0,
                current_lr REAL,
                latest_metrics_json TEXT DEFAULT '{}',
                log_path TEXT,
                progress_path TEXT,
                stop_flag_path TEXT,
                config_path TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                error_message TEXT
            );
            """
        )
    migrate_registry_paths()


def migrate_registry_paths() -> int:
    """Normalize any stored Windows/absolute paths in registry.db to portable POSIX relative paths."""
    updated = 0
    with _connect() as conn:
        for ds_id, fp in conn.execute("SELECT dataset_id, folder_path FROM datasets").fetchall():
            rel = to_relative_path(fp)
            if rel and rel != fp:
                conn.execute("UPDATE datasets SET folder_path = ? WHERE dataset_id = ?", (rel, ds_id))
                updated += 1
        for m_id, cp in conn.execute("SELECT model_id, checkpoint_path FROM models").fetchall():
            rel = to_relative_path(cp)
            if rel and rel != cp:
                conn.execute("UPDATE models SET checkpoint_path = ? WHERE model_id = ?", (rel, m_id))
                updated += 1
        for j_id, lp, pp, sp, cp in conn.execute("SELECT job_id, log_path, progress_path, stop_flag_path, config_path FROM jobs").fetchall():
            nlp = to_relative_path(lp) if lp else lp
            npp = to_relative_path(pp) if pp else pp
            nsp = to_relative_path(sp) if sp else sp
            ncp = to_relative_path(cp) if cp else cp
            if (nlp, npp, nsp, ncp) != (lp, pp, sp, cp):
                conn.execute("UPDATE jobs SET log_path=?, progress_path=?, stop_flag_path=?, config_path=? WHERE job_id=?", (nlp, npp, nsp, ncp, j_id))
                updated += 1
    return updated


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    d = dict(row)
    for k in list(d.keys()):
        if k.endswith("_json") and isinstance(d[k], str):
            try:
                d[k[:-5]] = json.loads(d[k])
            except Exception:
                d[k[:-5]] = {}
    for pkey in ("folder_path", "checkpoint_path", "log_path", "progress_path", "stop_flag_path", "config_path"):
        if d.get(pkey):
            d[pkey] = str(resolve_project_path(d[pkey]))
    return d


# ── Dataset Registry Operations ───────────────────────────────────────────────

def upsert_dataset(record: Dict[str, Any]) -> str:
    """
    Insert or update a discovered dataset while preserving user-assigned roles
    and detecting file modifications via SHA-256 hashes.
    Returns one of: 'new', 'modified', 'unchanged'.
    """
    init_db()
    ds_id = record["dataset_id"]
    now = _now()
    with _connect() as conn:
        existing = conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (ds_id,)).fetchone()
        if existing is None:
            role = record.get("default_role", "unassigned")
            if role not in VALID_ROLES:
                role = "unassigned"
            status = _derive_status(role, record["validation_status"], False, False)
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, name, collection, folder_path, companies_file, invoices_file,
                    company_rows, invoice_rows, has_company_labels, has_invoice_labels,
                    fraud_count, shell_count, schema_version,
                    sha256_companies, sha256_invoices, combined_hash,
                    date_added, last_modified, role, role_locked,
                    validation_status, preprocessing_status, status,
                    metadata_json, schema_report_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    ds_id,
                    record["name"],
                    record["collection"],
                    to_relative_path(record["folder_path"]),
                    record.get("companies_file", ""),
                    record.get("invoices_file", ""),
                    int(record.get("company_rows", 0)),
                    int(record.get("invoice_rows", 0)),
                    int(record.get("has_company_labels", 0)),
                    int(record.get("has_invoice_labels", 0)),
                    int(record.get("fraud_count", 0)),
                    int(record.get("shell_count", 0)),
                    record.get("schema_version", "v1"),
                    record.get("sha256_companies", ""),
                    record.get("sha256_invoices", ""),
                    record.get("combined_hash", ""),
                    now,
                    record.get("last_modified", now),
                    role,
                    int(record.get("role_locked", 0)),
                    record.get("validation_status", "valid"),
                    "not_started",
                    status,
                    json.dumps(record.get("metadata", {})),
                    json.dumps(record.get("schema_report", {})),
                ),
            )
            return "new"

        old_hash = existing["combined_hash"] or ""
        new_hash = record.get("combined_hash", "")
        modified = (old_hash != new_hash)
        role = existing["role"]
        link_count = conn.execute(
            "SELECT COUNT(*) FROM dataset_model_links WHERE dataset_id = ? AND role_used = 'train'",
            (ds_id,),
        ).fetchone()[0]
        status = _derive_status(role, record["validation_status"], modified, link_count > 0)
        pre_status = "stale" if modified else existing["preprocessing_status"]

        conn.execute(
            """
            UPDATE datasets SET
                name=?, collection=?, folder_path=?, companies_file=?, invoices_file=?,
                company_rows=?, invoice_rows=?, has_company_labels=?, has_invoice_labels=?,
                fraud_count=?, shell_count=?, schema_version=?,
                sha256_companies=?, sha256_invoices=?, combined_hash=?,
                last_modified=?, validation_status=?, preprocessing_status=?, status=?,
                metadata_json=?, schema_report_json=?
            WHERE dataset_id=?
            """,
            (
                record["name"],
                record["collection"],
                to_relative_path(record["folder_path"]),
                record.get("companies_file", ""),
                record.get("invoices_file", ""),
                int(record.get("company_rows", 0)),
                int(record.get("invoice_rows", 0)),
                int(record.get("has_company_labels", 0)),
                int(record.get("has_invoice_labels", 0)),
                int(record.get("fraud_count", 0)),
                int(record.get("shell_count", 0)),
                record.get("schema_version", "v1"),
                record.get("sha256_companies", ""),
                record.get("sha256_invoices", ""),
                new_hash,
                record.get("last_modified", now),
                record.get("validation_status", "valid"),
                pre_status,
                status,
                json.dumps(record.get("metadata", {})),
                json.dumps(record.get("schema_report", {})),
                ds_id,
            ),
        )
        return "modified" if modified else "unchanged"


def _derive_status(role: str, val_status: str, modified: bool, trained_before: bool) -> str:
    if val_status == "incompatible":
        return "Incompatible"
    if modified:
        return "Modified"
    if role == "test":
        return "Testing only"
    if role == "validation":
        return "Validation only"
    if role == "inference":
        return "Inference only"
    if role == "train":
        return "Previously used for training" if trained_before else "Training-ready"
    return "Unassigned" if val_status != "pending" else "New"


def set_dataset_role(dataset_id: str, new_role: str) -> None:
    """Persist user-assigned experimental role for a dataset."""
    init_db()
    if new_role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{new_role}'. Must be one of {VALID_ROLES}.")
    with _connect() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if row is None:
            raise KeyError(f"Dataset '{dataset_id}' not found in registry.")
        trained_before = conn.execute(
            "SELECT COUNT(*) FROM dataset_model_links WHERE dataset_id = ? AND role_used = 'train'",
            (dataset_id,),
        ).fetchone()[0] > 0
        status = _derive_status(new_role, row["validation_status"], row["status"] == "Modified", trained_before)
        conn.execute(
            "UPDATE datasets SET role = ?, status = ? WHERE dataset_id = ?",
            (new_role, status, dataset_id),
        )


def list_datasets(collection: Optional[str] = None, role: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    query = "SELECT * FROM datasets WHERE 1=1"
    params: List[Any] = []
    if collection:
        query += " AND collection = ?"
        params.append(collection)
    if role:
        query += " AND role = ?"
        params.append(role)
    query += " ORDER BY collection, dataset_id"
    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    results = []
    for r in rows:
        d = _row_to_dict(r)
        with _connect() as conn2:
            links = conn2.execute(
                "SELECT DISTINCT model_id, role_used, dataset_hash, linked_at FROM dataset_model_links WHERE dataset_id = ? ORDER BY linked_at DESC",
                (d["dataset_id"],),
            ).fetchall()
        d["model_links"] = [dict(x) for x in links]
        d["models_used"] = sorted({x["model_id"] for x in links})
        results.append(d)
    return results


def get_dataset(dataset_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
    if row is None:
        return None
    d = _row_to_dict(row)
    with _connect() as conn:
        links = conn.execute(
            "SELECT model_id, exp_id, role_used, dataset_hash, linked_at FROM dataset_model_links WHERE dataset_id = ? ORDER BY linked_at DESC",
            (dataset_id,),
        ).fetchall()
    d["model_links"] = [dict(x) for x in links]
    d["models_used"] = sorted({x["model_id"] for x in links})
    return d


def mark_dataset_preprocessed(dataset_id: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "UPDATE datasets SET preprocessing_status = 'ready', last_processed = ? WHERE dataset_id = ?",
            (_now(), dataset_id),
        )


def list_collections() -> List[str]:
    init_db()
    with _connect() as conn:
        rows = conn.execute("SELECT DISTINCT collection FROM datasets ORDER BY collection").fetchall()
    return [r[0] for r in rows]


# ── Model Registry Operations ─────────────────────────────────────────────────

def next_model_version() -> str:
    init_db()
    with _connect() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
    return f"v{cnt + 1:03d}"


def register_model(record: Dict[str, Any]) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                model_id, version, base_model_id, training_mode, dataset_collection,
                train_datasets_json, val_datasets_json, config_json, config_hash,
                created_at, best_epoch, best_val_metric, val_metrics_json,
                checkpoint_path, duration_seconds, status, is_legacy,
                node_feat_dim, edge_feat_dim, arch_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record["model_id"],
                record.get("version", next_model_version()),
                record.get("base_model_id"),
                record["training_mode"],
                record.get("dataset_collection", "custom"),
                json.dumps(record.get("train_datasets", [])),
                json.dumps(record.get("val_datasets", [])),
                json.dumps(record.get("config", {})),
                record.get("config_hash", ""),
                record.get("created_at", _now()),
                record.get("best_epoch"),
                record.get("best_val_metric"),
                json.dumps(record.get("val_metrics", {})),
                to_relative_path(record["checkpoint_path"]),
                float(record.get("duration_seconds", 0.0)),
                record.get("status", "completed"),
                int(record.get("is_legacy", 0)),
                int(record.get("node_feat_dim", 3)),
                int(record.get("edge_feat_dim", 5)),
                json.dumps(record.get("arch", {})),
            ),
        )


def list_models(include_legacy: bool = True) -> List[Dict[str, Any]]:
    init_db()
    q = "SELECT * FROM models"
    if not include_legacy:
        q += " WHERE is_legacy = 0"
    q += " ORDER BY created_at DESC"
    with _connect() as conn:
        rows = conn.execute(q).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_model(model_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM models WHERE model_id = ?", (model_id,)).fetchone()
    return _row_to_dict(row)


def link_dataset_model(dataset_id: str, dataset_hash: str, model_id: str, exp_id: str, role_used: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO dataset_model_links (dataset_id, dataset_hash, model_id, exp_id, role_used, linked_at)
            VALUES (?,?,?,?,?,?)
            """,
            (dataset_id, dataset_hash, model_id, exp_id, role_used, _now()),
        )
        if role_used == "train":
            row = conn.execute("SELECT role, validation_status FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
            if row and row["role"] == "train":
                conn.execute(
                    "UPDATE datasets SET status = 'Previously used for training', last_processed = ? WHERE dataset_id = ?",
                    (_now(), dataset_id),
                )


# ── Experiment History Operations ─────────────────────────────────────────────

def register_experiment(record: Dict[str, Any]) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO experiments (
                exp_id, model_id, mode, dataset_collection, dataset_roles_json,
                n_train_records, n_val_records, n_test_records,
                hyperparams_json, replay_config_json, duration_seconds,
                edge_metrics_json, node_metrics_json, status,
                evaluation_target, is_exploratory, created_at, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record["exp_id"],
                record.get("model_id"),
                record["mode"],
                record.get("dataset_collection", "custom"),
                json.dumps(record.get("dataset_roles", {})),
                int(record.get("n_train_records", 0)),
                int(record.get("n_val_records", 0)),
                int(record.get("n_test_records", 0)),
                json.dumps(record.get("hyperparams", {})),
                json.dumps(record.get("replay_config", {})),
                float(record.get("duration_seconds", 0.0)),
                json.dumps(record.get("edge_metrics", {})),
                json.dumps(record.get("node_metrics", {})),
                record.get("status", "completed"),
                record.get("evaluation_target", ""),
                int(record.get("is_exploratory", 0)),
                record.get("created_at", _now()),
                record.get("notes", ""),
            ),
        )


def list_experiments(mode: Optional[str] = None, collection: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    q = "SELECT * FROM experiments WHERE 1=1"
    params: List[Any] = []
    if mode:
        q += " AND mode = ?"
        params.append(mode)
    if collection:
        q += " AND dataset_collection = ?"
        params.append(collection)
    q += " ORDER BY created_at DESC"
    with _connect() as conn:
        rows = conn.execute(q, params).fetchall()
    return [_row_to_dict(r) for r in rows]


# ── Background Job Tracking ───────────────────────────────────────────────────

def upsert_job(record: Dict[str, Any]) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO jobs (
                job_id, exp_id, model_id, pid, mode, status,
                current_epoch, max_epochs, current_lr, latest_metrics_json,
                log_path, progress_path, stop_flag_path, config_path,
                started_at, finished_at, error_message
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record["job_id"],
                record.get("exp_id"),
                record.get("model_id"),
                record.get("pid"),
                record["mode"],
                record["status"],
                int(record.get("current_epoch", 0)),
                int(record.get("max_epochs", 0)),
                record.get("current_lr"),
                json.dumps(record.get("latest_metrics", {})),
                record.get("log_path"),
                record.get("progress_path"),
                record.get("stop_flag_path"),
                record.get("config_path"),
                record.get("started_at", _now()),
                record.get("finished_at"),
                record.get("error_message"),
            ),
        )


def update_job_status(
    job_id: str,
    status: str,
    current_epoch: Optional[int] = None,
    current_lr: Optional[float] = None,
    latest_metrics: Optional[Dict[str, Any]] = None,
    error_message: Optional[str] = None,
    finished_at: Optional[str] = None,
) -> None:
    init_db()
    sets = ["status = ?"]
    params: List[Any] = [status]
    if current_epoch is not None:
        sets.append("current_epoch = ?")
        params.append(int(current_epoch))
    if current_lr is not None:
        sets.append("current_lr = ?")
        params.append(float(current_lr))
    if latest_metrics is not None:
        sets.append("latest_metrics_json = ?")
        params.append(json.dumps(latest_metrics))
    if error_message is not None:
        sets.append("error_message = ?")
        params.append(error_message)
    if finished_at is not None:
        sets.append("finished_at = ?")
        params.append(finished_at)
    params.append(job_id)
    with _connect() as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", params)


def list_jobs(limit: int = 25) -> List[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_dict(row)


# ── Legacy Artifact Importer (Idempotent, Read-Only) ──────────────────────────

def import_legacy_artifacts() -> int:
    """
    Register previously trained legacy_6 checkpoints and metrics from artifacts/
    into the SQLite registry WITHOUT modifying any legacy file.
    """
    init_db()
    imported = 0
    for short_id in ["dataset_01", "dataset_02", "dataset_03", "dataset_04", "dataset_05", "dataset_06", "combined"]:
        mp = os.path.join(METRICS_DIR, f"{short_id}_metrics.json")
        cp = os.path.join(MODELS_DIR, f"{short_id}_tgnn.pth")
        if not (os.path.isfile(mp) and os.path.isfile(cp)):
            continue
        model_id = f"legacy_{short_id}"
        exp_id = f"exp_legacy_{short_id}"
        if get_model(model_id) is not None:
            continue
        try:
            with open(mp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        em = data.get("edge_metrics", {})
        nm = data.get("node_metrics", {})
        src_ds = [f"legacy_6::{d}" for d in data.get("source_datasets", [short_id] if short_id != "combined" else [])]

        register_model({
            "model_id": model_id,
            "version": f"legacy-{short_id}",
            "base_model_id": None,
            "training_mode": "fresh",
            "dataset_collection": "legacy_6",
            "train_datasets": src_ds,
            "val_datasets": src_ds,
            "config": {"epochs": data.get("epochs"), "split_protocol": data.get("split_protocol"), "calibrated_threshold": data.get("calibrated_threshold")},
            "config_hash": f"legacy_{short_id}",
            "created_at": data.get("trained_at", _now()),
            "best_epoch": data.get("best_epoch"),
            "best_val_metric": em.get("ap"),
            "val_metrics": em,
            "checkpoint_path": cp,
            "duration_seconds": data.get("elapsed_seconds", 0.0),
            "status": "completed",
            "is_legacy": 1,
            "node_feat_dim": 3,
            "edge_feat_dim": 5,
            "arch": {"mem_dim": 64, "time_dim": 64, "msg_dim": 64, "n_heads": 4, "emb_dim": 64, "n_layers": 2, "dropout": 0.2},
        })
        register_experiment({
            "exp_id": exp_id,
            "model_id": model_id,
            "mode": "fresh",
            "dataset_collection": "legacy_6",
            "dataset_roles": {"train": src_ds, "validation": src_ds, "test": src_ds},
            "n_train_records": int(data.get("train_edges", 0)),
            "n_val_records": int(data.get("val_edges", 0)),
            "n_test_records": int(data.get("test_edges", 0)),
            "hyperparams": {"epochs": data.get("epochs"), "split_protocol": data.get("split_protocol")},
            "replay_config": {},
            "duration_seconds": data.get("elapsed_seconds", 0.0),
            "edge_metrics": em,
            "node_metrics": nm,
            "status": "completed",
            "evaluation_target": DATASET_DISPLAY_NAMES.get(short_id, short_id),
            "is_exploratory": 1,
            "created_at": data.get("trained_at", _now()),
            "notes": "Imported legacy single-collection chronological experiment (preserved read-only).",
        })
        for d_full in src_ds:
            ds_row = get_dataset(d_full)
            d_hash = ds_row["combined_hash"] if ds_row else ""
            link_dataset_model(d_full, d_hash, model_id, exp_id, "train")
        imported += 1
    return imported

