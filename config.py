"""
Centralized configuration for Tax Pulse — Multi-Dataset T-GNN Fraud Detection.
Keeps paths, risk thresholds, dataset labels, and visual theme separate from app logic.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, Any, Union

# ── Base Paths (Portable pathlib — Linux & Windows compatible) ────────────────
PROJECT_ROOT_PATH = Path(__file__).resolve().parent
PROJECT_ROOT = str(PROJECT_ROOT_PATH)
DATA_ROOT = str(PROJECT_ROOT_PATH / "data set 6")
ARTIFACTS_DIR = str(PROJECT_ROOT_PATH / "artifacts")
MODELS_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "models")
PREDICTIONS_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "predictions")
METRICS_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "metrics")
REPORTS_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "reports")
LOGS_DIR = str(PROJECT_ROOT_PATH / "logs")
SETTINGS_PATH = str(PROJECT_ROOT_PATH / "artifacts" / "config.json")
REGISTRY_DB_PATH = str(PROJECT_ROOT_PATH / "artifacts" / "registry.db")
CACHE_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "cache")
JOBS_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "jobs")
REPLAY_DIR = str(PROJECT_ROOT_PATH / "artifacts" / "replay")
CONFIGS_DIR = str(PROJECT_ROOT_PATH / "configs")
CUSTOM_DATASETS_DIR = str(PROJECT_ROOT_PATH / "custom_datasets")
BENCHMARK_V2_ROOT = str(PROJECT_ROOT_PATH / "gst_benchmark_v2")
BENCHMARK_V2_AUDIT_DIR = str(PROJECT_ROOT_PATH / "research" / "benchmark_v2" / "audit")
ASSETS_DIR = str(PROJECT_ROOT_PATH / "assets")
LOGO_PATH = str(PROJECT_ROOT_PATH / "assets" / "tax_pulse_logo.png")
FAVICON_PATH = str(PROJECT_ROOT_PATH / "assets" / "tax_pulse_favicon.png")

_KNOWN_TOP_DIRS = (
    "data set 6",
    "gst_benchmark_v2",
    "custom_datasets",
    "artifacts",
    "assets",
    "configs",
    "logs",
    "research",
)


def extract_folder_name(raw_path: Union[str, Path]) -> str:
    """
    Extract the final path component portably on BOTH Linux and Windows —
    even when `raw_path` uses Windows backslashes on a Linux host.
    """
    s = str(raw_path or "").strip().replace("\\", "/").rstrip("/")
    if not s:
        return ""
    return s.split("/")[-1]


def to_relative_path(raw_path: Union[str, Path]) -> str:
    """
    Convert any absolute (Windows or POSIX) or relative path inside this project
    into a clean POSIX relative path (e.g. 'data set 6/dataset_01').
    """
    s = str(raw_path or "").strip()
    if not s:
        return ""
    norm = s.replace("\\", "/")
    # Try standard relative_to current PROJECT_ROOT first
    try:
        rel = Path(s).resolve().relative_to(PROJECT_ROOT_PATH)
        return rel.as_posix()
    except Exception:
        pass
    # Handle foreign OS absolute paths (e.g. Windows path read on Linux)
    for top in _KNOWN_TOP_DIRS:
        marker = f"/{top}/"
        if marker in norm:
            return f"{top}/{norm.split(marker, 1)[1]}".strip("/")
        if norm.endswith(f"/{top}") or norm == top:
            return top
    return norm.lstrip("./")


def resolve_project_path(raw_path: Union[str, Path]) -> Path:
    """
    Resolve a stored relative path OR a stale foreign-OS absolute path
    (e.g. 'C:\\...\\data set 6\\dataset_01' on Linux) against PROJECT_ROOT_PATH.
    """
    s = str(raw_path or "").strip()
    if not s:
        return PROJECT_ROOT_PATH
    p = Path(s)
    if p.exists():
        return p
    rel = to_relative_path(s)
    candidate = PROJECT_ROOT_PATH / Path(*[part for part in rel.split("/") if part and part != "."])
    return candidate

# Configured dataset collection roots (dynamically scanned — NO fixed dataset count!)
DEFAULT_COLLECTION_ROOTS: Dict[str, str] = {
    "legacy_6": DATA_ROOT,
    "gst_benchmark_v2": BENCHMARK_V2_ROOT,
    "custom": CUSTOM_DATASETS_DIR,
}

# Dataset experimental roles
VALID_ROLES = ["unassigned", "train", "validation", "test", "inference"]

# Legacy allow-list preserved solely for backward-compatible legacy scripts
ALLOWED_DATASET_IDS = [
    "dataset_01",
    "dataset_02",
    "dataset_03",
    "dataset_04",
    "dataset_05",
    "dataset_06",
]

# Dynamic display name formatter (supports Dataset 1..18 and ANY future dataset!)
def format_dataset_display(dataset_id: str) -> str:
    import re
    key = str(dataset_id).split("::")[-1]
    if key == "combined":
        return "Combined (Legacy 1–6)"
    m = re.match(r"^dataset_(\d+)$", key)
    if m:
        return f"Dataset {int(m.group(1))}"
    return key.replace("_", " ").title()


# Legacy dictionary kept solely for backward compatibility with older scripts
DATASET_DISPLAY_NAMES = {
    **{f"dataset_{i:02d}": f"Dataset {i}" for i in range(1, 100)},
    "combined": "Combined (Legacy 1–6)",
}

# ── Expected Canonical Schema ─────────────────────────────────────────────────
EXPECTED_COMPANY_COLUMNS = [
    "gstin",
    "company_name",
    "registration_date",
    "capital_lakhs",
    "employee_count",
    "business_type",
    "compliance_score",
    "is_shell",
]

EXPECTED_INVOICE_COLUMNS = [
    "invoice_no",
    "seller_gstin",
    "buyer_gstin",
    "timestamp",
    "taxable_amount",
    "gst_rate",
    "gst_amount",
    "total_amount",
    "has_eway_bill",
    "fraud_category",
    "is_fraud",
]

# Feature columns strictly separated from target columns (is_fraud, fraud_category, is_shell)
NODE_FEATURE_COLS = ["capital_lakhs", "employee_count", "compliance_score"]
# Derived strictly from observed invoice columns (taxable_amount, gst_rate, gst_amount) — zero label leakage.
EDGE_NUMERIC_COLS = ["taxable_amount", "gst_rate", "gst_mismatch_log", "gst_mismatch_ratio"]
EDGE_BINARY_COLS = ["has_eway_bill"]

TARGET_COLUMNS = {"is_fraud", "fraud_category", "is_shell"}

# ── Default T-GNN Hyperparameters (matching existing model_tgnn.py / train_and_evaluate.py) ──
DEFAULT_MODEL_CFG: Dict[str, Any] = {
    "seed": 42,
    "mem_dim": 64,
    "time_dim": 64,
    "msg_dim": 64,
    "n_heads": 4,
    "emb_dim": 64,
    "n_layers": 2,
    "dropout": 0.2,
    "epochs": 40,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "K_neighbors": 10,
    "lambda1": 1.0,
    "lambda2": 1.0,
    "lambda3": 0.5,
    "lambda4": 0.0,
    "split_protocol": "defensible_chronological",
}

# ── Default Risk Classification Thresholds ───────────────────────────────────
DEFAULT_SETTINGS: Dict[str, Any] = {
    "data_root": DATA_ROOT,
    "artifacts_dir": ARTIFACTS_DIR,
    "api_url": "http://localhost:8000/api/v1",
    "neo4j_uri": "bolt://localhost:7687",
    "risk_thresholds": {
        "medium": 0.40,
        "high": 0.70,
        "critical": 0.90,
    },
    "default_epochs": 35,
    "max_graph_nodes": 120,
    "max_cycles": 60,
}

# ── Reference Visual Palette (Tax Pulse) ──────────────────────────────────────
PALETTE = {
    "sidebar_bg": "#0a192f",
    "sidebar_active": "#123456",
    "sidebar_text": "#cbd5e1",
    "page_bg": "#f4f7fb",
    "card_bg": "#ffffff",
    "border": "#e2e8f0",
    "navy": "#0f2942",
    "text_primary": "#0f172a",
    "text_muted": "#64748b",
    "teal": "#0d9488",
    "teal_soft": "#ccfbf1",
    "amber": "#c2410c",
    "amber_soft": "#fef3c7",
    "red": "#dc2626",
    "crimson": "#991b1b",
    "red_soft": "#fee2e2",
    "blue_soft": "#e0f2fe",
}

CATEGORY_COLORS = {
    "Circular_Trading": "#991b1b",
    "Invoice_Inflation": "#0f2942",
    "Pass_Through": "#c2410c",
    "Tax_Mismatch": "#dc2626",
    "Identity_Misuse": "#0d9488",
    "Dormant_Entity_Activity": "#475569",
    "Normal": "#0d9488",
}


def ensure_directories() -> None:
    """Create artifact, cache, job, config, custom dataset, and log directories if missing."""
    for d in [
        ARTIFACTS_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        METRICS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
        CACHE_DIR,
        JOBS_DIR,
        REPLAY_DIR,
        CONFIGS_DIR,
        CUSTOM_DATASETS_DIR,
    ]:
        os.makedirs(d, exist_ok=True)


def load_settings() -> Dict[str, Any]:
    """Load persisted dashboard settings, falling back to defaults."""
    ensure_directories()
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            merged = dict(DEFAULT_SETTINGS)
            merged.update(saved)
            thresholds = dict(DEFAULT_SETTINGS["risk_thresholds"])
            thresholds.update(saved.get("risk_thresholds", {}))
            merged["risk_thresholds"] = thresholds
            return merged
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_SETTINGS))


def save_settings(settings: Dict[str, Any]) -> None:
    """Persist dashboard settings to artifacts/config.json."""
    ensure_directories()
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)

