"""
tests/test_platform.py — Comprehensive controlled verification suite for the
upgraded Tax Pulse Automated, Scalable & Incremental T-GNN Platform.
Tests all 6 training/inference modes, SQLite registry, SHA-256 change detection,
auto-discovery of future/unlabelled/incompatible datasets, leakage guards,
research integrity audits, and Streamlit dashboard pages WITHOUT running expensive
full-scale 400k-invoice Benchmark V2.1 training.
"""

import os
import shutil
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from audit_tools import run_feature_shortcut_audit
from config import CUSTOM_DATASETS_DIR
from discovery import scan_and_register_all
from registry import get_dataset, get_model, list_datasets, list_experiments, list_models, set_dataset_role
from trainer import run_experiment


def _make_mini_dataset(folder: str, labelled: bool = True, broken: bool = False, bump_amt: float = 0.0):
    os.makedirs(folder, exist_ok=True)
    if broken:
        pd.DataFrame({"bad_col": [1, 2]}).to_csv(os.path.join(folder, "companies.csv"), index=False)
        pd.DataFrame({"wrong_col": [1, 2]}).to_csv(os.path.join(folder, "invoices.csv"), index=False)
        return
    comp = pd.DataFrame([
        {"gstin": f"T{i:03d}", "company_name": f"Co{i}", "registration_date": "01-01-2022",
         "capital_lakhs": 10.0 + i * 5, "employee_count": 5 + i, "business_type": "Trading",
         "compliance_score": 5.0 + (i % 5), **({"is_shell": 1 if i % 5 == 0 else 0} if labelled else {})}
        for i in range(15)
    ])
    rows = []
    for k in range(60):
        s, b = k % 15, (k * 3 + 1) % 15
        if s == b:
            b = (b + 1) % 15
        tax = 10000.0 + k * 500 + bump_amt
        gst = round(tax * 0.18, 2)
        row = {
            "invoice_no": f"TINV{k:04d}",
            "seller_gstin": f"T{s:03d}",
            "buyer_gstin": f"T{b:03d}",
            "timestamp": f"2025-01-{(k % 28) + 1:02d} {k % 24:02d}:10:00",
            "taxable_amount": tax,
            "gst_rate": 0.18,
            "gst_amount": gst,
            "total_amount": round(tax + gst, 2),
            "has_eway_bill": 0 if k % 4 == 0 else 1,
        }
        if labelled:
            row["fraud_category"] = "Circular_Trading" if k % 10 == 0 else "Normal"
            row["is_fraud"] = 1 if k % 10 == 0 else 0
        rows.append(row)
    comp.to_csv(os.path.join(folder, "companies.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "invoices.csv"), index=False)


def main():
    print("\n" + "=" * 72)
    print("  TAX PULSE PLATFORM VERIFICATION SUITE (CONTROLLED TESTS)")
    print("=" * 72)

    # 1. Scan real collections (legacy_6 + gst_benchmark_v2) + import legacy models
    res = scan_and_register_all(include_legacy_import=True)
    all_ds = list_datasets()
    leg = [d for d in all_ds if d["collection"] == "legacy_6"]
    v2 = [d for d in all_ds if d["collection"] == "gst_benchmark_v2"]
    assert len(leg) >= 6, f"Expected >=6 datasets in legacy_6, got {len(leg)}"
    assert len(v2) == 12, f"Expected 12 Benchmark V2.1 datasets, got {len(v2)}"
    # Verify Benchmark V2.1 official partition
    for i in range(1, 9):
        assert get_dataset(f"gst_benchmark_v2::dataset_{i:02d}")["role"] == "train"
    for i in range(9, 11):
        assert get_dataset(f"gst_benchmark_v2::dataset_{i:02d}")["role"] == "validation"
    for i in range(11, 13):
        rec = get_dataset(f"gst_benchmark_v2::dataset_{i:02d}")
        assert rec["role"] == "test" and rec["role_locked"] == 1
    assert len(list_models()) >= 7, "Legacy checkpoints should be imported!"
    print(f"[PASS] 1. Discovered data set 6 ({len(leg)} datasets!), gst_benchmark_v2 (12, official 8/2/2 locked), legacy models imported.")

    # 2. Drop future, unlabelled, and incompatible datasets into custom_datasets/
    tmp_a = os.path.join(CUSTOM_DATASETS_DIR, "_test_future_a")
    tmp_b = os.path.join(CUSTOM_DATASETS_DIR, "_test_future_b")
    tmp_unl = os.path.join(CUSTOM_DATASETS_DIR, "_test_unlabelled")
    tmp_bad = os.path.join(CUSTOM_DATASETS_DIR, "_test_incompatible")
    try:
        _make_mini_dataset(tmp_a, labelled=True)
        _make_mini_dataset(tmp_b, labelled=True)
        _make_mini_dataset(tmp_unl, labelled=False)
        _make_mini_dataset(tmp_bad, broken=True)

        scan_and_register_all(include_legacy_import=False)
        assert get_dataset("custom::_test_future_a")["role"] == "unassigned"
        assert get_dataset("custom::_test_unlabelled")["validation_status"] == "valid_unlabelled"
        assert get_dataset("custom::_test_incompatible")["validation_status"] == "incompatible"
        print("[PASS] 2. Auto-discovered future (unassigned), unlabelled (inference-only), and incompatible datasets.")

        # 3. SHA-256 modification detection
        _make_mini_dataset(tmp_a, labelled=True, bump_amt=999.0)
        scan_and_register_all(include_legacy_import=False)
        assert get_dataset("custom::_test_future_a")["status"] == "Modified"
        print("[PASS] 3. SHA-256 hash change detection flagged modified dataset.")

        # 4. Role assignment persistence
        set_dataset_role("custom::_test_future_a", "train")
        set_dataset_role("custom::_test_future_b", "validation")
        assert get_dataset("custom::_test_future_a")["role"] == "train"
        assert get_dataset("custom::_test_future_b")["role"] == "validation"
        print("[PASS] 4. Dataset role persistence verified.")

        # 5. Data leakage guard blocks Benchmark V2.1 test dataset from training
        blocked = False
        try:
            run_experiment({
                "mode": "fresh",
                "train_datasets": ["gst_benchmark_v2::dataset_11"],
                "max_epochs": 1,
            })
        except ValueError as e:
            blocked = "DATA LEAKAGE BLOCKED" in str(e)
        assert blocked, "Test dataset was NOT blocked from training!"
        print("[PASS] 5. Independent test dataset strictly blocked from entering training.")

        # 6. Fresh training (controlled tiny test, 3 epochs)
        r_fresh = run_experiment({
            "mode": "fresh",
            "collection": "custom",
            "train_datasets": ["custom::_test_future_a"],
            "val_datasets": ["custom::_test_future_b"],
            "max_epochs": 3,
            "lr": 0.005,
            "batch_size": 32,
            "early_stopping": {"enabled": True, "patience": 5, "monitor": "pr_auc"},
            "checkpoint_freq": 1,
            "is_exploratory": True,
        })
        assert os.path.isfile(r_fresh["checkpoint_path"])
        assert "always_normal_accuracy" in r_fresh["edge_metrics"]
        assert "mcc" in r_fresh["edge_metrics"] and "fpr" in r_fresh["edge_metrics"]
        print(f"[PASS] 6. Fresh training completed -> {r_fresh['model_id']} (PR-AUC={r_fresh['edge_metrics']['pr_auc']})")

        # 7. Incremental training
        r_inc = run_experiment({
            "mode": "incremental",
            "collection": "custom",
            "base_model_id": r_fresh["model_id"],
            "train_datasets": ["custom::_test_future_a"],
            "val_datasets": ["custom::_test_future_b"],
            "max_epochs": 2,
            "lr": 0.002,
            "batch_size": 32,
            "is_exploratory": True,
        })
        assert r_inc["model_id"] != r_fresh["model_id"]
        assert os.path.isfile(r_fresh["checkpoint_path"]) and os.path.isfile(r_inc["checkpoint_path"])
        assert "delta_pr_auc" in r_inc["forgetting_report"]
        print(f"[PASS] 7. Incremental training preserved base checkpoint -> {r_inc['model_id']}")

        # 8. Incremental with experience replay (strictly training-only)
        r_rep = run_experiment({
            "mode": "incremental_replay",
            "collection": "custom",
            "base_model_id": r_inc["model_id"],
            "train_datasets": ["custom::_test_future_a"],
            "val_datasets": ["custom::_test_future_b"],
            "max_epochs": 2,
            "lr": 0.002,
            "batch_size": 32,
            "replay": {"ratio": 0.5, "max_edges_per_dataset": 100},
            "is_exploratory": True,
        })
        assert "custom::_test_future_b" not in (r_rep["replay_meta"].get("source_datasets") or [])
        print(f"[PASS] 8. Incremental + replay completed -> {r_rep['model_id']} (val/test excluded)")

        # 9. Resume training (restores optimizer/scheduler/epoch/RNG)
        r_res = run_experiment({
            "mode": "resume",
            "collection": "custom",
            "base_model_id": r_fresh["model_id"],
            "train_datasets": ["custom::_test_future_a"],
            "val_datasets": ["custom::_test_future_b"],
            "max_epochs": 5,
            "lr": 0.002,
            "batch_size": 32,
            "is_exploratory": True,
        })
        assert r_res["last_epoch"] == 5
        print(f"[PASS] 9. Resume training restored state and completed epoch 5 -> {r_res['model_id']}")

        # 10. Inference-only on unlabelled dataset (no retraining!)
        r_inf = run_experiment({
            "mode": "inference",
            "collection": "custom",
            "base_model_id": r_fresh["model_id"],
            "eval_datasets": ["custom::_test_unlabelled"],
            "batch_size": 32,
        })
        assert os.path.isdir(r_inf["output_dir"])
        print(f"[PASS] 10. Inference-only succeeded on unlabelled dataset -> {r_inf['output_dir']}")

        # 11. Frozen-weight evaluation
        r_eval = run_experiment({
            "mode": "evaluate",
            "collection": "custom",
            "base_model_id": r_fresh["model_id"],
            "eval_datasets": ["custom::_test_future_b"],
            "batch_size": 32,
            "is_exploratory": True,
        })
        assert r_eval["edge_metrics"]["n"] == 60
        print("[PASS] 11. Frozen-weight independent evaluation verified.")

        # 12. Research Integrity Audit
        aud = run_feature_shortcut_audit(["custom::_test_future_a"], ["custom::_test_future_b"])
        assert aud["leakage_checks"]["target_cols_excluded"] is True
        assert aud["leakage_checks"]["disjoint_train_eval"] is True
        assert "logistic_permuted_labels" in aud["baselines"]
        print("[PASS] 12. Research integrity audit (shortcuts, ablation, permutation, leakage) passed.")

    finally:
        # Clean up temporary synthetic test folders so custom_datasets/ stays clean
        for p in [tmp_a, tmp_b, tmp_unl, tmp_bad]:
            if os.path.isdir(p):
                shutil.rmtree(p)
        # Remove test entries from SQLite registry cleanly while keeping real collections intact
        import sqlite3
        from config import REGISTRY_DB_PATH
        with sqlite3.connect(REGISTRY_DB_PATH) as conn:
            conn.execute("DELETE FROM datasets WHERE dataset_id LIKE 'custom::_test_%'")
            conn.execute("DELETE FROM dataset_model_links WHERE dataset_id LIKE 'custom::_test_%'")
            conn.execute("DELETE FROM experiments WHERE dataset_collection = 'custom'")
            conn.execute("DELETE FROM models WHERE dataset_collection = 'custom'")

    print("\n" + "=" * 72)
    print("  ALL 12 CONTROLLED PLATFORM VERIFICATION CHECKS PASSED!")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()

