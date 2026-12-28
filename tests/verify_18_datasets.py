import os, sqlite3, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"C:\Users\sw\Desktop\practice\tgnn dataset")

from config import REGISTRY_DB_PATH
from discovery import scan_and_register_all
from registry import list_datasets, list_models, get_dataset
from streamlit.testing.v1 import AppTest

# 1. Clean & rebuild deduplicated registry
with sqlite3.connect(REGISTRY_DB_PATH) as conn:
    conn.execute("DELETE FROM datasets")
    conn.execute("DELETE FROM dataset_model_links")
    conn.execute("DELETE FROM models WHERE is_legacy = 1")

res = scan_and_register_all(include_legacy_import=True)
print("Scan summary:", {k: v for k, v in res.items() if k != "duplicates_skipped"})
print("Duplicates skipped:", len(res["duplicates_skipped"]))
assert res["total"] == 18, f"Expected 18 unique datasets, got {res['total']}"
assert len(res["duplicates_skipped"]) == 12, f"Expected 12 skipped duplicates, got {len(res['duplicates_skipped'])}"

all_ds = list_datasets()
assert len(all_ds) == 18
print("\n=== 18 UNIQUE REGISTERED DATASETS ===")
for d in all_ds:
    tr = "TRAINED" if d["models_used"] else "untrained"
    print(f"  {d['dataset_id']:<30} | rows=({d['company_rows']:>4},{d['invoice_rows']:>5}) | role={d['role']:<10} | locked={d['role_locked']} | {tr}")

# 2. Verify exact Benchmark V2.1 roles preserved on unique canonical folders
for i in range(1, 7):
    assert get_dataset(f"legacy_6::dataset_{i:02d}")["models_used"], f"Legacy dataset_{i:02d} should show TRAINED!"
for i in range(7, 15):
    rec = get_dataset(f"gst_benchmark_v2::dataset_{i:02d}")
    assert rec["role"] == "train" and not rec["models_used"]
for i in range(15, 17):
    rec = get_dataset(f"gst_benchmark_v2::dataset_{i:02d}")
    assert rec["role"] == "validation" and not rec["models_used"]
for i in range(17, 19):
    rec = get_dataset(f"gst_benchmark_v2::dataset_{i:02d}")
    assert rec["role"] == "test" and rec["role_locked"] == 1 and not rec["models_used"]
print("\n[PASS] Exact 18 unique datasets, 12 duplicates skipped, V2.1 roles preserved, trained vs untrained distinguished!")

# 3. Verify duplicate-hash guard in trainer.py
from trainer import _enforce_role_guards
# Create a synthetic duplicate check directly with two identical hashes via registry check
import registry
orig_get = registry.get_dataset
dup_blocked = False
import trainer
orig_t_get = trainer.get_dataset
def fake_get(dsid):
    return {"role": "train", "has_invoice_labels": 1, "validation_status": "valid", "combined_hash": "abc123"}
trainer.get_dataset = fake_get
try:
    trainer._enforce_role_guards("fresh", ["a", "b"], [], [])
except ValueError as e:
    dup_blocked = "DUPLICATE DATASET BLOCKED" in str(e)
finally:
    trainer.get_dataset = orig_t_get
assert dup_blocked, "Duplicate hash guard did not fire!"
print("[PASS] Duplicate-hash training guard verified!")

# 4. Streamlit AppTest: verify Active Dataset dropdown has Dataset 1..18 + Combined and switch across ALL 18!
at = AppTest.from_file(r"C:\Users\sw\Desktop\practice\tgnn dataset\app.py", default_timeout=90)
at.run()
assert not at.exception, f"Initial run exception: {at.exception}"

sb_opts = list(at.sidebar.selectbox[0].options)
print("\nActive Dataset dropdown options:", sb_opts)
for i in range(1, 19):
    expected = f"Dataset {i}"
    assert expected in sb_opts, f"Missing {expected} in dropdown!"
assert "Combined (Legacy 1–6)" in sb_opts
assert len(sb_opts) == 19, f"Expected 19 options (18 datasets + combined), got {len(sb_opts)}"

# Switch through ALL 18 datasets on Overview
for i in range(1, 19):
    ds_label = f"Dataset {i}"
    at.sidebar.selectbox[0].set_value(ds_label).run()
    assert not at.exception, f"Overview switch error on {ds_label}: {at.exception}"
print("[PASS] Switched cleanly through ALL 18 datasets (Dataset 1..18) on Overview!")

# Test ALL dashboard pages on untrained large Benchmark V2.1 dataset (dataset_18, 50,000 invoices)
for p in [
    "Dataset Management",
    "Model Training",
    "Model Registry",
    "Experiment History",
    "Fraud Detection",
    "Circular Trading Networks",
    "Shell Entity Analysis",
    "Transaction Explorer",
    "Graph Visualization",
    "Model Performance",
    "Reports",
    "Settings",
]:
    at.sidebar.radio[0].set_value(p).run()
    assert not at.exception, f"Page {p} error on dataset_18: {at.exception}"
print("[PASS] ALL 12 remaining pages rendered cleanly on untrained dataset_18 (50,000 invoices)!")
print("\n=== ALL DEDUPLICATION & 18-DATASET CHECKS PASSED! ===")

