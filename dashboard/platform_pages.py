"""
dashboard/platform_pages.py — Scalable ML platform pages for Tax Pulse:
  - Dataset Management (dynamic discovery, SQLite registry, roles, SHA-256 status, schema reports)
  - Model Training & Live Training Monitor (6 modes, detached subprocess, stop/resume/inference)
  - Model Registry (versioned checkpoints, lineage, quick actions)
  - Experiment History & Comparison (rich metrics incl. MCC, FPR, Always-Normal, V2.1 baselines)
  - Research Integrity & Bias Audit (shortcuts, ablations, permutation test, leakage checks)

Preserves the exact Tax Pulse dark navy sidebar + crisp white card design system.
"""

import html
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from audit_tools import run_feature_shortcut_audit
from config import (
    BENCHMARK_V2_AUDIT_DIR,
    CONFIGS_DIR,
    CUSTOM_DATASETS_DIR,
    JOBS_DIR,
    PALETTE,
    PROJECT_ROOT,
    VALID_ROLES,
    ensure_directories,
    to_relative_path,
)
from dashboard.utils import fmt_metric
from discovery import detect_cross_dataset_collisions, scan_and_register_all
from registry import (
    get_dataset,
    get_job,
    get_model,
    init_db,
    list_collections,
    list_datasets,
    list_experiments,
    list_jobs,
    list_models,
    set_dataset_role,
    upsert_job,
)


def _header(title: str, subtitle: str, badge: str, badge_cls: str = "gs-pill-teal", right_html: str = ""):
    st.markdown(
        f"""
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:14px;flex-wrap:wrap;">
          <div>
            <div class="gs-page-title">{html.escape(title)}
              <span class="gs-pill {badge_cls}">{html.escape(badge)}</span>
            </div>
            <p class="gs-page-sub">{html.escape(subtitle)}</p>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _role_pill(role: str) -> str:
    cls_map = {
        "train": "gs-pill-teal",
        "validation": "gs-pill-amber",
        "test": "gs-pill-red",
        "inference": "gs-pill-navy",
        "unassigned": "gs-pill-slate",
    }
    return f'<span class="gs-pill {cls_map.get(role, "gs-pill-slate")}">{html.escape(role.upper())}</span>'


def _ensure_registry_populated():
    init_db()
    if not list_datasets():
        scan_and_register_all(include_legacy_import=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. UPGRADED DATASET MANAGEMENT (Dynamic Discovery + SQLite Registry)
# ─────────────────────────────────────────────────────────────────────────────
def render_platform_datasets(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    _ensure_registry_populated()
    collections = list_collections()
    all_ds = list_datasets()

    _header(
        "Dataset Management & Registry",
        "Automatically discover, hash, validate, and assign roles across Legacy 6, Benchmark V2.1, and any future dataset collections.",
        f"{len(all_ds)} Registered Datasets",
        "gs-pill-teal",
        f'<span class="gs-meta-pill">🗄️ SQLite Registry Active</span>',
    )

    # Top controls row
    tc1, tc2, tc3 = st.columns([1.4, 1.4, 2.2])
    with tc1:
        if st.button("🔄 Refresh Datasets", type="primary", width="stretch"):
            with st.spinner("Scanning configured folders & computing SHA-256 hashes..."):
                res = scan_and_register_all(include_legacy_import=True)
            st.session_state["last_scan_dups"] = res.get("duplicates_skipped", [])
            st.success(
                f"Scan complete: {res['total']} unique registered | {res['new']} new | "
                f"{res['modified']} modified | {len(res.get('duplicates_skipped', []))} duplicates skipped."
            )
            st.rerun()
    with tc2:
        col_filter = st.selectbox("Collection Filter", ["All Collections"] + collections, key="pm_col_filter")
    with tc3:
        st.caption(
            f"Drop future CSV folders into `data set 6/` or `{os.path.basename(CUSTOM_DATASETS_DIR)}/` and click **Refresh Datasets**. "
            "Exact SHA-256 duplicates are automatically skipped. New datasets stay `unassigned` and never auto-trigger training."
        )

    dups_info = st.session_state.get("last_scan_dups", [])
    if dups_info:
        with st.expander(f"🛡️ {len(dups_info)} Exact SHA-256 Duplicate Folder(s) Skipped (Not Deleted)", expanded=False):
            st.dataframe(pd.DataFrame(dups_info), width="stretch", hide_index=True)

    shown_ds = all_ds if col_filter == "All Collections" else [d for d in all_ds if d["collection"] == col_filter]

    # Collection summary banner
    with st.container(border=True):
        c_rows = []
        for col_name in collections:
            sub = [d for d in all_ds if d["collection"] == col_name]
            c_rows.append({
                "Collection": col_name,
                "Datasets": len(sub),
                "Companies": sum(d["company_rows"] for d in sub),
                "Invoices": sum(d["invoice_rows"] for d in sub),
                "Train / Val / Test / Inf / Unassigned": (
                    f"{sum(1 for d in sub if d['role']=='train')} / "
                    f"{sum(1 for d in sub if d['role']=='validation')} / "
                    f"{sum(1 for d in sub if d['role']=='test')} / "
                    f"{sum(1 for d in sub if d['role']=='inference')} / "
                    f"{sum(1 for d in sub if d['role']=='unassigned')}"
                ),
                "Modified": sum(1 for d in sub if d["status"] == "Modified"),
                "Incompatible": sum(1 for d in sub if d["validation_status"] == "incompatible"),
            })
        st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)

    st.markdown(
        '<div class="gs-notice">ℹ️ <b>Isolation Policy:</b> <code>legacy_6</code> (<code>data set 6</code>) and '
        '<code>gst_benchmark_v2</code> (Benchmark V2.1: 01–08 Train, 09–10 Val, 11–12 Locked Test) are strictly separated '
        'and never automatically mixed. Original CSVs are read-only; synthetic data is NOT real GSTN data.</div>',
        unsafe_allow_html=True,
    )

    # Full registry table
    with st.container(border=True):
        st.markdown('<div class="gs-card-title">Registered Datasets</div>', unsafe_allow_html=True)
        table_rows = []
        for d in shown_ds:
            table_rows.append({
                "Dataset ID": d["dataset_id"],
                "Collection": d["collection"],
                "Name / Scenario": d["name"],
                "Companies": f"{d['company_rows']:,}",
                "Invoices": f"{d['invoice_rows']:,}",
                "Fraud": f"{d['fraud_count']:,}" if d["has_invoice_labels"] else "Unlabelled",
                "Shells": f"{d['shell_count']:,}" if d["has_company_labels"] else "Unlabelled",
                "Role": d["role"],
                "Status": d["status"],
                "Schema": d["schema_version"],
                "SHA-256 (12)": (d["combined_hash"] or "")[:12],
                "Models Used": ", ".join(d["models_used"][:3]) if d["models_used"] else "—",
            })
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    # Inspector, Role Assignment & Preview
    if shown_ds:
        with st.container(border=True):
            st.markdown('<div class="gs-card-title">Inspect Dataset, Assign Role & Preview</div>', unsafe_allow_html=True)
            ds_ids = [d["dataset_id"] for d in shown_ds]
            sel_id = st.selectbox("Select Dataset to Manage", ds_ids, key="pm_sel_ds")
            rec = get_dataset(sel_id)
            if rec:
                ic1, ic2, ic3 = st.columns([1.4, 1.2, 1.2])
                with ic1:
                    st.markdown(
                        f"**{rec['name']}**  \n"
                        f"Collection: `{rec['collection']}` | Status: `{rec['status']}`  \n"
                        f"Current Role: {_role_pill(rec['role'])} {'🔒 *(Benchmark Locked)*' if rec['role_locked'] else ''}  \n"
                        f"Files: `{rec['companies_file']}` / `{rec['invoices_file']}`",
                        unsafe_allow_html=True,
                    )
                with ic2:
                    if rec["role_locked"]:
                        st.warning("Locked final test split (Benchmark V2.1). Cannot be reassigned into training.")
                    else:
                        new_role = st.selectbox("Assign Experimental Role", VALID_ROLES, index=VALID_ROLES.index(rec["role"]), key="pm_role_sel")
                        if st.button("Save Role", type="primary", width="stretch"):
                            set_dataset_role(sel_id, new_role)
                            st.success(f"Updated role for `{sel_id}` → `{new_role}`.")
                            st.rerun()
                with ic3:
                    if st.button("Check Collisions in Collection", width="stretch"):
                        col_ids = [d["dataset_id"] for d in all_ds if d["collection"] == rec["collection"]]
                        coll = detect_cross_dataset_collisions(col_ids[:6])
                        st.info(f"Checked first {min(6, len(col_ids))} datasets: GSTIN overlap={coll['raw_gstin_collisions']}, Invoice overlap={coll['raw_invoice_collisions']}. {coll['mitigation']}")

                t1, t2, t3, t4 = st.tabs(["Schema Report", "Metadata", "Preview CSVs", "Training History"])
                with t1:
                    sr = rec.get("schema_report", {})
                    if sr.get("issues"):
                        st.error("Issues: " + "; ".join(sr["issues"]))
                    if sr.get("warnings"):
                        st.warning("Warnings: " + "; ".join(sr["warnings"]))
                    st.json(sr)
                with t2:
                    st.json(rec.get("metadata", {}))
                with t3:
                    cp = os.path.join(rec["folder_path"], rec["companies_file"]) if rec.get("companies_file") else ""
                    ip = os.path.join(rec["folder_path"], rec["invoices_file"]) if rec.get("invoices_file") else ""
                    p1, p2 = st.columns(2)
                    with p1:
                        st.caption("Companies (first 20 rows)")
                        if cp and os.path.isfile(cp):
                            st.dataframe(pd.read_csv(cp, nrows=20), width="stretch", hide_index=True)
                    with p2:
                        st.caption("Invoices (first 20 rows)")
                        if ip and os.path.isfile(ip):
                            st.dataframe(pd.read_csv(ip, nrows=20), width="stretch", hide_index=True)
                with t4:
                    if rec.get("model_links"):
                        st.dataframe(pd.DataFrame(rec["model_links"]), width="stretch", hide_index=True)
                    else:
                        st.caption("This dataset version has not been linked to any training/validation run yet.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL TRAINING & LIVE TRAINING MONITOR (Persistent Subprocess!)
# ─────────────────────────────────────────────────────────────────────────────
def _is_pid_running(pid: int) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def render_model_training(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    _ensure_registry_populated()
    ensure_directories()

    _header(
        "Model Training & Live Monitor",
        "Launch Fresh, Incremental, Experience Replay, Resume, Inference, or Evaluation jobs in a persistent background process.",
        "6 Modes • Subprocess Safe",
        "gs-pill-teal",
    )

    tab_cfg, tab_mon = st.tabs(["⚙️ Configure & Launch Job", "📡 Live Training Monitor"])

    all_ds = list_datasets()
    collections = list_collections()
    models = list_models(include_legacy=True)
    model_ids = [m["model_id"] for m in models]

    with tab_cfg:
        with st.container(border=True):
            r1, r2, r3 = st.columns([1.2, 1.2, 1.6])
            with r1:
                mode_options = ["fresh", "incremental", "incremental_replay", "resume", "inference", "evaluate"]
                default_mode = st.session_state.pop("prefill_mode", None) or "fresh"
                mode = st.selectbox(
                    "Training / Run Mode",
                    mode_options,
                    index=mode_options.index(default_mode) if default_mode in mode_options else 0,
                    key="mt_mode",
                )
            with r2:
                col_sel = st.selectbox("Dataset Collection", collections, key="mt_col")
            with r3:
                default_bm = st.session_state.pop("prefill_base_model", None)
                bm_idx = model_ids.index(default_bm) if (default_bm and default_bm in model_ids) else 0
                base_model = st.selectbox(
                    "Base Model Checkpoint",
                    model_ids if model_ids else ["(none)"],
                    index=bm_idx,
                    disabled=(mode == "fresh" or not model_ids),
                    key="mt_base",
                )

            col_ds = [d for d in all_ds if d["collection"] == col_sel]
            # Strict role separation in pickers
            train_candidates = [d["dataset_id"] for d in col_ds if d["role"] == "train" and d["has_invoice_labels"] and d["validation_status"] != "incompatible"]
            val_candidates = [d["dataset_id"] for d in col_ds if d["role"] == "validation" and d["has_invoice_labels"] and d["validation_status"] != "incompatible"]
            eval_candidates = [d["dataset_id"] for d in col_ds if (d["has_invoice_labels"] if mode == "evaluate" else True) and d["validation_status"] != "incompatible"]

            train_sel, val_sel, eval_sel = [], [], []
            if mode in ("fresh", "incremental", "incremental_replay", "resume"):
                train_sel = st.multiselect("Training Datasets (Role = train only)", train_candidates, default=train_candidates[:1], key="mt_tr")
                val_sel = st.multiselect("Validation Datasets (Role = validation only)", val_candidates, default=val_candidates[:1], key="mt_va")
                if not train_candidates:
                    st.warning(f"No datasets in `{col_sel}` have role `train`. Assign roles in **Dataset Management** first.")
            else:
                eval_sel = st.multiselect("Target Datasets for Inference / Evaluation", eval_candidates, default=eval_candidates[:1], key="mt_ev")

        with st.container(border=True):
            st.markdown('<div class="gs-card-title">Hyperparameters, Early Stopping & Replay</div>', unsafe_allow_html=True)
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                max_epochs = st.number_input("Max Epochs", 1, 200, 30, 5)
                optimizer_name = st.selectbox("Optimizer", ["adamw", "adam"])
            with h2:
                lr = st.number_input("Learning Rate", min_value=1e-5, max_value=0.1, value=0.002, format="%.5f")
                batch_size = st.selectbox("Chronological Chunk Size", [512, 1024, 2048, 4096, 8192], index=2)
            with h3:
                es_enabled = st.checkbox("Enable Early Stopping", value=True)
                es_patience = st.number_input("Patience (Epochs)", 1, 50, 10)
            with h4:
                es_monitor = st.selectbox("Monitor Metric", ["pr_auc", "f1", "val_loss"])
                device_sel = st.selectbox("Device", ["auto", "cpu", "cuda"])

            s1, s2, s3, s4 = st.columns(4)
            with s1:
                seed = st.number_input("Random Seed", 0, 999999, 42)
            with s2:
                weight_decay = st.number_input("Weight Decay", 0.0, 0.1, 0.0001, format="%.5f")
            with s3:
                replay_ratio = st.slider("Replay Ratio (if replay)", 0.05, 1.0, 0.25, 0.05)
            with s4:
                replay_max = st.number_input("Max Replay Edges/DS", 256, 20000, 4000, 512)

            notes = st.text_input("Experiment Notes", placeholder="e.g., Controlled legacy test or Benchmark V2.1 run")

        # Confirmation Summary Card
        cfg_obj = {
            "mode": mode,
            "collection": col_sel,
            "base_model_id": None if mode == "fresh" else (base_model if base_model != "(none)" else None),
            "train_datasets": train_sel,
            "val_datasets": val_sel,
            "eval_datasets": eval_sel,
            "max_epochs": int(max_epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "optimizer": optimizer_name,
            "batch_size": int(batch_size),
            "seed": int(seed),
            "device": device_sel,
            "early_stopping": {"enabled": bool(es_enabled), "patience": int(es_patience), "monitor": es_monitor},
            "replay": {"ratio": float(replay_ratio), "max_edges_per_dataset": int(replay_max)},
            "is_exploratory": (col_sel != "gst_benchmark_v2"),
            "notes": notes,
        }

        with st.container(border=True):
            st.markdown('<div class="gs-card-title">Job Confirmation Summary</div>', unsafe_allow_html=True)
            total_tr_rows = sum((get_dataset(d) or {}).get("invoice_rows", 0) for d in train_sel)
            st.markdown(
                f"**Mode:** `{mode}` &nbsp;|&nbsp; **Collection:** `{col_sel}` &nbsp;|&nbsp; "
                f"**Base Model:** `{cfg_obj['base_model_id'] or 'New TGNN'}`  \n"
                f"**Train Records:** `{total_tr_rows:,}` invoices across `{len(train_sel)}` dataset(s) &nbsp;|&nbsp; "
                f"**Val Sets:** `{len(val_sel)}` &nbsp;|&nbsp; **Eval/Inf Sets:** `{len(eval_sel)}`"
            )

            # Prevent duplicate active job launches accidentally
            active_jobs = [j for j in list_jobs(10) if j["status"] in ("running", "queued", "stopping") and _is_pid_running(j.get("pid"))]
            if active_jobs:
                st.warning(f"Active background job running: `{active_jobs[0]['job_id']}` (PID {active_jobs[0]['pid']}). Wait or stop it before starting another.")

            bc1, bc2, bc3 = st.columns([1.4, 1.2, 2.0])
            with bc1:
                launch_lbl = "▶ Run Inference" if mode == "inference" else ("▶ Run Evaluation" if mode == "evaluate" else "▶ Start Training")
                if st.button(launch_lbl, type="primary", width="stretch", disabled=bool(active_jobs)):
                    if mode in ("fresh", "incremental", "incremental_replay", "resume") and not train_sel:
                        st.error("Select at least one training dataset.")
                    elif mode in ("inference", "evaluate") and not eval_sel:
                        st.error("Select at least one dataset for inference/evaluation.")
                    else:
                        job_id = f"job_{mode}_{time.strftime('%Y%m%d_%H%M%S')}"
                        cfg_path = os.path.join(JOBS_DIR, f"{job_id}_config.yaml")
                        log_path = os.path.join(JOBS_DIR, f"{job_id}.log")
                        prog_path = os.path.join(JOBS_DIR, f"{job_id}_progress.json")
                        stop_path = os.path.join(JOBS_DIR, f"{job_id}.stop")
                        with open(cfg_path, "w", encoding="utf-8") as cf:
                            yaml.safe_dump(cfg_obj, cf, sort_keys=False)

                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                os.path.join(PROJECT_ROOT, "train_cli.py"),
                                "--config", cfg_path,
                                "--job-id", job_id,
                                "--log-file", log_path,
                                "--progress-file", prog_path,
                                "--stop-flag", stop_path,
                            ],
                            cwd=PROJECT_ROOT,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        upsert_job({
                            "job_id": job_id,
                            "pid": proc.pid,
                            "mode": mode,
                            "status": "running",
                            "current_epoch": 0,
                            "max_epochs": int(max_epochs),
                            "log_path": log_path,
                            "progress_path": prog_path,
                            "stop_flag_path": stop_path,
                            "config_path": cfg_path,
                        })
                        st.success(f"Launched detached background job `{job_id}` (PID {proc.pid}). Open **Live Training Monitor** tab to watch progress!")
                        st.rerun()
            with bc2:
                if st.button("💾 Save YAML Config", width="stretch"):
                    out_cfg = os.path.join(CONFIGS_DIR, f"saved_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.yaml")
                    with open(out_cfg, "w", encoding="utf-8") as cf:
                        yaml.safe_dump(cfg_obj, cf, sort_keys=False)
                    st.success(f"Saved config → `{os.path.relpath(out_cfg, PROJECT_ROOT)}`")

    with tab_mon:
        jobs = list_jobs(15)
        if not jobs:
            st.info("No training or evaluation jobs launched yet.")
            return
        jc1, jc2 = st.columns([3.0, 1.0])
        with jc1:
            sel_job_id = st.selectbox("Select Job", [j["job_id"] for j in jobs], key="lm_job_sel")
        with jc2:
            if st.button("🔄 Refresh Monitor", width="stretch", key="lm_refresh"):
                st.rerun()

        job = get_job(sel_job_id)
        if not job:
            return
        prog = {}
        if job.get("progress_path") and os.path.isfile(job["progress_path"]):
            try:
                with open(job["progress_path"], "r", encoding="utf-8") as pf:
                    prog = json.load(pf)
            except Exception:
                prog = {}

        pid_alive = _is_pid_running(job.get("pid"))
        status_show = job["status"]
        if status_show == "running" and not pid_alive and not prog:
            status_show = "stopped/exited"

        st.markdown(
            f"**Job:** `{job['job_id']}` &nbsp;|&nbsp; **Mode:** `{job['mode']}` &nbsp;|&nbsp; "
            f"**Status:** `{status_show.upper()}` &nbsp;|&nbsp; **PID:** `{job.get('pid')}` (alive: `{pid_alive}`)  \n"
            f"**Started:** {job['started_at']} &nbsp;|&nbsp; **Finished:** {job.get('finished_at') or '—'}"
        )

        cur_ep = int(prog.get("epoch", job.get("current_epoch", 0)) or 0)
        max_ep = max(int(prog.get("max_epochs", job.get("max_epochs", 1)) or 1), 1)
        st.progress(min(cur_ep / max_ep, 1.0), text=f"Epoch {cur_ep} / {max_ep}")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Train Loss", f"{prog['train_loss']:.4f}" if "train_loss" in prog else "—")
        m2.metric("Val Loss", f"{prog['val_loss']:.4f}" if "val_loss" in prog else "—")
        m3.metric("Val Precision", fmt_metric(prog.get("val_precision")))
        m4.metric("Val Recall", fmt_metric(prog.get("val_recall")))
        m5.metric("Val F1", fmt_metric(prog.get("val_f1")))
        m6.metric("Val PR-AUC", fmt_metric(prog.get("val_pr_auc"), pct=False))

        if prog:
            st.caption(
                f"LR: `{prog.get('lr', 0):.2e}` | Best Epoch: `{prog.get('best_epoch', '—')}` | "
                f"Patience Left: `{prog.get('patience_left', '—')}` | Elapsed: `{prog.get('elapsed_seconds', 0):.1f}s`"
            )

        # Graceful stop button
        if job["status"] == "running" and pid_alive and job.get("stop_flag_path"):
            if st.button("⏹ Stop Training Gracefully (Save Checkpoint)", type="secondary"):
                with open(job["stop_flag_path"], "w", encoding="utf-8") as sf:
                    sf.write("stop")
                st.warning("Stop signal sent. Training will save a resumable checkpoint after the current epoch finishes.")

        # Live loss curves
        hist = prog.get("history", {})
        if hist and hist.get("epoch"):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist["epoch"], y=hist["train_loss"], name="Train Loss", line=dict(color=PALETTE["navy"], width=2)))
            fig.add_trace(go.Scatter(x=hist["epoch"], y=hist["val_loss"], name="Val Loss", line=dict(color=PALETTE["crimson"], width=2)))
            fig.update_layout(height=260, margin=dict(l=8, r=8, t=20, b=8), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        # Log tail
        if job.get("log_path") and os.path.isfile(job["log_path"]):
            with st.expander("Live Training Logs (tail)", expanded=True):
                with open(job["log_path"], "r", encoding="utf-8", errors="replace") as lf:
                    lines = lf.readlines()[-40:]
                st.code("".join(lines), language="text")


# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL REGISTRY PAGE
# ─────────────────────────────────────────────────────────────────────────────
def render_model_registry(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    _ensure_registry_populated()
    models = list_models(include_legacy=True)

    _header(
        "Model Registry",
        "Versioned T-GNN checkpoints with full dataset lineage, base checkpoint tracking, validation metrics, and quick actions.",
        f"{len(models)} Saved Models",
        "gs-pill-teal",
    )

    if not models:
        st.info("No models registered yet.")
        return

    with st.container(border=True):
        rows = []
        for m in models:
            vm = m.get("val_metrics") or {}
            rows.append({
                "Model ID": m["model_id"],
                "Version": m["version"],
                "Mode": m["training_mode"],
                "Base Model": m["base_model_id"] or "—",
                "Collection": m["dataset_collection"],
                "Best Epoch": m["best_epoch"],
                "Val PR-AUC": fmt_metric(vm.get("pr_auc") if vm.get("pr_auc") is not None else vm.get("ap"), pct=False),
                "Val F1": fmt_metric(vm.get("f1")),
                "Duration (s)": f"{m['duration_seconds']:.1f}",
                "Status": m["status"],
                "Created": m["created_at"],
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown('<div class="gs-card-title">Model Details & Quick Actions</div>', unsafe_allow_html=True)
        sel_m = st.selectbox("Select Model Version", [m["model_id"] for m in models], key="mr_sel")
        rec = get_model(sel_m)
        if rec:
            st.markdown(
                f"**Checkpoint:** `{to_relative_path(rec['checkpoint_path'])}`  \n"
                f"**Feature Dims:** node=`{rec['node_feat_dim']}`, edge=`{rec['edge_feat_dim']}` &nbsp;|&nbsp; "
                f"**Train Datasets:** `{', '.join(rec.get('train_datasets') or [])}`"
            )
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                if st.button("Use for Inference", type="primary", width="stretch"):
                    st.session_state["prefill_mode"] = "inference"
                    st.session_state["prefill_base_model"] = sel_m
                    st.session_state["nav_page"] = "Model Training"
                    st.rerun()
            with a2:
                if st.button("Incremental Update", width="stretch"):
                    st.session_state["prefill_mode"] = "incremental_replay"
                    st.session_state["prefill_base_model"] = sel_m
                    st.session_state["nav_page"] = "Model Training"
                    st.rerun()
            with a3:
                if st.button("Evaluate (Frozen)", width="stretch"):
                    st.session_state["prefill_mode"] = "evaluate"
                    st.session_state["prefill_base_model"] = sel_m
                    st.session_state["nav_page"] = "Model Training"
                    st.rerun()
            with a4:
                if st.button("Resume Training", width="stretch"):
                    st.session_state["prefill_mode"] = "resume"
                    st.session_state["prefill_base_model"] = sel_m
                    st.session_state["nav_page"] = "Model Training"
                    st.rerun()
            with st.expander("Stored Configuration & Metrics JSON"):
                st.json({"config": rec.get("config"), "val_metrics": rec.get("val_metrics"), "arch": rec.get("arch")})


# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPERIMENT HISTORY & BENCHMARK V2.1 AUDIT COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
def render_experiment_history(dataset_id: str, settings: Dict[str, Any], artifacts: Dict[str, Any]):
    _ensure_registry_populated()
    exps = list_experiments()
    collections = list_collections()

    _header(
        "Experiment History & Research Audits",
        "Compare every training, incremental, replay, evaluation, and inference run alongside Benchmark V2.1 baselines and shortcut audits.",
        f"{len(exps)} Experiments Logged",
        "gs-pill-teal",
    )

    t1, t2, t3 = st.tabs(["🧪 Experiment History", "📏 Benchmark V2.1 Audit Baselines", "🔍 Run Live Research Audit"])

    with t1:
        f1, f2 = st.columns(2)
        with f1:
            mf = st.selectbox("Filter by Mode", ["All", "fresh", "incremental", "incremental_replay", "resume", "evaluate", "inference"], key="eh_mode")
        with f2:
            cf = st.selectbox("Filter by Collection", ["All"] + collections, key="eh_col")

        filtered = [e for e in exps if (mf == "All" or e["mode"] == mf) and (cf == "All" or e["dataset_collection"] == cf)]
        st.markdown(
            '<div class="gs-notice">⚠️ Do not compare metrics across different collections or test populations (e.g. <code>legacy_6</code> vs <code>gst_benchmark_v2</code>) as directly equivalent.</div>',
            unsafe_allow_html=True,
        )
        if not filtered:
            st.info("No experiments match the selected filters.")
        else:
            rows = []
            for e in filtered:
                em = e.get("edge_metrics") or {}
                rows.append({
                    "Exp ID": e["exp_id"],
                    "Model": e["model_id"],
                    "Mode": e["mode"],
                    "Collection": e["dataset_collection"],
                    "Target": e["evaluation_target"],
                    "Accuracy": fmt_metric(em.get("accuracy")),
                    "Always-Norm Acc": fmt_metric(em.get("always_normal_accuracy")),
                    "Precision": fmt_metric(em.get("precision")),
                    "Recall": fmt_metric(em.get("recall")),
                    "F1": fmt_metric(em.get("f1")),
                    "PR-AUC": fmt_metric(em.get("pr_auc") if em.get("pr_auc") is not None else em.get("ap"), False),
                    "ROC-AUC": fmt_metric(em.get("roc_auc") if em.get("roc_auc") is not None else em.get("auc"), False),
                    "MCC": fmt_metric(em.get("mcc"), False),
                    "FPR": fmt_metric(em.get("fpr")),
                    "Time (s)": f"{e['duration_seconds']:.1f}",
                    "Status": e["status"],
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with t2:
        b_path = os.path.join(BENCHMARK_V2_AUDIT_DIR, "baseline_metrics.csv")
        s_path = os.path.join(BENCHMARK_V2_AUDIT_DIR, "single_feature_shortcuts.csv")
        if os.path.isfile(b_path):
            st.markdown('<div class="gs-card-title">Supplied Benchmark V2.1 Baselines (Test Sets 11–12)</div>', unsafe_allow_html=True)
            st.dataframe(pd.read_csv(b_path), width="stretch", hide_index=True)
        else:
            st.info("Benchmark V2.1 audit baseline_metrics.csv not found.")
        if os.path.isfile(s_path):
            st.markdown('<div class="gs-card-title">Single-Feature Shortcut Audit (Prevalence Check)</div>', unsafe_allow_html=True)
            st.dataframe(pd.read_csv(s_path).head(25), width="stretch", hide_index=True)

    with t3:
        st.markdown('<div class="gs-card-title">Run Live Feature-Shortcut, Ablation & Permutation Audit</div>', unsafe_allow_html=True)
        all_ds = list_datasets()
        labelled_ids = [d["dataset_id"] for d in all_ds if d["has_invoice_labels"] and d["validation_status"] != "incompatible"]
        ac1, ac2 = st.columns(2)
        with ac1:
            a_tr = st.multiselect("Train Datasets (for fitting baselines)", [d["dataset_id"] for d in all_ds if d["role"] == "train" and d["has_invoice_labels"]], key="au_tr")
        with ac2:
            a_ev = st.multiselect("Eval Datasets (val/test)", [d for d in labelled_ids if d not in a_tr], key="au_ev")

        if st.button("Run Research Integrity Audit", type="primary"):
            if not a_tr or not a_ev:
                st.error("Select at least one training dataset and one disjoint evaluation dataset.")
            else:
                with st.spinner("Running correlations, shortcut checks, GST mismatch ablation, Logistic Regression, Random Forest, and label permutation test..."):
                    rep = run_feature_shortcut_audit(a_tr, a_ev)
                st.success(f"Audit complete on {rep['n_eval']:,} invoices (prevalence={rep['eval_prevalence']:.4f}).")
                st.markdown("**Leakage Checks:**")
                st.json(rep["leakage_checks"])
                st.markdown("**Single-Feature Shortcut Audit:**")
                st.dataframe(pd.DataFrame(rep["single_feature_shortcuts"]), width="stretch", hide_index=True)
                st.markdown("**Baseline & Ablation Comparison:**")
                b_rows = []
                for name, bm in rep["baselines"].items():
                    b_rows.append({
                        "Model / Test": name,
                        "Accuracy": fmt_metric(bm.get("accuracy")),
                        "Always-Normal Acc": fmt_metric(bm.get("always_normal_accuracy")),
                        "Precision": fmt_metric(bm.get("precision")),
                        "Recall": fmt_metric(bm.get("recall")),
                        "F1": fmt_metric(bm.get("f1")),
                        "PR-AUC": fmt_metric(bm.get("pr_auc"), False),
                        "ROC-AUC": fmt_metric(bm.get("roc_auc"), False),
                        "MCC": fmt_metric(bm.get("mcc"), False),
                    })
                st.dataframe(pd.DataFrame(b_rows), width="stretch", hide_index=True)

