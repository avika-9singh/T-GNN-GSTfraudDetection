"""
train_cli.py — Standalone CLI for running Tax Pulse T-GNN experiments
independently of Streamlit (and as the detached subprocess backend for the
Streamlit Live Training Monitor).

Examples:
  python train_cli.py --config configs/default_fresh.yaml
  python train_cli.py --config configs/incremental_replay.yaml --base-model legacy_dataset_01
  python train_cli.py --mode evaluate --base-model tgnn_v008_fresh_... --eval-datasets gst_benchmark_v2::dataset_11
"""

import argparse
import json
import os
import sys
import time
import traceback
from typing import Any, Dict

import yaml

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import JOBS_DIR, ensure_directories
from discovery import scan_and_register_all
from registry import update_job_status
from trainer import run_experiment


def load_config_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        if path.lower().endswith((".yaml", ".yml")):
            return yaml.safe_load(f) or {}
        return json.load(f)


def main():
    ensure_directories()
    parser = argparse.ArgumentParser(description="Tax Pulse T-GNN Platform CLI")
    parser.add_argument("--config", help="Path to YAML or JSON experiment config")
    parser.add_argument("--mode", choices=["fresh", "incremental", "incremental_replay", "resume", "inference", "evaluate"])
    parser.add_argument("--collection", help="Dataset collection label")
    parser.add_argument("--train-datasets", nargs="+", help="Registry dataset_ids for training")
    parser.add_argument("--val-datasets", nargs="+", help="Registry dataset_ids for validation")
    parser.add_argument("--eval-datasets", nargs="+", help="Registry dataset_ids for evaluation or inference")
    parser.add_argument("--base-model", help="Base model_id from registry")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--job-id", help="Internal job_id for live monitor tracking")
    parser.add_argument("--stop-flag", help="Path to stop flag file for graceful stop")
    parser.add_argument("--log-file", help="Path to job log file")
    parser.add_argument("--progress-file", help="Path to live progress JSON file")
    parser.add_argument("--scan", action="store_true", help="Refresh dataset registry before running")
    args = parser.parse_args()

    cfg: Dict[str, Any] = {}
    if args.config:
        cfg = load_config_file(args.config)

    if args.mode:
        cfg["mode"] = args.mode
    if args.collection:
        cfg["collection"] = args.collection
    if args.train_datasets:
        cfg["train_datasets"] = args.train_datasets
    if args.val_datasets:
        cfg["val_datasets"] = args.val_datasets
    if args.eval_datasets:
        cfg["eval_datasets"] = args.eval_datasets
    if args.base_model:
        cfg["base_model_id"] = args.base_model
    if args.epochs is not None:
        cfg["max_epochs"] = args.epochs
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.patience is not None:
        cfg.setdefault("early_stopping", {})["patience"] = args.patience
    if args.device:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed

    if args.scan:
        scan_and_register_all()

    log_path = args.log_file or (os.path.join(JOBS_DIR, f"{args.job_id}.log") if args.job_id else None)
    prog_path = args.progress_file or (os.path.join(JOBS_DIR, f"{args.job_id}_progress.json") if args.job_id else None)

    def _log(msg: str):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
        print(line, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(line + "\n")

    def _on_progress(state: Dict[str, Any]):
        if prog_path:
            with open(prog_path, "w", encoding="utf-8") as pf:
                json.dump(state, pf)
        if args.job_id:
            update_job_status(
                args.job_id,
                status="running",
                current_epoch=state["epoch"],
                current_lr=state["lr"],
                latest_metrics=state,
            )
        _log(
            f"Epoch {state['epoch']}/{state['max_epochs']} | "
            f"tr_loss={state['train_loss']:.4f} val_loss={state['val_loss']:.4f} "
            f"P={state['val_precision']:.3f} R={state['val_recall']:.3f} "
            f"F1={state['val_f1']:.3f} PR-AUC={state['val_pr_auc']:.4f} lr={state['lr']:.2e}"
        )

    _log(f"Starting Tax Pulse job (mode={cfg.get('mode')}, job_id={args.job_id or 'cli'})")
    if args.job_id:
        update_job_status(args.job_id, status="running")

    try:
        result = run_experiment(cfg, progress_cb=_on_progress, stop_flag_path=args.stop_flag)
        _log(f"COMPLETED: {json.dumps({k: v for k, v in result.items() if k != 'history'}, default=str)}")
        if args.job_id:
            update_job_status(
                args.job_id,
                status=result.get("status", "completed"),
                finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                latest_metrics=result,
            )
    except Exception as e:
        tb = traceback.format_exc()
        _log(f"FAILED: {e}\n{tb}")
        if args.job_id:
            update_job_status(
                args.job_id,
                status="failed",
                error_message=str(e),
                finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
        sys.exit(1)


if __name__ == "__main__":
    main()

