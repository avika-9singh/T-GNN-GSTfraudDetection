"""
audit_tools.py — Research integrity, bias auditing, shortcut detection, baseline
comparisons, label permutation sanity checks, and leakage auditing for Tax Pulse.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import EDGE_BINARY_COLS, EDGE_NUMERIC_COLS, NODE_FEATURE_COLS, TARGET_COLUMNS
from registry import get_dataset
from trainer import compute_rich_metrics, load_raw_graph_arrays, calibrate_threshold_val


def run_feature_shortcut_audit(train_ids: List[str], eval_ids: List[str]) -> Dict[str, Any]:
    """
    Compute feature-label correlations, single-feature PR-AUC / ROC-AUC shortcut scores,
    class imbalance stats, GST mismatch ablation, Logistic Regression & Random Forest
    baselines, and a label permutation sanity check.
    All scalers/models fit STRICTLY on train_ids and scored on eval_ids.
    """
    tr_graphs = [load_raw_graph_arrays(d) for d in train_ids]
    ev_graphs = [load_raw_graph_arrays(d) for d in eval_ids]

    edge_feat_names = EDGE_NUMERIC_COLS + EDGE_BINARY_COLS
    X_tr = np.vstack([np.hstack([g["edge_num_raw"], g["edge_bin"]]) for g in tr_graphs])
    y_tr = np.concatenate([g["y_edge"] for g in tr_graphs])
    X_ev = np.vstack([np.hstack([g["edge_num_raw"], g["edge_bin"]]) for g in ev_graphs])
    y_ev = np.concatenate([g["y_edge"] for g in ev_graphs])

    # Cap huge training sets safely for interactive baseline responsiveness
    if len(X_tr) > 60000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_tr), size=60000, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_ev_s = scaler.transform(X_ev)

    prevalence = float(y_ev.mean())
    shortcuts = []
    for i, name in enumerate(edge_feat_names):
        corr = float(np.corrcoef(X_ev[:, i], y_ev)[0, 1]) if np.std(X_ev[:, i]) > 1e-12 else 0.0
        try:
            ap = float(average_precision_score(y_ev, X_ev[:, i]))
            auc = float(roc_auc_score(y_ev, X_ev[:, i]))
            # Also check negated direction
            ap_neg = float(average_precision_score(y_ev, -X_ev[:, i]))
            if ap_neg > ap:
                ap = ap_neg
                auc = 1.0 - auc
        except Exception:
            ap, auc = None, None
        shortcuts.append({
            "feature": name,
            "pearson_corr": round(corr, 4),
            "pr_auc": round(ap, 4) if ap is not None else None,
            "roc_auc": round(auc, 4) if auc is not None else None,
            "lift_over_prevalence": round(ap - prevalence, 4) if ap is not None else None,
        })

    # Always-normal baseline
    always_normal = compute_rich_metrics(y_ev, np.zeros_like(y_ev, dtype=float), 0.5)

    # Logistic Regression baseline
    lr = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42).fit(X_tr_s, y_tr)
    p_lr_ev = lr.predict_proba(X_ev_s)[:, 1]
    th_lr, _ = calibrate_threshold_val(y_tr[: min(10000, len(y_tr))], lr.predict_proba(X_tr_s[: min(10000, len(y_tr))])[:, 1])
    lr_metrics = compute_rich_metrics(y_ev, p_lr_ev, th_lr)

    # GST mismatch ablation (remove gst_mismatch_log & gst_mismatch_ratio)
    keep_idx = [i for i, n in enumerate(edge_feat_names) if "gst_mismatch" not in n]
    lr_abl = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42).fit(X_tr_s[:, keep_idx], y_tr)
    p_abl_ev = lr_abl.predict_proba(X_ev_s[:, keep_idx])[:, 1]
    ablation_metrics = compute_rich_metrics(y_ev, p_abl_ev, 0.5)

    # Random Forest baseline
    rf = RandomForestClassifier(n_estimators=60, max_depth=8, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    rf.fit(X_tr[: min(30000, len(X_tr))], y_tr[: min(30000, len(y_tr))])
    p_rf_ev = rf.predict_proba(X_ev)[:, 1]
    rf_metrics = compute_rich_metrics(y_ev, p_rf_ev, 0.5)

    # Label permutation sanity check (should score near random prevalence!)
    rng_p = np.random.RandomState(42)
    y_perm = rng_p.permutation(y_tr)
    lr_perm = LogisticRegression(class_weight="balanced", max_iter=200, random_state=42).fit(X_tr_s, y_perm)
    p_perm_ev = lr_perm.predict_proba(X_ev_s)[:, 1]
    perm_metrics = compute_rich_metrics(y_ev, p_perm_ev, 0.5)

    return {
        "train_datasets": train_ids,
        "eval_datasets": eval_ids,
        "n_train": int(len(X_tr)),
        "n_eval": int(len(X_ev)),
        "eval_prevalence": round(prevalence, 5),
        "single_feature_shortcuts": shortcuts,
        "baselines": {
            "always_normal": always_normal,
            "logistic_regression": lr_metrics,
            "logistic_no_gst_mismatch": ablation_metrics,
            "random_forest": rf_metrics,
            "logistic_permuted_labels": perm_metrics,
        },
        "leakage_checks": {
            "target_cols_excluded": set(NODE_FEATURE_COLS + edge_feat_names).isdisjoint(TARGET_COLUMNS),
            "disjoint_train_eval": set(train_ids).isdisjoint(set(eval_ids)),
            "train_roles_ok": all((get_dataset(d) or {}).get("role") != "test" for d in train_ids),
        },
    }

