"""
Centralized Heart Sound Classification Metrics.

Strictly preserves all evaluation metrics from baseline repositories:
- Accuracy
- Balanced Accuracy
- Precision
- Sensitivity / Recall (Abnormal class detection)
- Specificity (Normal class detection)
- F1-Macro & F1-Weighted
- ROC-AUC
- Confusion Matrix (TN, FP, FN, TP)
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | list[float] | None = None,
) -> Dict[str, Any]:
    """
    Compute full suite of classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground truth integer labels (0=Normal, 1=Abnormal)
    y_pred : array-like
        Predicted integer labels (0=Normal, 1=Abnormal)
    y_prob : array-like, optional
        Predicted probability of Abnormal class (1)

    Returns
    -------
    dict with all metrics
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_bin = f1_score(y_true, y_pred, average="binary", zero_division=0)

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            auc = float("nan")
    else:
        auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "precision": float(prec),
        "recall": float(rec),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1_macro": float(f1_mac),
        "f1_binary": float(f1_bin),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_samples": int(len(y_true)),
        "normal_samples": int((y_true == 0).sum()),
        "abnormal_samples": int((y_true == 1).sum()),
    }


def format_metrics_report(metrics: Dict[str, Any], title: str = "Evaluation Results") -> str:
    """Format metrics into a clear readable summary text."""
    cm = metrics["confusion_matrix"]
    tn, fp, fn, tp = metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]

    lines = [
        "=" * 60,
        f"  {title}",
        "=" * 60,
        f"  Total Samples     : {metrics['total_samples']} (Normal: {metrics['normal_samples']}, Abnormal: {metrics['abnormal_samples']})",
        "-" * 60,
        f"  Accuracy          : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)",
        f"  Balanced Accuracy : {metrics['balanced_accuracy']:.4f}",
        f"  F1-Score (Macro)  : {metrics['f1_macro']:.4f}",
        f"  ROC-AUC           : {metrics['roc_auc']:.4f}",
        f"  Sensitivity       : {metrics['sensitivity']:.4f}  (Abnormal recall: {metrics['sensitivity']*100:.2f}%)",
        f"  Specificity       : {metrics['specificity']:.4f}  (Normal recall:   {metrics['specificity']*100:.2f}%)",
        f"  Precision         : {metrics['precision']:.4f}",
        "=" * 60,
        "  Confusion Matrix:",
        f"                    Pred Normal    Pred Abnormal",
        f"    True Normal   :   {tn:>6d}         {fp:>6d}",
        f"    True Abnormal :   {fn:>6d}         {tp:>6d}",
        "=" * 60,
    ]
    return "\n".join(lines)
