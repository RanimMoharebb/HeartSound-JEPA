"""
train_classifier.py — Stage 3: Downstream Logistic Regression Classifier

Heart Sound Classification: Normal (0) vs Abnormal (1)

This stage is intentionally lightweight:
  • The heavy lifting was done in Stages 1 & 2 — the encoder already learned
    rich representations from contrastive learning.
  • A simple linear probe (Logistic Regression) on top of frozen embeddings
    is the gold-standard evaluation for self-supervised representations.
  • If the embeddings are good, LR alone gives excellent results.

Metrics reported:
  • Accuracy  — overall correct predictions
  • F1-Macro  — equally weights Normal and Abnormal classes (handles imbalance)
  • ROC-AUC   — discrimination ability across all thresholds
  • Sensitivity (Recall for Abnormal) — critical for medical: don't miss disease
  • Specificity (Recall for Normal)   — don't over-diagnose
"""

import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

PROCESSED_DATA_DIR = "./processed_supcon"


def main():
    # ── Check all embedding files exist ──────────────────────────────────────
    paths = {
        "train_embeddings": os.path.join(PROCESSED_DATA_DIR, "train_embeddings.npy"),
        "train_labels"    : os.path.join(PROCESSED_DATA_DIR, "train_labels.npy"),
        "test_embeddings" : os.path.join(PROCESSED_DATA_DIR, "test_embeddings.npy"),
        "test_labels"     : os.path.join(PROCESSED_DATA_DIR, "test_labels.npy"),
    }
    for name, p in paths.items():
        if not os.path.exists(p):
            print(f"Error: '{p}' not found. Run run_supcon.py first.")
            return

    # ── Load embeddings ───────────────────────────────────────────────────────
    # These were split at RECORDING level inside run_supcon.py — zero leakage.
    X_train = np.load(paths["train_embeddings"])
    y_train = np.load(paths["train_labels"])
    X_test  = np.load(paths["test_embeddings"])
    y_test  = np.load(paths["test_labels"])

    print("=" * 55)
    print("  STAGE 3: Downstream Classifier — Heart Sound")
    print("           Normal (0) vs Abnormal (1)")
    print("=" * 55)
    print(f"\nEmbedding dim : {X_train.shape[1]}")
    print(f"Train windows : {X_train.shape[0]:,}  "
          f"(Normal: {(y_train==0).sum():,}, Abnormal: {(y_train==1).sum():,})")
    print(f"Test  windows : {X_test.shape[0]:,}  "
          f"(Normal: {(y_test==0).sum():,},  Abnormal: {(y_test==1).sum():,})")

    # ── Train: StandardScaler → Logistic Regression ──────────────────────────
    # StandardScaler is important here: even though embeddings are L2-normalised
    # inside the encoder, the raw encoder output (used for embedding extraction)
    # is not normalised — scaling ensures LR converges properly.
    print("\nTraining Logistic Regression probe...")

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr",     LogisticRegression(
            max_iter      = 2000,
            class_weight  = "balanced",   # handles Normal/Abnormal imbalance
            solver        = "lbfgs",
            C             = 1.0,
            random_state  = 42,
        )),
    ])
    clf.fit(X_train, y_train)

    # ── Predict ───────────────────────────────────────────────────────────────
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]   # probability of Abnormal

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average="macro")

    try:
        auc = roc_auc_score(y_test, probs)
    except Exception as e:
        auc = float("nan")
        print(f"Warning: ROC-AUC failed ({e})")

    cm          = confusion_matrix(y_test, preds)   # [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # Recall (Abnormal)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")  # Recall (Normal)

    # ── Report ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  FINAL RESULTS  (recording-level clean test split)")
    print("=" * 55)
    print(f"  Accuracy    : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  F1-Macro    : {f1:.4f}")
    print(f"  ROC-AUC     : {auc:.4f}")
    print(f"  Sensitivity : {sensitivity:.4f}  (Abnormal recall — miss rate: {1-sensitivity:.4f})")
    print(f"  Specificity : {specificity:.4f}  (Normal recall)")
    print("=" * 55)

    print("\nConfusion Matrix:")
    print(f"              Predicted Normal  Predicted Abnormal")
    print(f"  True Normal      {tn:>6}              {fp:>6}")
    print(f"  True Abnormal    {fn:>6}              {tp:>6}")

    print("\nPer-class report:")
    print(classification_report(y_test, preds, target_names=["Normal", "Abnormal"]))


if __name__ == "__main__":
    main()