"""
Unified Evaluation Orchestration Script.

Runs:
1. Embedding extraction (if needed or requested)
2. Calibrated Deep Ensemble probe benchmark evaluation on Held-Out Test split
3. Generates high-res confusion matrices, ROC curves, PR curves, and t-SNE visualization
4. Logs comparative summary against previous stages and saves full reports to `evaluation/results/`
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from evaluation.extract_embeddings import main as run_extract_embeddings
from evaluation.linear_probe import run_linear_probe
from evaluation.confusion_matrix import plot_confusion_matrix
from evaluation.roc_curve import plot_roc_curve, plot_precision_recall_curve
from evaluation.embedding_visualization import visualize_embeddings
from utils.logger import setup_logger

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "evaluation" / "results"
EMBEDDING_DIR = ROOT / "evaluation" / "embeddings"


def run_full_evaluation(force_extract: bool = False, pooling: str = "statistical"):
    """
    Run complete evaluation pipeline.
    """
    logger = setup_logger("Full-Evaluation")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    test_emb_p = EMBEDDING_DIR / "test_embeddings.npy"
    if force_extract or not test_emb_p.exists():
        logger.info("Extracting representations...")
        run_extract_embeddings(pooling=pooling)

    # 1. Calibrated Probe Evaluation (Fold-Isolated, OOF-Calibrated)
    metrics = run_linear_probe(level="recording")

    # 2. Visualizations
    test_probs = np.load(RESULTS_DIR / "recording_test_probabilities.npy")
    y_test = np.load(EMBEDDING_DIR / "test_labels.npy")
    test_embs = np.load(EMBEDDING_DIR / "test_embeddings.npy")

    # Save Confusion Matrix for Mode 1 (Standard Threshold 0.50)
    cm_path_std = RESULTS_DIR / "jepa_confusion_matrix.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        cm_path_std,
        title=f"Audio-JEPA Confusion Matrix (Threshold {metrics['threshold_std']:.2f})",
    )
    logger.info(f"Saved Standard Confusion Matrix: {cm_path_std}")

    # Save Confusion Matrix for Mode 4 (High-Precision Triage Point)
    cm_path_hp = RESULTS_DIR / "jepa_confusion_matrix_calibrated.png"
    if "metrics_high_precision" in metrics:
        plot_confusion_matrix(
            metrics["metrics_high_precision"]["confusion_matrix"],
            cm_path_hp,
            title=f"Audio-JEPA Calibrated Confusion Matrix (Threshold {metrics['threshold_precision']:.2f})",
        )
        logger.info(f"Saved Calibrated Confusion Matrix: {cm_path_hp}")

    # ROC and PR Curves
    roc_path = RESULTS_DIR / "jepa_roc_curve.png"
    plot_roc_curve(y_test, test_probs, roc_path, title="Audio-JEPA ROC Curve")
    logger.info(f"Saved ROC Curve: {roc_path}")

    pr_path = RESULTS_DIR / "jepa_pr_curve.png"
    plot_precision_recall_curve(y_test, test_probs, pr_path, title="Audio-JEPA Precision-Recall Curve")
    logger.info(f"Saved PR Curve: {pr_path}")

    # t-SNE Visualization
    tsne_path = RESULTS_DIR / "jepa_tsne.png"
    try:
        visualize_embeddings(test_embs, y_test, tsne_path, method="tsne", title="Audio-JEPA Test Embeddings")
        logger.info(f"Saved t-SNE Plot: {tsne_path}")
    except Exception as e:
        logger.warning(f"t-SNE visualization skipped: {e}")

    logger.info("=" * 70)
    logger.info("EVALUATION PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 70)
    return metrics


if __name__ == "__main__":
    run_full_evaluation()
