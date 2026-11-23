"""
Embedding Space 2D Visualization (t-SNE & PCA).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


def visualize_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path,
    method: str = "tsne",
    title: str = "Audio-JEPA Embedding Space",
) -> Path:
    """
    Project high-dimensional representations to 2D using t-SNE or PCA.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if method.lower() == "tsne":
        reducer = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
        pts = reducer.fit_transform(embeddings)
    else:
        reducer = PCA(n_components=2, random_state=42)
        pts = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)

    norm_mask = labels == 0
    abnorm_mask = labels == 1

    ax.scatter(pts[norm_mask, 0], pts[norm_mask, 1], c="#2ca02c", label="Normal (0)", alpha=0.7, s=28, edgecolors="none")
    ax.scatter(pts[abnorm_mask, 0], pts[abnorm_mask, 1], c="#d62728", label="Abnormal (1)", alpha=0.7, s=28, edgecolors="none")

    ax.set_title(f"{title} ({method.upper()})", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Component 1", fontsize=11)
    ax.set_ylabel("Component 2", fontsize=11)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close()
    return out_p
