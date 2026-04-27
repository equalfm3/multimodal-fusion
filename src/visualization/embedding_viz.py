"""t-SNE visualization of multi-modal embedding spaces.

Visualizes how image and text embeddings cluster in the shared CLIP space.
Matched image-text pairs should appear close together, while unrelated
pairs should be far apart. Supports both 2D and 3D t-SNE projections.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

try:
    from sklearn.manifold import TSNE
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@dataclass
class VizConfig:
    """Configuration for embedding visualization.

    Attributes:
        perplexity: t-SNE perplexity parameter (controls neighborhood size).
        n_iter: Number of t-SNE optimization iterations.
        random_state: Random seed for reproducibility.
        figsize: Figure size as (width, height).
        point_size: Scatter plot point size.
        alpha: Point transparency.
        save_path: Path to save the figure (None = show interactively).
    """

    perplexity: float = 30.0
    n_iter: int = 1000
    random_state: int = 42
    figsize: tuple[int, int] = (12, 8)
    point_size: int = 60
    alpha: float = 0.7
    save_path: str | None = None


@torch.no_grad()
def extract_embeddings(
    clip_model: nn.Module,
    images: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract image and text embeddings from a CLIP model.

    Args:
        clip_model: Trained CLIPModel instance.
        images: Batch of images, shape (N, C, H, W).
        input_ids: Text token IDs, shape (N, seq_len).
        attention_mask: Text padding mask, shape (N, seq_len).

    Returns:
        Tuple of (image_embeddings, text_embeddings) as numpy arrays,
        each of shape (N, projection_dim).
    """
    clip_model.eval()
    image_embeds = clip_model.encode_image(images).cpu().numpy()
    text_embeds = clip_model.encode_text(input_ids, attention_mask).cpu().numpy()
    return image_embeds, text_embeds


def compute_tsne(
    embeddings: np.ndarray,
    config: VizConfig | None = None,
    n_components: int = 2,
) -> np.ndarray:
    """Compute t-SNE projection of embeddings.

    Args:
        embeddings: High-dimensional embeddings, shape (N, D).
        config: Visualization configuration.
        n_components: Number of output dimensions (2 or 3).

    Returns:
        t-SNE projected coordinates, shape (N, n_components).
    """
    if not HAS_SKLEARN:
        raise ImportError("scikit-learn is required for t-SNE. Install with: pip install scikit-learn")

    cfg = config or VizConfig()
    perplexity = min(cfg.perplexity, len(embeddings) - 1)

    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        n_iter=cfg.n_iter,
        random_state=cfg.random_state,
        init="pca",
        learning_rate="auto",
    )
    return tsne.fit_transform(embeddings)


def plot_multimodal_embeddings(
    image_embeds: np.ndarray,
    text_embeds: np.ndarray,
    labels: list[str] | None = None,
    config: VizConfig | None = None,
) -> None:
    """Plot t-SNE visualization of image and text embeddings.

    Shows image embeddings as circles and text embeddings as triangles.
    Matched pairs share the same color. Draws lines between matched pairs.

    Args:
        image_embeds: Image embeddings, shape (N, D).
        text_embeds: Text embeddings, shape (N, D).
        labels: Optional labels for each pair.
        config: Visualization configuration.
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for plotting. Install with: pip install matplotlib")

    cfg = config or VizConfig()
    N = len(image_embeds)

    # Combine and project
    combined = np.concatenate([image_embeds, text_embeds], axis=0)
    projected = compute_tsne(combined, cfg)
    img_proj = projected[:N]
    txt_proj = projected[N:]

    # Color map for pairs
    colors = plt.cm.tab20(np.linspace(0, 1, min(N, 20)))
    if N > 20:
        colors = plt.cm.hsv(np.linspace(0, 0.9, N))

    fig, ax = plt.subplots(figsize=cfg.figsize)

    for i in range(N):
        color = colors[i % len(colors)]
        # Draw connecting line
        ax.plot(
            [img_proj[i, 0], txt_proj[i, 0]],
            [img_proj[i, 1], txt_proj[i, 1]],
            color=color, alpha=0.3, linewidth=0.8,
        )
        # Image embedding (circle)
        ax.scatter(
            img_proj[i, 0], img_proj[i, 1],
            c=[color], marker="o", s=cfg.point_size, alpha=cfg.alpha,
            edgecolors="black", linewidths=0.5,
        )
        # Text embedding (triangle)
        ax.scatter(
            txt_proj[i, 0], txt_proj[i, 1],
            c=[color], marker="^", s=cfg.point_size, alpha=cfg.alpha,
            edgecolors="black", linewidths=0.5,
        )

    # Legend
    img_patch = mpatches.Patch(color="steelblue", label="Image embeddings (●)")
    txt_patch = mpatches.Patch(color="coral", label="Text embeddings (▲)")
    ax.legend(handles=[img_patch, txt_patch], loc="upper right", fontsize=10)

    ax.set_title("Multi-Modal Embedding Space (t-SNE)", fontsize=14)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if cfg.save_path:
        plt.savefig(cfg.save_path, dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {cfg.save_path}")
    else:
        plt.show()


def compute_alignment_score(
    image_embeds: np.ndarray,
    text_embeds: np.ndarray,
) -> dict[str, float]:
    """Compute alignment metrics between image and text embeddings.

    Args:
        image_embeds: Image embeddings, shape (N, D).
        text_embeds: Text embeddings, shape (N, D).

    Returns:
        Dictionary with alignment metrics:
        - mean_pair_similarity: Average cosine similarity of matched pairs.
        - mean_cross_similarity: Average cosine similarity of unmatched pairs.
        - alignment_gap: Difference between matched and unmatched similarity.
    """
    # Normalize
    img_norm = image_embeds / (np.linalg.norm(image_embeds, axis=1, keepdims=True) + 1e-8)
    txt_norm = text_embeds / (np.linalg.norm(text_embeds, axis=1, keepdims=True) + 1e-8)

    # Similarity matrix
    sim_matrix = img_norm @ txt_norm.T

    # Matched pairs (diagonal)
    pair_sim = np.diag(sim_matrix).mean()

    # Unmatched pairs (off-diagonal)
    mask = ~np.eye(len(sim_matrix), dtype=bool)
    cross_sim = sim_matrix[mask].mean()

    return {
        "mean_pair_similarity": float(pair_sim),
        "mean_cross_similarity": float(cross_sim),
        "alignment_gap": float(pair_sim - cross_sim),
    }


if __name__ == "__main__":
    from src.encoders.vision import VisionConfig
    from src.encoders.text import TextConfig
    from src.fusion.contrastive import CLIPConfig, CLIPModel

    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    clip_cfg = CLIPConfig(vision=vision_cfg, text=text_cfg, projection_dim=64, hidden_dim=128)

    model = CLIPModel(clip_cfg)
    images = torch.randn(16, 3, 64, 64)
    tokens = torch.randint(1, 5000, (16, 32))
    mask = torch.ones(16, 32)

    img_emb, txt_emb = extract_embeddings(model, images, tokens, mask)
    print(f"Image embeddings: {img_emb.shape}")
    print(f"Text embeddings: {txt_emb.shape}")

    metrics = compute_alignment_score(img_emb, txt_emb)
    print(f"\nAlignment metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    if HAS_SKLEARN and HAS_MATPLOTLIB:
        plot_multimodal_embeddings(
            img_emb, txt_emb,
            config=VizConfig(save_path="embedding_viz.png", perplexity=5.0),
        )
    else:
        print("\nSkipping plot (install scikit-learn and matplotlib for visualization)")
