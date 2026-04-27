"""Projection heads for mapping encoder outputs to a shared embedding space.

CLIP-style contrastive learning requires vision and text features to live in
the same normalized embedding space. Projection heads are lightweight MLPs
that map encoder outputs to this shared space with L2 normalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ProjectionConfig:
    """Configuration for projection heads.

    Attributes:
        input_dim: Dimension of encoder output features.
        projection_dim: Dimension of the shared embedding space.
        hidden_dim: Hidden layer dimension (0 = linear projection only).
        dropout: Dropout probability.
    """

    input_dim: int = 256
    projection_dim: int = 128
    hidden_dim: int = 0
    dropout: float = 0.1


class ProjectionHead(nn.Module):
    """MLP projection head mapping features to a shared embedding space.

    Supports both linear (single layer) and non-linear (two-layer MLP)
    projections. Output is always L2-normalized for cosine similarity.

    Args:
        config: Projection head configuration.
    """

    def __init__(self, config: ProjectionConfig) -> None:
        super().__init__()
        self.config = config

        if config.hidden_dim > 0:
            self.projection = nn.Sequential(
                nn.Linear(config.input_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.projection_dim),
            )
        else:
            self.projection = nn.Linear(config.input_dim, config.projection_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize projection weights with small normal distribution."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Project features to the shared embedding space.

        Args:
            features: Encoder output of shape (batch, input_dim).
            normalize: Whether to L2-normalize the output.

        Returns:
            Projected features of shape (batch, projection_dim).
        """
        projected = self.projection(features)
        if normalize:
            projected = F.normalize(projected, p=2, dim=-1)
        return projected


class DualProjection(nn.Module):
    """Paired projection heads for vision and text encoders.

    Creates two separate projection heads that map vision and text features
    into the same shared embedding space for contrastive learning.

    Args:
        vision_dim: Dimension of vision encoder output.
        text_dim: Dimension of text encoder output.
        projection_dim: Dimension of the shared embedding space.
        hidden_dim: Hidden layer dimension for both heads.
    """

    def __init__(
        self,
        vision_dim: int = 256,
        text_dim: int = 256,
        projection_dim: int = 128,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.vision_proj = ProjectionHead(
            ProjectionConfig(vision_dim, projection_dim, hidden_dim)
        )
        self.text_proj = ProjectionHead(
            ProjectionConfig(text_dim, projection_dim, hidden_dim)
        )

    def forward(
        self,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project both modalities into the shared space.

        Args:
            vision_features: Vision encoder output, shape (batch, vision_dim).
            text_features: Text encoder output, shape (batch, text_dim).

        Returns:
            Tuple of (vision_embeddings, text_embeddings), each of shape
            (batch, projection_dim), L2-normalized.
        """
        v_embed = self.vision_proj(vision_features)
        t_embed = self.text_proj(text_features)
        return v_embed, t_embed


if __name__ == "__main__":
    # Linear projection
    linear_cfg = ProjectionConfig(input_dim=256, projection_dim=128)
    linear_proj = ProjectionHead(linear_cfg)
    x = torch.randn(4, 256)
    out = linear_proj(x)
    print(f"Linear projection: {x.shape} -> {out.shape}")
    norms = out.norm(dim=-1)
    print(f"Output norms (should be ~1.0): {norms.tolist()}")

    # Dual projection for CLIP
    dual = DualProjection(vision_dim=256, text_dim=128, projection_dim=64, hidden_dim=128)
    v_feat = torch.randn(4, 256)
    t_feat = torch.randn(4, 128)
    v_emb, t_emb = dual(v_feat, t_feat)
    print(f"\nDual projection: vision {v_emb.shape}, text {t_emb.shape}")
    similarity = v_emb @ t_emb.T
    print(f"Cosine similarity matrix shape: {similarity.shape}")
