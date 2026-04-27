"""Vision Transformer (ViT) encoder for image feature extraction.

Splits images into fixed-size patches, linearly embeds them, adds positional
encodings, and processes through transformer encoder layers. Produces a
sequence of patch embeddings plus a [CLS] token for global image representation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VisionConfig:
    """Configuration for the Vision Transformer encoder.

    Attributes:
        image_size: Input image spatial resolution (square).
        patch_size: Size of each square patch.
        in_channels: Number of input image channels.
        embed_dim: Transformer hidden dimension.
        num_heads: Number of attention heads per layer.
        num_layers: Number of transformer encoder layers.
        mlp_ratio: Expansion ratio for the feed-forward MLP.
        dropout: Dropout probability.
    """

    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.1


class PatchEmbedding(nn.Module):
    """Convert image into a sequence of flattened patch embeddings.

    Uses a single convolution with kernel_size=stride=patch_size to extract
    non-overlapping patches and project them to the embedding dimension.

    Args:
        config: Vision encoder configuration.
    """

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.num_patches = (config.image_size // config.patch_size) ** 2
        self.proj = nn.Conv2d(
            config.in_channels,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract patch embeddings from images.

        Args:
            x: Images of shape (batch, channels, height, width).

        Returns:
            Patch embeddings of shape (batch, num_patches, embed_dim).
        """
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        return x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)


class VisionEncoder(nn.Module):
    """Vision Transformer encoder producing patch-level and global features.

    Prepends a learnable [CLS] token, adds sinusoidal positional embeddings,
    and processes through standard transformer encoder layers.

    Args:
        config: Vision encoder configuration.
    """

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbedding(config)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.randn(1, 1, config.embed_dim) * 0.02)
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches + 1, config.embed_dim) * 0.02
        )
        self.pos_drop = nn.Dropout(config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=int(config.embed_dim * config.mlp_ratio),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.norm = nn.LayerNorm(config.embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images into feature vectors.

        Args:
            images: Batch of images, shape (batch, channels, height, width).

        Returns:
            CLS token features of shape (batch, embed_dim).
        """
        x = self.patch_embed(images)  # (B, N, D)
        B = x.shape[0]

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, D)
        x = self.pos_drop(x + self.pos_embed)

        x = self.encoder(x)
        x = self.norm(x)

        return x[:, 0]  # CLS token output


if __name__ == "__main__":
    config = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    encoder = VisionEncoder(config)
    images = torch.randn(4, 3, 64, 64)
    features = encoder(images)
    print(f"Vision encoder output: {features.shape}")  # (4, 128)
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"Total parameters: {total_params:,}")
