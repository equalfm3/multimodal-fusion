"""Cross-attention fusion for combining vision and text representations.

Implements multi-head cross-attention where one modality attends to the other,
enabling fine-grained alignment between image regions and text tokens. Used
as the backbone for VQA and other multi-modal reasoning tasks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CrossAttentionConfig:
    """Configuration for cross-attention fusion.

    Attributes:
        embed_dim: Hidden dimension for queries, keys, and values.
        num_heads: Number of attention heads.
        num_layers: Number of cross-attention layers.
        mlp_ratio: Expansion ratio for the feed-forward MLP.
        dropout: Dropout probability.
    """

    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.1


class CrossAttentionLayer(nn.Module):
    """Single cross-attention layer with residual connections and layer norm.

    Query comes from one modality, key/value from the other. Includes a
    feed-forward network after the attention block.

    Args:
        embed_dim: Hidden dimension.
        num_heads: Number of attention heads.
        mlp_ratio: Feed-forward expansion ratio.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_ff = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply cross-attention from query to context.

        Args:
            query: Query tensor, shape (batch, query_len, embed_dim).
            context: Key/value tensor, shape (batch, context_len, embed_dim).
            context_mask: Padding mask for context, shape (batch, context_len),
                True for positions to ignore.

        Returns:
            Updated query tensor, shape (batch, query_len, embed_dim).
        """
        # Pre-norm cross-attention
        q_normed = self.norm_q(query)
        kv_normed = self.norm_kv(context)
        attn_out, _ = self.cross_attn(
            q_normed, kv_normed, kv_normed, key_padding_mask=context_mask
        )
        query = query + attn_out

        # Pre-norm feed-forward
        query = query + self.ffn(self.norm_ff(query))
        return query


class CrossAttentionFusion(nn.Module):
    """Multi-layer cross-attention fusion module.

    Applies bidirectional cross-attention: text attends to image features,
    then image attends to text features. This enables rich multi-modal
    interaction for downstream tasks like VQA.

    Args:
        config: Cross-attention configuration.
    """

    def __init__(self, config: CrossAttentionConfig) -> None:
        super().__init__()
        self.config = config

        # Text-to-image cross-attention layers
        self.text_to_image_layers = nn.ModuleList([
            CrossAttentionLayer(
                config.embed_dim, config.num_heads, config.mlp_ratio, config.dropout
            )
            for _ in range(config.num_layers)
        ])

        # Image-to-text cross-attention layers
        self.image_to_text_layers = nn.ModuleList([
            CrossAttentionLayer(
                config.embed_dim, config.num_heads, config.mlp_ratio, config.dropout
            )
            for _ in range(config.num_layers)
        ])

        self.output_norm = nn.LayerNorm(config.embed_dim)

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse image and text features via bidirectional cross-attention.

        Args:
            image_features: Image patch features, shape (batch, num_patches, embed_dim).
            text_features: Text token features, shape (batch, seq_len, embed_dim).
            text_mask: Padding mask for text, shape (batch, seq_len), True to ignore.

        Returns:
            Tuple of (fused_image, fused_text) features, same shapes as inputs.
        """
        img = image_features
        txt = text_features

        for t2i_layer, i2t_layer in zip(
            self.text_to_image_layers, self.image_to_text_layers
        ):
            # Text attends to image
            txt = t2i_layer(query=txt, context=img)
            # Image attends to text
            img = i2t_layer(query=img, context=txt, context_mask=text_mask)

        return self.output_norm(img), self.output_norm(txt)


if __name__ == "__main__":
    config = CrossAttentionConfig(embed_dim=128, num_heads=4, num_layers=2)
    fusion = CrossAttentionFusion(config)

    # Simulate ViT patches (64x64 image, 8x8 patches = 64 patches + CLS)
    image_feats = torch.randn(4, 65, 128)
    text_feats = torch.randn(4, 20, 128)
    text_mask = torch.zeros(4, 20, dtype=torch.bool)
    text_mask[:, -3:] = True  # Last 3 tokens are padding

    fused_img, fused_txt = fusion(image_feats, text_feats, text_mask)
    print(f"Fused image features: {fused_img.shape}")  # (4, 65, 128)
    print(f"Fused text features: {fused_txt.shape}")    # (4, 20, 128)
    total_params = sum(p.numel() for p in fusion.parameters())
    print(f"Cross-attention parameters: {total_params:,}")
