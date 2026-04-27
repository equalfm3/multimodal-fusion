"""Transformer-based text encoder for multi-modal learning.

Embeds token sequences, adds positional encodings, and processes through
causal transformer layers. Produces a fixed-size text representation by
taking the [EOS] token embedding (last non-padding position).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TextConfig:
    """Configuration for the text encoder.

    Attributes:
        vocab_size: Size of the token vocabulary.
        max_seq_len: Maximum input sequence length.
        embed_dim: Transformer hidden dimension.
        num_heads: Number of attention heads per layer.
        num_layers: Number of transformer encoder layers.
        mlp_ratio: Expansion ratio for the feed-forward MLP.
        dropout: Dropout probability.
        pad_token_id: Token ID used for padding.
    """

    vocab_size: int = 10000
    max_seq_len: int = 128
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    pad_token_id: int = 0


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding.

    Generates position-dependent signals using sine and cosine functions
    at different frequencies, following the original Transformer paper.

    Args:
        embed_dim: Embedding dimension.
        max_len: Maximum sequence length.
    """

    def __init__(self, embed_dim: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float) * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings.

        Args:
            x: Token embeddings of shape (batch, seq_len, embed_dim).

        Returns:
            Position-encoded embeddings, same shape as input.
        """
        return x + self.pe[:, : x.size(1)]


class TextEncoder(nn.Module):
    """Transformer text encoder for multi-modal contrastive learning.

    Uses bidirectional attention (no causal mask) since the full text is
    available at encoding time. The [EOS] token position provides the
    global text representation.

    Args:
        config: Text encoder configuration.
    """

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.embed_dim, padding_idx=config.pad_token_id)
        self.pos_encoding = SinusoidalPositionalEncoding(config.embed_dim, config.max_seq_len)
        self.embed_drop = nn.Dropout(config.dropout)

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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode text tokens into a fixed-size representation.

        Args:
            input_ids: Token IDs of shape (batch, seq_len).
            attention_mask: Binary mask of shape (batch, seq_len), 1 for real
                tokens, 0 for padding. If None, no masking is applied.

        Returns:
            Text features of shape (batch, embed_dim), taken from the last
            non-padding token position (EOS token).
        """
        x = self.token_embed(input_ids)
        x = self.pos_encoding(x)
        x = self.embed_drop(x)

        # Convert padding mask to transformer format (True = ignore)
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0

        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.norm(x)

        # Extract EOS token: last non-padding position per sequence
        if attention_mask is not None:
            seq_lengths = attention_mask.sum(dim=1).long() - 1  # (B,)
            eos_features = x[torch.arange(x.size(0), device=x.device), seq_lengths]
        else:
            eos_features = x[:, -1]  # Last position if no mask

        return eos_features


if __name__ == "__main__":
    config = TextConfig(vocab_size=5000, max_seq_len=64, embed_dim=128, num_heads=4, num_layers=2)
    encoder = TextEncoder(config)
    tokens = torch.randint(1, 5000, (4, 32))
    mask = torch.ones(4, 32)
    mask[:, -5:] = 0  # Simulate padding
    features = encoder(tokens, mask)
    print(f"Text encoder output: {features.shape}")  # (4, 128)
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"Total parameters: {total_params:,}")
