"""Image captioning decoder with cross-attention to visual features.

Autoregressive transformer decoder that generates text captions conditioned
on image features. Uses causal self-attention within the text sequence and
cross-attention to attend to image patch embeddings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CaptioningConfig:
    """Configuration for the captioning decoder.

    Attributes:
        vocab_size: Output vocabulary size.
        embed_dim: Decoder hidden dimension.
        num_heads: Number of attention heads.
        num_layers: Number of decoder layers.
        max_seq_len: Maximum caption length.
        mlp_ratio: Feed-forward expansion ratio.
        dropout: Dropout probability.
        bos_token_id: Beginning-of-sequence token ID.
        eos_token_id: End-of-sequence token ID.
        pad_token_id: Padding token ID.
    """

    vocab_size: int = 10000
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    max_seq_len: int = 64
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0


class CaptioningDecoder(nn.Module):
    """Autoregressive decoder for image captioning.

    Generates captions token-by-token, attending to image features via
    cross-attention at each layer. Uses causal masking to prevent the
    decoder from seeing future tokens.

    Args:
        config: Captioning decoder configuration.
    """

    def __init__(self, config: CaptioningConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(
            config.vocab_size, config.embed_dim, padding_idx=config.pad_token_id
        )
        self.pos_embed = nn.Embedding(config.max_seq_len, config.embed_dim)
        self.embed_drop = nn.Dropout(config.dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=int(config.embed_dim * config.mlp_ratio),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=config.num_layers)
        self.norm = nn.LayerNorm(config.embed_dim)
        self.output_proj = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # Tie input and output embeddings
        self.output_proj.weight = self.token_embed.weight

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create a causal attention mask for autoregressive decoding.

        Args:
            seq_len: Length of the target sequence.
            device: Device to create the mask on.

        Returns:
            Causal mask of shape (seq_len, seq_len), with -inf for future positions.
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def forward(
        self,
        image_features: torch.Tensor,
        caption_ids: torch.Tensor,
        caption_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute next-token logits for teacher-forced captioning.

        Args:
            image_features: Encoded image patches, shape (batch, num_patches, embed_dim).
            caption_ids: Caption token IDs, shape (batch, seq_len).
            caption_mask: Padding mask for captions, shape (batch, seq_len),
                1 for real tokens, 0 for padding.

        Returns:
            Logits over vocabulary, shape (batch, seq_len, vocab_size).
        """
        B, T = caption_ids.shape
        positions = torch.arange(T, device=caption_ids.device).unsqueeze(0)

        x = self.token_embed(caption_ids) + self.pos_embed(positions)
        x = self.embed_drop(x)

        causal_mask = self._generate_causal_mask(T, caption_ids.device)
        tgt_key_padding_mask = None
        if caption_mask is not None:
            tgt_key_padding_mask = caption_mask == 0

        x = self.decoder(
            tgt=x,
            memory=image_features,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        x = self.norm(x)
        return self.output_proj(x)

    @torch.no_grad()
    def generate(
        self,
        image_features: torch.Tensor,
        max_length: int = 32,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressively generate captions from image features.

        Args:
            image_features: Encoded image patches, shape (batch, num_patches, embed_dim).
            max_length: Maximum number of tokens to generate.
            temperature: Sampling temperature (1.0 = no scaling).

        Returns:
            Generated token IDs, shape (batch, generated_length).
        """
        B = image_features.size(0)
        device = image_features.device

        # Start with BOS token
        generated = torch.full((B, 1), self.config.bos_token_id, dtype=torch.long, device=device)

        for _ in range(max_length - 1):
            logits = self.forward(image_features, generated)
            next_logits = logits[:, -1, :] / temperature
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

            # Stop if all sequences have generated EOS
            if (next_token == self.config.eos_token_id).all():
                break

        return generated


if __name__ == "__main__":
    config = CaptioningConfig(vocab_size=5000, embed_dim=128, num_heads=4, num_layers=2, max_seq_len=32)
    decoder = CaptioningDecoder(config)

    # Simulate image features from ViT
    image_feats = torch.randn(4, 65, 128)
    caption_ids = torch.randint(3, 5000, (4, 20))
    caption_ids[:, 0] = config.bos_token_id
    caption_mask = torch.ones(4, 20)

    # Teacher-forced forward pass
    logits = decoder(image_feats, caption_ids, caption_mask)
    print(f"Captioning logits: {logits.shape}")  # (4, 20, 5000)

    # Autoregressive generation
    generated = decoder.generate(image_feats, max_length=15)
    print(f"Generated captions: {generated.shape}")  # (4, <=15)
    print(f"Sample tokens: {generated[0].tolist()}")
