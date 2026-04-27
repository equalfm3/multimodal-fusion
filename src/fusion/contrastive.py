"""CLIP-style contrastive learning with symmetric InfoNCE loss.

Trains vision and text encoders jointly by maximizing cosine similarity
between matched image-text pairs while minimizing similarity for unmatched
pairs. Uses a learnable temperature parameter to scale the logits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoders.vision import VisionConfig, VisionEncoder
from src.encoders.text import TextConfig, TextEncoder
from src.encoders.projection import DualProjection


@dataclass
class CLIPConfig:
    """Configuration for the CLIP model.

    Attributes:
        vision: Vision encoder configuration.
        text: Text encoder configuration.
        projection_dim: Shared embedding space dimension.
        hidden_dim: Projection head hidden dimension.
        init_temperature: Initial value for the learnable temperature.
        max_temperature: Upper bound for temperature clamping.
    """

    vision: VisionConfig = None  # type: ignore[assignment]
    text: TextConfig = None  # type: ignore[assignment]
    projection_dim: int = 128
    hidden_dim: int = 256
    init_temperature: float = 0.07
    max_temperature: float = 100.0

    def __post_init__(self) -> None:
        if self.vision is None:
            self.vision = VisionConfig()
        if self.text is None:
            self.text = TextConfig()


class CLIPModel(nn.Module):
    """CLIP-style contrastive model with dual encoders.

    Encodes images and text into a shared embedding space and computes
    symmetric contrastive loss (InfoNCE) over the batch.

    Args:
        config: CLIP model configuration.
    """

    def __init__(self, config: CLIPConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_encoder = VisionEncoder(config.vision)
        self.text_encoder = TextEncoder(config.text)
        self.projection = DualProjection(
            vision_dim=config.vision.embed_dim,
            text_dim=config.text.embed_dim,
            projection_dim=config.projection_dim,
            hidden_dim=config.hidden_dim,
        )
        # Learnable temperature (log-parameterized for stability)
        self.log_temperature = nn.Parameter(
            torch.tensor(1.0 / config.init_temperature).log()
        )

    @property
    def temperature(self) -> torch.Tensor:
        """Current temperature value, clamped for stability."""
        return self.log_temperature.exp().clamp(max=self.config.max_temperature)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to the shared embedding space.

        Args:
            images: Batch of images, shape (batch, C, H, W).

        Returns:
            Normalized image embeddings, shape (batch, projection_dim).
        """
        features = self.vision_encoder(images)
        return self.projection.vision_proj(features)

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode text to the shared embedding space.

        Args:
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Padding mask, shape (batch, seq_len).

        Returns:
            Normalized text embeddings, shape (batch, projection_dim).
        """
        features = self.text_encoder(input_ids, attention_mask)
        return self.projection.text_proj(features)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute contrastive loss for a batch of image-text pairs.

        Args:
            images: Batch of images, shape (batch, C, H, W).
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Padding mask, shape (batch, seq_len).

        Returns:
            Dictionary with 'loss', 'image_embeds', 'text_embeds', and
            'logits_per_image' / 'logits_per_text'.
        """
        image_embeds = self.encode_image(images)
        text_embeds = self.encode_text(input_ids, attention_mask)

        # Scaled cosine similarity
        logits_per_image = image_embeds @ text_embeds.T * self.temperature
        logits_per_text = logits_per_image.T

        # Symmetric cross-entropy loss (InfoNCE)
        labels = torch.arange(len(images), device=images.device)
        loss_i2t = F.cross_entropy(logits_per_image, labels)
        loss_t2i = F.cross_entropy(logits_per_text, labels)
        loss = (loss_i2t + loss_t2i) / 2.0

        return {
            "loss": loss,
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
            "logits_per_image": logits_per_image,
            "logits_per_text": logits_per_text,
        }


if __name__ == "__main__":
    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    clip_cfg = CLIPConfig(vision=vision_cfg, text=text_cfg, projection_dim=64, hidden_dim=128)

    model = CLIPModel(clip_cfg)
    images = torch.randn(8, 3, 64, 64)
    tokens = torch.randint(1, 5000, (8, 32))
    mask = torch.ones(8, 32)

    output = model(images, tokens, mask)
    print(f"Contrastive loss: {output['loss'].item():.4f}")
    print(f"Image embeddings: {output['image_embeds'].shape}")
    print(f"Text embeddings: {output['text_embeds'].shape}")
    print(f"Temperature: {model.temperature.item():.4f}")
