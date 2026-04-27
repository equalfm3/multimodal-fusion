"""Visual Question Answering (VQA) with cross-attention fusion.

Combines image features and question text through cross-attention layers,
then classifies the fused representation into answer categories. Supports
both open-ended (classification over answer vocabulary) and multiple-choice
VQA formulations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.encoders.vision import VisionConfig, VisionEncoder
from src.encoders.text import TextConfig, TextEncoder
from src.fusion.cross_attention import CrossAttentionConfig, CrossAttentionFusion


@dataclass
class VQAConfig:
    """Configuration for the VQA model.

    Attributes:
        vision: Vision encoder configuration.
        text: Text encoder configuration.
        fusion: Cross-attention fusion configuration.
        num_answers: Number of answer classes for classification.
        classifier_hidden: Hidden dimension for the answer classifier.
        dropout: Dropout probability for the classifier.
    """

    vision: VisionConfig = None  # type: ignore[assignment]
    text: TextConfig = None  # type: ignore[assignment]
    fusion: CrossAttentionConfig = None  # type: ignore[assignment]
    num_answers: int = 1000
    classifier_hidden: int = 512
    dropout: float = 0.3

    def __post_init__(self) -> None:
        if self.vision is None:
            self.vision = VisionConfig()
        if self.text is None:
            self.text = TextConfig()
        if self.fusion is None:
            self.fusion = CrossAttentionConfig(embed_dim=self.vision.embed_dim)


class VQAModel(nn.Module):
    """Visual Question Answering model with cross-attention fusion.

    Architecture:
    1. Encode image with ViT (produces patch-level features)
    2. Encode question with text transformer
    3. Fuse via bidirectional cross-attention
    4. Pool fused features and classify into answer space

    Args:
        config: VQA model configuration.
    """

    def __init__(self, config: VQAConfig) -> None:
        super().__init__()
        self.config = config
        self.vision_encoder = VisionEncoder(config.vision)
        self.text_encoder = TextEncoder(config.text)

        # Project encoders to fusion dimension if needed
        embed_dim = config.fusion.embed_dim
        self.vision_proj = nn.Linear(config.vision.embed_dim, embed_dim)
        self.text_proj = nn.Linear(config.text.embed_dim, embed_dim)

        self.fusion = CrossAttentionFusion(config.fusion)

        # Answer classifier: pool fused features -> MLP -> answer logits
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, config.classifier_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.classifier_hidden),
            nn.Linear(config.classifier_hidden, config.num_answers),
        )

    def _get_patch_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract patch-level features (not just CLS) from vision encoder.

        Args:
            images: Batch of images, shape (batch, C, H, W).

        Returns:
            Patch features including CLS, shape (batch, num_patches+1, embed_dim).
        """
        x = self.vision_encoder.patch_embed(images)
        B = x.shape[0]
        cls_tokens = self.vision_encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.vision_encoder.pos_drop(x + self.vision_encoder.pos_embed)
        x = self.vision_encoder.encoder(x)
        return self.vision_encoder.norm(x)

    def _get_token_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extract token-level features from text encoder.

        Args:
            input_ids: Token IDs, shape (batch, seq_len).
            attention_mask: Padding mask, shape (batch, seq_len).

        Returns:
            Token features, shape (batch, seq_len, embed_dim).
        """
        x = self.text_encoder.token_embed(input_ids)
        x = self.text_encoder.pos_encoding(x)
        x = self.text_encoder.embed_drop(x)
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0
        x = self.text_encoder.encoder(x, src_key_padding_mask=src_key_padding_mask)
        return self.text_encoder.norm(x)

    def forward(
        self,
        images: torch.Tensor,
        question_ids: torch.Tensor,
        question_mask: torch.Tensor | None = None,
        answer_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass for VQA.

        Args:
            images: Batch of images, shape (batch, C, H, W).
            question_ids: Question token IDs, shape (batch, seq_len).
            question_mask: Question padding mask, shape (batch, seq_len).
            answer_labels: Ground-truth answer indices, shape (batch,).

        Returns:
            Dictionary with 'logits' and optionally 'loss'.
        """
        # Get sequence-level features from both encoders
        image_feats = self._get_patch_features(images)
        text_feats = self._get_token_features(question_ids, question_mask)

        # Project to fusion dimension
        image_feats = self.vision_proj(image_feats)
        text_feats = self.text_proj(text_feats)

        # Cross-attention fusion
        text_padding = None
        if question_mask is not None:
            text_padding = question_mask == 0
        fused_img, fused_txt = self.fusion(image_feats, text_feats, text_padding)

        # Pool: mean of image CLS + mean of text tokens
        img_pooled = fused_img[:, 0]  # CLS token
        txt_pooled = fused_txt.mean(dim=1)  # Mean pool text

        # Classify
        combined = torch.cat([img_pooled, txt_pooled], dim=-1)
        logits = self.classifier(combined)

        result: dict[str, torch.Tensor] = {"logits": logits}
        if answer_labels is not None:
            result["loss"] = F.cross_entropy(logits, answer_labels)

        return result


if __name__ == "__main__":
    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    fusion_cfg = CrossAttentionConfig(embed_dim=128, num_heads=4, num_layers=2)
    vqa_cfg = VQAConfig(vision=vision_cfg, text=text_cfg, fusion=fusion_cfg, num_answers=100)

    model = VQAModel(vqa_cfg)
    images = torch.randn(4, 3, 64, 64)
    questions = torch.randint(1, 5000, (4, 20))
    q_mask = torch.ones(4, 20)
    labels = torch.randint(0, 100, (4,))

    output = model(images, questions, q_mask, labels)
    print(f"VQA logits: {output['logits'].shape}")  # (4, 100)
    print(f"VQA loss: {output['loss'].item():.4f}")
    predicted = output["logits"].argmax(dim=-1)
    print(f"Predicted answers: {predicted.tolist()}")
