"""Image-text retrieval using CLIP embeddings.

Supports both image-to-text retrieval (find captions for an image) and
text-to-image retrieval (find images for a query). Uses cosine similarity
in the shared CLIP embedding space with efficient batch computation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RetrievalConfig:
    """Configuration for image-text retrieval.

    Attributes:
        top_k: Number of results to return per query.
        batch_size: Batch size for encoding large galleries.
    """

    top_k: int = 10
    batch_size: int = 64


class ImageTextRetriever:
    """Bi-directional image-text retrieval using CLIP embeddings.

    Pre-computes embeddings for a gallery of images and/or texts, then
    retrieves the most similar items for a given query.

    Args:
        clip_model: A trained CLIPModel instance.
        config: Retrieval configuration.
    """

    def __init__(self, clip_model: nn.Module, config: RetrievalConfig | None = None) -> None:
        self.model = clip_model
        self.config = config or RetrievalConfig()
        self._image_embeds: torch.Tensor | None = None
        self._text_embeds: torch.Tensor | None = None
        self._image_ids: list[int] = []
        self._text_ids: list[int] = []

    @torch.no_grad()
    def index_images(self, images: torch.Tensor) -> None:
        """Pre-compute and store image embeddings for the gallery.

        Args:
            images: Gallery images, shape (num_images, C, H, W).
        """
        self.model.eval()
        all_embeds = []
        for i in range(0, len(images), self.config.batch_size):
            batch = images[i : i + self.config.batch_size]
            embeds = self.model.encode_image(batch)
            all_embeds.append(embeds)
        self._image_embeds = torch.cat(all_embeds, dim=0)
        self._image_ids = list(range(len(images)))

    @torch.no_grad()
    def index_texts(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> None:
        """Pre-compute and store text embeddings for the gallery.

        Args:
            input_ids: Gallery text token IDs, shape (num_texts, seq_len).
            attention_mask: Padding mask, shape (num_texts, seq_len).
        """
        self.model.eval()
        all_embeds = []
        for i in range(0, len(input_ids), self.config.batch_size):
            batch_ids = input_ids[i : i + self.config.batch_size]
            batch_mask = None
            if attention_mask is not None:
                batch_mask = attention_mask[i : i + self.config.batch_size]
            embeds = self.model.encode_text(batch_ids, batch_mask)
            all_embeds.append(embeds)
        self._text_embeds = torch.cat(all_embeds, dim=0)
        self._text_ids = list(range(len(input_ids)))

    @torch.no_grad()
    def retrieve_texts(self, query_images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Find the most similar texts for query images (image-to-text).

        Args:
            query_images: Query images, shape (num_queries, C, H, W).

        Returns:
            Tuple of (scores, indices) for top-k text matches per query.
            Scores shape: (num_queries, top_k).
            Indices shape: (num_queries, top_k).
        """
        assert self._text_embeds is not None, "Call index_texts() first"
        self.model.eval()
        query_embeds = self.model.encode_image(query_images)
        return self._retrieve(query_embeds, self._text_embeds)

    @torch.no_grad()
    def retrieve_images(
        self,
        query_ids: torch.Tensor,
        query_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Find the most similar images for query texts (text-to-image).

        Args:
            query_ids: Query text token IDs, shape (num_queries, seq_len).
            query_mask: Query padding mask, shape (num_queries, seq_len).

        Returns:
            Tuple of (scores, indices) for top-k image matches per query.
        """
        assert self._image_embeds is not None, "Call index_images() first"
        self.model.eval()
        query_embeds = self.model.encode_text(query_ids, query_mask)
        return self._retrieve(query_embeds, self._image_embeds)

    def _retrieve(
        self, query_embeds: torch.Tensor, gallery_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute top-k retrieval from query to gallery embeddings.

        Args:
            query_embeds: Query embeddings, shape (num_queries, embed_dim).
            gallery_embeds: Gallery embeddings, shape (gallery_size, embed_dim).

        Returns:
            Tuple of (scores, indices) for top-k matches.
        """
        similarity = query_embeds @ gallery_embeds.T
        k = min(self.config.top_k, gallery_embeds.size(0))
        return similarity.topk(k, dim=-1)

    @staticmethod
    def compute_recall_at_k(
        scores: torch.Tensor,
        indices: torch.Tensor,
        ground_truth: torch.Tensor,
        k_values: list[int] | None = None,
    ) -> dict[str, float]:
        """Compute Recall@K metrics for retrieval evaluation.

        Args:
            scores: Retrieval scores, shape (num_queries, top_k).
            indices: Retrieved indices, shape (num_queries, top_k).
            ground_truth: True match indices, shape (num_queries,).
            k_values: List of K values to compute recall for.

        Returns:
            Dictionary mapping "R@K" to recall values.
        """
        if k_values is None:
            k_values = [1, 5, 10]

        results = {}
        for k in k_values:
            if k > indices.size(1):
                continue
            top_k_indices = indices[:, :k]
            gt_expanded = ground_truth.unsqueeze(1).expand_as(top_k_indices)
            hits = (top_k_indices == gt_expanded).any(dim=1).float()
            results[f"R@{k}"] = hits.mean().item()

        return results


if __name__ == "__main__":
    from src.encoders.vision import VisionConfig
    from src.encoders.text import TextConfig
    from src.fusion.contrastive import CLIPConfig, CLIPModel

    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    clip_cfg = CLIPConfig(vision=vision_cfg, text=text_cfg, projection_dim=64, hidden_dim=128)

    model = CLIPModel(clip_cfg)
    retriever = ImageTextRetriever(model, RetrievalConfig(top_k=3))

    # Build gallery
    gallery_images = torch.randn(20, 3, 64, 64)
    gallery_tokens = torch.randint(1, 5000, (20, 32))
    gallery_mask = torch.ones(20, 32)

    retriever.index_images(gallery_images)
    retriever.index_texts(gallery_tokens, gallery_mask)

    # Query: image-to-text
    query_images = torch.randn(4, 3, 64, 64)
    scores, indices = retriever.retrieve_texts(query_images)
    print(f"Image-to-text retrieval:")
    print(f"  Scores: {scores.shape}, Indices: {indices.shape}")

    # Query: text-to-image
    query_tokens = torch.randint(1, 5000, (4, 32))
    query_mask = torch.ones(4, 32)
    scores, indices = retriever.retrieve_images(query_tokens, query_mask)
    print(f"\nText-to-image retrieval:")
    print(f"  Scores: {scores.shape}, Indices: {indices.shape}")

    # Evaluate with synthetic ground truth
    gt = torch.randint(0, 20, (4,))
    metrics = ImageTextRetriever.compute_recall_at_k(scores, indices, gt, k_values=[1, 3])
    print(f"\nRetrieval metrics: {metrics}")
