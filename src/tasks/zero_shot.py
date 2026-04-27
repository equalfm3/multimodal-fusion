"""Zero-shot image classification using CLIP-style text prompts.

Classifies images without task-specific training by comparing image embeddings
against text embeddings of class descriptions. Each class label is converted
to a text prompt (e.g., "a photo of a {label}") and encoded with the text
encoder. Classification is done via cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ZeroShotConfig:
    """Configuration for zero-shot classification.

    Attributes:
        prompt_template: Template for converting labels to text prompts.
            Must contain {label} placeholder.
        top_k: Number of top predictions to return.
    """

    prompt_template: str = "a photo of a {label}"
    top_k: int = 5


class SimpleTokenizer:
    """Minimal word-level tokenizer for demo purposes.

    Maps words to integer IDs using a fixed vocabulary. Unknown words
    get a special UNK token ID.

    Args:
        vocab_size: Maximum vocabulary size.
    """

    def __init__(self, vocab_size: int = 10000) -> None:
        self.vocab_size = vocab_size
        self.word_to_id: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
        self._next_id = 4

    def encode(self, text: str, max_length: int = 32) -> tuple[list[int], list[int]]:
        """Tokenize text into token IDs with attention mask.

        Args:
            text: Input text string.
            max_length: Maximum sequence length (with padding).

        Returns:
            Tuple of (token_ids, attention_mask), each of length max_length.
        """
        words = text.lower().split()
        ids = [self.word_to_id["<bos>"]]

        for word in words:
            if word not in self.word_to_id:
                if self._next_id < self.vocab_size:
                    self.word_to_id[word] = self._next_id
                    self._next_id += 1
                else:
                    ids.append(self.word_to_id["<unk>"])
                    continue
            ids.append(self.word_to_id[word])

        ids.append(self.word_to_id["<eos>"])

        # Truncate or pad
        ids = ids[:max_length]
        mask = [1] * len(ids)
        padding_length = max_length - len(ids)
        ids.extend([0] * padding_length)
        mask.extend([0] * padding_length)

        return ids, mask

    def batch_encode(
        self, texts: list[str], max_length: int = 32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize a batch of texts.

        Args:
            texts: List of input text strings.
            max_length: Maximum sequence length.

        Returns:
            Tuple of (token_ids, attention_mask) tensors, each shape (batch, max_length).
        """
        all_ids, all_masks = [], []
        for text in texts:
            ids, mask = self.encode(text, max_length)
            all_ids.append(ids)
            all_masks.append(mask)
        return torch.tensor(all_ids), torch.tensor(all_masks)


class ZeroShotClassifier:
    """Zero-shot image classifier using a CLIP-style model.

    Encodes class labels as text prompts and classifies images by finding
    the most similar text embedding in the shared space.

    Args:
        clip_model: A trained CLIPModel instance.
        tokenizer: Tokenizer for encoding text prompts.
        config: Zero-shot classification configuration.
    """

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer: SimpleTokenizer,
        config: ZeroShotConfig | None = None,
    ) -> None:
        self.model = clip_model
        self.tokenizer = tokenizer
        self.config = config or ZeroShotConfig()
        self._label_embeds: torch.Tensor | None = None
        self._labels: list[str] = []

    @torch.no_grad()
    def set_labels(self, labels: list[str], device: torch.device | None = None) -> None:
        """Pre-compute text embeddings for class labels.

        Args:
            labels: List of class label strings.
            device: Device to compute embeddings on.
        """
        self._labels = labels
        prompts = [self.config.prompt_template.format(label=label) for label in labels]
        input_ids, attention_mask = self.tokenizer.batch_encode(prompts)

        if device is not None:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

        self.model.eval()
        self._label_embeds = self.model.encode_text(input_ids, attention_mask)

    @torch.no_grad()
    def classify(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify images using zero-shot text prompts.

        Args:
            images: Batch of images, shape (batch, C, H, W).

        Returns:
            Tuple of (top_k_scores, top_k_indices) for each image.
        """
        assert self._label_embeds is not None, "Call set_labels() first"

        self.model.eval()
        image_embeds = self.model.encode_image(images)

        # Cosine similarity (embeddings are already normalized)
        similarity = image_embeds @ self._label_embeds.T  # (B, num_labels)
        probs = F.softmax(similarity * 100.0, dim=-1)  # Temperature-scaled

        k = min(self.config.top_k, len(self._labels))
        top_scores, top_indices = probs.topk(k, dim=-1)
        return top_scores, top_indices

    def predict(self, images: torch.Tensor) -> list[list[tuple[str, float]]]:
        """Get human-readable predictions for a batch of images.

        Args:
            images: Batch of images, shape (batch, C, H, W).

        Returns:
            List of lists of (label, score) tuples for each image.
        """
        scores, indices = self.classify(images)
        results = []
        for i in range(images.size(0)):
            preds = [
                (self._labels[idx.item()], score.item())
                for idx, score in zip(indices[i], scores[i])
            ]
            results.append(preds)
        return results


if __name__ == "__main__":
    from src.encoders.vision import VisionConfig
    from src.encoders.text import TextConfig
    from src.fusion.contrastive import CLIPConfig, CLIPModel

    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    clip_cfg = CLIPConfig(vision=vision_cfg, text=text_cfg, projection_dim=64, hidden_dim=128)

    model = CLIPModel(clip_cfg)
    tokenizer = SimpleTokenizer(vocab_size=5000)

    classifier = ZeroShotClassifier(model, tokenizer, ZeroShotConfig(top_k=3))
    labels = ["cat", "dog", "bird", "car", "tree"]
    classifier.set_labels(labels)

    images = torch.randn(2, 3, 64, 64)
    predictions = classifier.predict(images)
    for i, preds in enumerate(predictions):
        print(f"\nImage {i} predictions:")
        for label, score in preds:
            print(f"  {label}: {score:.4f}")
