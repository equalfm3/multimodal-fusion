"""VQA training loop with cross-attention fusion.

Trains the VQA model on synthetic image-question-answer triplets. Includes
accuracy tracking, learning rate scheduling, and evaluation on a held-out
validation set.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.encoders.vision import VisionConfig
from src.encoders.text import TextConfig
from src.fusion.cross_attention import CrossAttentionConfig
from src.tasks.vqa import VQAConfig, VQAModel


@dataclass
class VQATrainConfig:
    """Configuration for VQA training.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Peak learning rate.
        weight_decay: AdamW weight decay.
        warmup_fraction: Fraction of total steps for warmup.
        grad_clip: Maximum gradient norm.
        eval_interval: Epochs between evaluations.
    """

    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 2


class SyntheticVQADataset(Dataset):
    """Synthetic VQA dataset for demo training.

    Generates random images, question tokens, and answer labels.

    Args:
        num_samples: Number of synthetic triplets.
        image_size: Image spatial resolution.
        vocab_size: Question vocabulary size.
        seq_len: Question sequence length.
        num_answers: Number of answer classes.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        image_size: int = 64,
        vocab_size: int = 5000,
        seq_len: int = 20,
        num_answers: int = 100,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_answers = num_answers

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Generate a synthetic VQA sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary with 'image', 'question_ids', 'question_mask', 'answer'.
        """
        image = torch.randn(3, self.image_size, self.image_size)
        question_ids = torch.randint(1, self.vocab_size, (self.seq_len,))
        question_mask = torch.ones(self.seq_len)
        answer = torch.randint(0, self.num_answers, ())
        return {
            "image": image,
            "question_ids": question_ids,
            "question_mask": question_mask,
            "answer": answer,
        }


@torch.no_grad()
def evaluate_vqa(
    model: VQAModel,
    eval_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate VQA model on a dataset.

    Args:
        model: VQAModel instance.
        eval_loader: DataLoader for evaluation data.
        device: Device to evaluate on.

    Returns:
        Dictionary with 'loss' and 'accuracy' metrics.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in eval_loader:
        images = batch["image"].to(device)
        q_ids = batch["question_ids"].to(device)
        q_mask = batch["question_mask"].to(device)
        answers = batch["answer"].to(device)

        output = model(images, q_ids, q_mask, answers)
        total_loss += output["loss"].item() * images.size(0)
        predicted = output["logits"].argmax(dim=-1)
        correct += (predicted == answers).sum().item()
        total += images.size(0)

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def train_vqa(
    model: VQAModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: VQATrainConfig,
    device: torch.device,
) -> list[dict[str, float]]:
    """Train a VQA model with evaluation.

    Args:
        model: VQAModel instance.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        config: Training configuration.
        device: Device to train on.

    Returns:
        List of per-epoch metrics dictionaries.
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    total_steps = len(train_loader) * config.epochs
    warmup_steps = int(total_steps * config.warmup_fraction)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history: list[dict[str, float]] = []

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            q_ids = batch["question_ids"].to(device)
            q_mask = batch["question_mask"].to(device)
            answers = batch["answer"].to(device)

            output = model(images, q_ids, q_mask, answers)
            loss = output["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * images.size(0)
            predicted = output["logits"].argmax(dim=-1)
            correct += (predicted == answers).sum().item()
            total += images.size(0)

        train_metrics = {
            "train_loss": total_loss / max(total, 1),
            "train_accuracy": correct / max(total, 1),
        }

        # Evaluate periodically
        if (epoch + 1) % config.eval_interval == 0:
            val_metrics = evaluate_vqa(model, val_loader, device)
            train_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})

        history.append(train_metrics)
        metrics_str = " ".join(f"{k}={v:.4f}" for k, v in train_metrics.items())
        print(f"Epoch {epoch+1}/{config.epochs}: {metrics_str}")

    return history


def main() -> None:
    """Entry point for VQA training with synthetic data."""
    parser = argparse.ArgumentParser(description="Train VQA model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--num-samples", type=int, default=200, help="Dataset size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    fusion_cfg = CrossAttentionConfig(embed_dim=128, num_heads=4, num_layers=2)
    vqa_cfg = VQAConfig(vision=vision_cfg, text=text_cfg, fusion=fusion_cfg, num_answers=100)

    model = VQAModel(vqa_cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"VQA model parameters: {total_params:,}")

    train_dataset = SyntheticVQADataset(num_samples=args.num_samples, num_answers=100)
    val_dataset = SyntheticVQADataset(num_samples=args.num_samples // 5, num_answers=100)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    train_config = VQATrainConfig(epochs=args.epochs, batch_size=args.batch_size, eval_interval=2)
    history = train_vqa(model, train_loader, val_loader, train_config, device)
    print(f"\nTraining complete. Final train loss: {history[-1]['train_loss']:.4f}")


if __name__ == "__main__":
    main()
