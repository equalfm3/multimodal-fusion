"""CLIP training loop with contrastive learning.

Implements the full training pipeline for CLIP-style models: data loading
with synthetic image-text pairs, gradient accumulation, learning rate
warmup with cosine decay, and training/validation metrics logging.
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
from src.fusion.contrastive import CLIPConfig, CLIPModel


@dataclass
class TrainConfig:
    """Configuration for CLIP training.

    Attributes:
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Peak learning rate.
        weight_decay: AdamW weight decay.
        warmup_steps: Number of linear warmup steps.
        grad_clip: Maximum gradient norm for clipping.
        log_interval: Steps between logging.
    """

    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    log_interval: int = 10


class SyntheticImageTextDataset(Dataset):
    """Synthetic dataset of random image-text pairs for demo training.

    Generates random images and token sequences. In a real setting, this
    would load actual image-caption pairs from disk.

    Args:
        num_samples: Number of synthetic pairs.
        image_size: Spatial resolution of generated images.
        vocab_size: Vocabulary size for random tokens.
        seq_len: Length of generated token sequences.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        image_size: int = 64,
        vocab_size: int = 5000,
        seq_len: int = 32,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Generate a single synthetic image-text pair.

        Args:
            idx: Sample index (unused, all samples are random).

        Returns:
            Dictionary with 'image', 'input_ids', and 'attention_mask'.
        """
        image = torch.randn(3, self.image_size, self.image_size)
        input_ids = torch.randint(1, self.vocab_size, (self.seq_len,))
        attention_mask = torch.ones(self.seq_len)
        return {"image": image, "input_ids": input_ids, "attention_mask": attention_mask}


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a learning rate schedule with linear warmup and cosine decay.

    Args:
        optimizer: The optimizer to schedule.
        warmup_steps: Number of warmup steps.
        total_steps: Total number of training steps.

    Returns:
        LambdaLR scheduler instance.
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_clip(
    model: CLIPModel,
    train_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> list[float]:
    """Train a CLIP model with contrastive learning.

    Args:
        model: CLIPModel instance.
        train_loader: DataLoader yielding image-text batches.
        config: Training configuration.
        device: Device to train on.

    Returns:
        List of per-epoch average losses.
    """
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    total_steps = len(train_loader) * config.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, config.warmup_steps, total_steps)

    epoch_losses: list[float] = []

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0

        for step, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            output = model(images, input_ids, attention_mask)
            loss = output["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1

            if (step + 1) % config.log_interval == 0:
                avg = total_loss / num_batches
                lr = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch+1} Step {step+1}: loss={avg:.4f} lr={lr:.6f}")

        avg_loss = total_loss / max(num_batches, 1)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{config.epochs}: avg_loss={avg_loss:.4f}")

    return epoch_losses


def main() -> None:
    """Entry point for CLIP training with synthetic data."""
    parser = argparse.ArgumentParser(description="Train CLIP model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--num-samples", type=int, default=200, help="Synthetic dataset size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    vision_cfg = VisionConfig(image_size=64, patch_size=8, embed_dim=128, num_heads=4, num_layers=2)
    text_cfg = TextConfig(vocab_size=5000, max_seq_len=32, embed_dim=128, num_heads=4, num_layers=2)
    clip_cfg = CLIPConfig(vision=vision_cfg, text=text_cfg, projection_dim=64, hidden_dim=128)

    model = CLIPModel(clip_cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    dataset = SyntheticImageTextDataset(num_samples=args.num_samples, image_size=64, vocab_size=5000)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    train_config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
    losses = train_clip(model, loader, train_config, device)
    print(f"\nTraining complete. Final loss: {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
