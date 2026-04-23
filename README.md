# Multi-Modal Fusion Pipeline

Multi-modal AI system: CLIP-style contrastive learning (image-text), cross-attention fusion, visual question answering (VQA), and image captioning. Trains vision and language encoders jointly.

## What This Covers

- CLIP-style contrastive learning from scratch
- Vision encoder (ViT) + text encoder (transformer) joint training
- Cross-attention fusion for VQA
- Image captioning with encoder-decoder architecture
- Zero-shot image classification via text prompts
- Multi-modal embedding space visualization (t-SNE)

## Structure

```
├── src/
│   ├── encoders/
│   │   ├── vision.py          # Vision encoder (ViT)
│   │   ├── text.py            # Text encoder (transformer)
│   │   └── projection.py      # Projection heads
│   ├── fusion/
│   │   ├── contrastive.py     # CLIP-style contrastive training
│   │   ├── cross_attention.py # Cross-attention fusion
│   │   └── captioning.py      # Image captioning decoder
│   ├── tasks/
│   │   ├── vqa.py             # Visual question answering
│   │   ├── zero_shot.py       # Zero-shot classification
│   │   └── retrieval.py       # Image-text retrieval
│   ├── training/
│   │   ├── clip_trainer.py    # CLIP training loop
│   │   └── vqa_trainer.py     # VQA training loop
│   └── visualization/
│       └── embedding_viz.py   # t-SNE embedding visualization
├── data/
│   └── sample/                # Sample image-text pairs
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Train CLIP-style model on sample data
python -m src.training.clip_trainer --epochs 20
# Zero-shot classification
python -m src.tasks.zero_shot --image test.jpg --labels "cat,dog,bird"
```
