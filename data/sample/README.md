# Sample Data

This directory holds sample image-text pairs for training and evaluation.

## Generating Synthetic Data

The training scripts include built-in synthetic data generators for demo purposes:

```bash
# CLIP training with synthetic data
python -m src.training.clip_trainer --epochs 5 --num-samples 200

# VQA training with synthetic data
python -m src.training.vqa_trainer --epochs 5 --num-samples 200
```

## Using Real Data

For real training, place image-text pairs here in the following format:

```
sample/
├── images/          # JPEG/PNG images
├── captions.json    # {"image_id": "caption text", ...}
└── vqa.json         # {"image_id": {"question": "...", "answer": "..."}, ...}
```

## Recommended Datasets

- **COCO Captions**: 330K images with 5 captions each — [cocodataset.org](https://cocodataset.org)
- **VQA v2.0**: 1.1M questions on COCO images — [visualqa.org](https://visualqa.org)
- **Flickr30k**: 31K images with 5 captions each — [shannon.cs.illinois.edu/DenotationGraph](https://shannon.cs.illinois.edu/DenotationGraph/)
