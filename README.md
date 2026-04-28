# Multi-Modal Fusion Pipeline

Multi-modal AI system that jointly learns from images and text using CLIP-style contrastive learning, cross-attention fusion, visual question answering, and image captioning.

## Theory & Background

### Why Multimodal Fusion?

Humans understand the world through multiple senses simultaneously — we see an image and read its caption, and the two reinforce each other. Traditional AI models process each modality in isolation: a vision model sees pixels, a language model reads tokens, and neither benefits from the other's perspective.

Multimodal fusion bridges this gap by learning a **shared embedding space** where images and text live together. A photo of a dog and the sentence "a golden retriever playing fetch" should map to nearby points in this space, even though they come from completely different input formats. Once you have this shared space, powerful zero-shot capabilities emerge: you can classify images using text descriptions alone, retrieve images from text queries, or answer questions about visual content.

The core challenge is **alignment** — learning which parts of an image correspond to which words in a sentence, despite the fundamental asymmetry between continuous pixel grids and discrete token sequences.

### System Architecture

```mermaid
flowchart TD
    subgraph Encoders
        IMG[Image Input] --> ViT[Vision Transformer]
        TXT[Text Input] --> TE[Text Encoder]
    end

    subgraph Projection
        ViT --> VP[Vision Projection]
        TE --> TP[Text Projection]
        VP --> SE[Shared Embedding Space]
        TP --> SE
    end

    subgraph Training
        SE --> CL[Contrastive Loss]
        CL --> BW[Backpropagation]
    end

    subgraph Downstream Tasks
        SE --> ZS[Zero-Shot Classification]
        SE --> IR[Image-Text Retrieval]
        ViT --> CA[Cross-Attention Fusion]
        TE --> CA
        CA --> VQA[Visual Question Answering]
        ViT --> CD[Captioning Decoder]
        CD --> CAP[Image Captioning]
    end
```

### Contrastive Learning (CLIP-Style)

The foundation of this system is contrastive learning, inspired by OpenAI's CLIP. Given a batch of $N$ image-text pairs, the model learns to maximize the cosine similarity between matched pairs while minimizing it for all $N^2 - N$ unmatched combinations.

Each image passes through a Vision Transformer (ViT) that splits it into patches, embeds them, and processes them through transformer layers. The [CLS] token output serves as the global image representation. Text passes through a separate transformer encoder, with the [EOS] token providing the global text representation. Both representations are projected into a shared $D$-dimensional space via learned projection heads and L2-normalized.

The training objective is the symmetric InfoNCE loss. For a batch of $N$ pairs with image embeddings $\mathbf{v}_i$ and text embeddings $\mathbf{t}_j$:

```math
\mathcal{L} = -\frac{1}{2N} \sum_{i=1}^{N} \left[ \log \frac{\exp(\mathbf{v}_i \cdot \mathbf{t}_i / \tau)}{\sum_{j=1}^{N} \exp(\mathbf{v}_i \cdot \mathbf{t}_j / \tau)} + \log \frac{\exp(\mathbf{t}_i \cdot \mathbf{v}_i / \tau)}{\sum_{j=1}^{N} \exp(\mathbf{t}_i \cdot \mathbf{v}_j / \tau)} \right]
```

where $\tau$ is a learnable temperature parameter (log-parameterized for stability, clamped to prevent explosion). The first term pulls each image toward its matching text; the second pulls each text toward its matching image. The temperature $\tau$ controls the sharpness of the softmax distribution — lower values make the model more confident in its matches.

### Contrastive Training Flow

```mermaid
sequenceDiagram
    participant B as Batch Sampler
    participant V as Vision Encoder (ViT)
    participant T as Text Encoder
    participant P as Projection Heads
    participant L as InfoNCE Loss

    B->>V: N images (B, C, H, W)
    B->>T: N captions (B, seq_len)
    V->>P: Image features (B, embed_dim)
    T->>P: Text features (B, embed_dim)
    P->>P: L2 normalize both
    P->>L: Cosine similarity matrix (N × N)
    L->>L: Symmetric cross-entropy
    L-->>V: Gradients
    L-->>T: Gradients
    L-->>P: Gradients + temperature update
```

### Vision Transformer (ViT) Encoder

The vision encoder follows the ViT architecture. An input image $x \in \mathbb{R}^{H \times W \times C}$ is split into non-overlapping patches of size $P \times P$. Each patch is flattened and linearly projected to the embedding dimension $D$:

```math
\mathbf{z}_0 = [\mathbf{x}_{\text{cls}}; \; \mathbf{E} \mathbf{p}_1; \; \mathbf{E} \mathbf{p}_2; \; \ldots; \; \mathbf{E} \mathbf{p}_N] + \mathbf{E}_{\text{pos}}
```

where $\mathbf{E} \in \mathbb{R}^{D \times (P^2 C)}$ is the patch projection matrix, $\mathbf{x}_{\text{cls}}$ is a learnable [CLS] token, and $\mathbf{E}_{\text{pos}}$ provides positional information. The number of patches is $N = (H/P)^2$. The implementation uses a single `Conv2d` with `kernel_size=stride=patch_size` for efficient patch extraction.

### Cross-Attention Fusion

For tasks requiring fine-grained interaction between modalities (like VQA), global embeddings are insufficient. Cross-attention fusion enables each modality to attend to specific parts of the other.

In a cross-attention layer, one modality provides the queries while the other provides keys and values:

```math
\text{CrossAttn}(\mathbf{Q}_{\text{text}}, \mathbf{K}_{\text{image}}, \mathbf{V}_{\text{image}}) = \text{softmax}\left(\frac{\mathbf{Q}_{\text{text}} \mathbf{K}_{\text{image}}^T}{\sqrt{d_k}}\right) \mathbf{V}_{\text{image}}
```

The implementation uses **bidirectional** cross-attention: text attends to image patches (learning which regions are relevant to each word), then image patches attend to text tokens (learning which words describe each region). This is stacked for $L$ layers, with residual connections and feed-forward networks at each layer.

### Training Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Initialized: Model created
    Initialized --> Warmup: Training starts
    Warmup --> Training: LR reaches peak
    Training --> Validation: End of epoch
    Validation --> Training: Continue
    Validation --> Converged: Loss plateaus
    Training --> Diverged: Loss explodes
    Diverged --> Warmup: Reduce LR & restart
    Converged --> FineTuning: Downstream task
    FineTuning --> Deployed: Evaluation passes
    Deployed --> [*]
```

### Training Pipeline Phases

```mermaid
gantt
    title CLIP Training Pipeline
    dateFormat X
    axisFormat %s

    section Data Preparation
        Load image-text pairs    :0, 2
        Tokenize captions        :1, 3
        Build data loaders       :3, 4

    section Pre-training
        LR warmup phase          :4, 6
        Contrastive training     :6, 16
        Cosine LR decay          :12, 16

    section Evaluation
        Zero-shot classification :16, 18
        Image-text retrieval     :18, 20

    section Fine-tuning
        VQA cross-attention      :20, 26
        Captioning decoder       :26, 32
```

### Tradeoffs and Alternatives

**Contrastive vs. generative alignment.** CLIP-style contrastive learning aligns modalities by pulling matched pairs together in embedding space. An alternative is generative alignment (like CoCa or Flamingo), where the model learns to generate text from images. Contrastive learning is simpler and produces strong zero-shot classifiers, but generative approaches enable richer outputs like captioning and dialogue. This project implements both: contrastive pre-training for the shared space, plus a captioning decoder for generation.

**Dual encoder vs. fusion encoder.** The dual-encoder architecture (separate vision and text encoders with late fusion via dot product) is efficient for retrieval — you can pre-compute all embeddings and use approximate nearest neighbor search. But it misses fine-grained cross-modal interactions. The cross-attention fusion module adds early fusion for tasks like VQA where token-level alignment matters, at the cost of $O(N_{\text{img}} \cdot N_{\text{text}})$ attention computation.

**Learnable vs. fixed temperature.** The temperature $\tau$ in the contrastive loss controls how peaked the similarity distribution is. A fixed temperature requires careful tuning; a learnable temperature (log-parameterized, as in this implementation) adapts during training but can collapse to extreme values. Clamping the maximum temperature prevents this failure mode.

**Tied vs. separate projection heads.** Using separate projection heads for vision and text (as implemented in `DualProjection`) allows each modality to learn its own mapping to the shared space. Tying them forces a single projection, which works when encoder dimensions match but limits flexibility.

### Key References

- Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP, 2021) — [arXiv](https://arxiv.org/abs/2103.00020)
- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (ViT, 2021) — [arXiv](https://arxiv.org/abs/2010.11929)
- Vaswani et al., "Attention Is All You Need" (2017) — [arXiv](https://arxiv.org/abs/1706.03762)
- Li et al., "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models" (2023) — [arXiv](https://arxiv.org/abs/2301.12597)

## Real-World Applications

Multimodal fusion enables systems that understand both visual and textual information together, unlocking capabilities that neither modality can achieve alone.

| Industry | Use Case | Impact |
|----------|----------|--------|
| E-Commerce | Visual product search where customers upload a photo and find matching items, or describe what they want in natural language and get visually relevant results | Increases product discovery and conversion rates by bridging the gap between how customers think about products and how catalogs are organized |
| Healthcare | Medical image analysis paired with clinical notes, where a model cross-references radiology scans with physician observations to flag inconsistencies | Reduces diagnostic errors by ensuring visual findings and textual reports are consistent, serving as a second-opinion tool |
| Content Moderation | Automated screening of user-uploaded images and their captions to detect policy violations that only emerge from the combination of visual and textual context | Catches harmful content that text-only or image-only classifiers miss, such as benign images paired with harmful captions |
| Accessibility | Automatic image captioning and visual question answering for visually impaired users, generating natural-language descriptions of images in documents and web pages | Makes visual content accessible to millions of users who rely on screen readers, without requiring manual alt-text authoring |
| Media & Entertainment | Zero-shot content tagging where new categories can be added by simply writing text descriptions, without retraining the model or collecting labeled examples | Eliminates the cost of building labeled datasets for every new content category, enabling rapid taxonomy updates |

## Project Structure

```
multimodal-fusion/
├── src/
│   ├── __init__.py
│   ├── encoders/
│   │   ├── __init__.py
│   │   ├── vision.py              # Vision Transformer (ViT) encoder
│   │   ├── text.py                # Transformer text encoder
│   │   └── projection.py          # Projection heads for shared space
│   ├── fusion/
│   │   ├── __init__.py
│   │   ├── contrastive.py         # CLIP-style contrastive model & loss
│   │   ├── cross_attention.py     # Bidirectional cross-attention fusion
│   │   └── captioning.py          # Autoregressive captioning decoder
│   ├── tasks/
│   │   ├── __init__.py
│   │   ├── vqa.py                 # Visual question answering
│   │   ├── zero_shot.py           # Zero-shot image classification
│   │   └── retrieval.py           # Image-text retrieval
│   ├── training/
│   │   ├── __init__.py
│   │   ├── clip_trainer.py        # CLIP training loop with cosine LR
│   │   └── vqa_trainer.py         # VQA fine-tuning loop
│   └── visualization/
│       ├── __init__.py
│       └── embedding_viz.py       # t-SNE embedding visualization
├── data/
│   └── sample/
│       └── README.md
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Train CLIP-style model on synthetic data
python -m src.training.clip_trainer --epochs 5 --batch-size 16

# Zero-shot classification
python -m src.tasks.zero_shot --image test.jpg --labels "cat,dog,bird"

# Run VQA demo
python -m src.tasks.vqa
```

## Implementation Details

### What makes this non-trivial

- **Symmetric InfoNCE with learnable temperature**: The contrastive loss computes both image-to-text and text-to-image cross-entropy over the full $N \times N$ similarity matrix. The temperature is log-parameterized (`log_temperature` as an `nn.Parameter`) and clamped to prevent numerical instability, following the original CLIP design.

- **Efficient patch embedding via Conv2d**: Instead of manually slicing and projecting patches, the ViT encoder uses a single `Conv2d` with `kernel_size=stride=patch_size`. This is mathematically equivalent to flatten-then-project but leverages optimized convolution kernels for better throughput.

- **Bidirectional cross-attention fusion**: The `CrossAttentionFusion` module alternates text-to-image and image-to-text cross-attention at each layer. This bidirectional design lets both modalities refine their representations based on the other, producing richer fused features than unidirectional approaches.

- **Autoregressive captioning with weight tying**: The `CaptioningDecoder` ties input and output embedding weights (`output_proj.weight = token_embed.weight`), reducing parameter count and improving generation quality. It uses causal masking during training and greedy decoding during inference.

- **EOS-based text pooling**: Rather than mean-pooling or using a [CLS] token, the text encoder extracts features from the last non-padding position (the [EOS] token). This is computed dynamically using `attention_mask.sum()` to find the correct position per sequence, handling variable-length inputs correctly.

- **Dual projection heads with L2 normalization**: Separate projection heads for vision and text allow asymmetric encoder dimensions. All projected embeddings are L2-normalized, ensuring cosine similarity is computed correctly and preventing any single dimension from dominating the similarity computation.
