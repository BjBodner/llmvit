# LLMVIT

Language Models as Vision Transformer Backbones.
A Python package for leveraging pretrained Language Models (LLMs) as vision transformer backbones.

## Features
- Use any Hugging Face transformer LLM as a vision backbone
- Multiple image embedding strategies adapted to LLM word embeddings (KNN, Max, Direct)
- Two vision encoder types: lightweight Patch Embedding or full Vision Transformer
- Configurable backbone freezing for efficient fine-tuning
- Embedding regularization via Gaussian KL divergence loss
- Built-in support for QLoRA fine-tuning and 4-bit quantization
- Mixed precision training support
- Utility functions for datasets, metrics, and model loading
- Compatible with HuggingFace Trainer ecosystem

## Installation

```bash
pip install llmvit
```

Or install from source with Poetry:

```bash
git clone https://github.com/BjBodner/llmvit
cd llmvit
poetry install
```

### Optional Dependencies

For full functionality, install optional dependencies:

```bash
# For KNN embedder GPU acceleration
pip install torch-cluster

# For KNN embedder (CPU fallback, included in scipy)
pip install scipy

# For development and demos
poetry install --extras dev
```

**Note:** The KNN embedder requires `scipy` for CPU operation and optionally `torch-cluster` for GPU acceleration. Other embedders work without these dependencies.

## Quick Start

Create an LLMVIT model with your LLM of choice, using a Vision Transformer encoder and maximum similarity embedder:

```python
from llmvit import LLMVIT, EncoderConfig, EmbedderConfig
from transformers import AutoModelForSequenceClassification
import torch

# Initialize base transformer model
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=10
)

# Configure vision encoder and embedder
encoder_config = EncoderConfig(
    type="vit",           # Use Vision Transformer
    img_size=224,
    patch_size=16,
    in_channels=3,
    hidden_dim=512,
    embed_dim=768,        # Must match model's embedding dimension
    num_encoder_layers=4,
    nhead=8
)

embedder_config = EmbedderConfig(
    type="max",           # Use max similarity embedder
    similarity_metric="cosine_similarity"
)

# Create LLMVIT model
llm_vit = LLMVIT(
    model=model,
    img_processor_config=encoder_config,
    embedder_config=embedder_config
)

# Forward pass
images = torch.randn(2, 3, 224, 224)  # Batch of 2 RGB images
labels = torch.tensor([0, 1])          # Class labels

outputs = llm_vit(images, labels)
loss = outputs["loss"]
logits = outputs["logits"]
```

## Architecture

The model consists of four main components:

1. **Vision Encoder**: Processes images into patch embeddings using either a simple patch embedding or full Vision Transformer architecture.
2. **Embedder**: Maps vision features to the LLM's word embedding space using different strategies.
3. **Image Processor**: Orchestrates the encoding and embedding pipeline.
4. **LLM Backbone**: Pre-trained transformer that processes the embedded image features.

## Available Embedders

1. **KNN Embedder**: Maps each image patch feature to a weighted combination of k-nearest word embeddings. Uses temperature-based softmax weighting for smooth interpolation. Requires `scipy` and optionally `torch-cluster` for GPU acceleration.

2. **Max Embedder**: Selects the most similar word embedding for each image patch based on cosine similarity or other distance metrics. Supports `"cosine_similarity"` (default) or `"cdist"` as similarity metrics.

3. **Direct Embedder**: Simple pass-through embedder that returns input as-is. Use when image features already match the LLM embedding dimension.


## Available Encoders

LLMVIT supports two types of image encoders:

1. **Patch Encoder** (`type="patch_embed"`): A lightweight convolutional encoder that processes image patches through a single convolutional layer with learned positional embeddings and layer normalization. Efficient for resource-constrained scenarios.

2. **Vision Transformer (ViT)** (`type="vit"`): A full transformer-based encoder with multiple self-attention layers. Processes image patches through a transformer encoder stack, capturing spatial relationships between patches. More computationally expensive but provides richer representations.




## Configuration

### Encoder Configuration
```python
EncoderConfig(
    type="vit",              # Encoder type: "vit" or "patch_embed"
    img_size=28,            # Input image size
    patch_size=7,           # Size of image patches
    in_channels=3,          # Number of input channels
    hidden_dim=256,         # Hidden dimension size
    embed_dim=768,          # Output embedding dimension
    num_encoder_layers=2,   # Number of transformer layers (ViT only)
    nhead=8,                # Number of attention heads (ViT only)
    dropout=0.0            # Dropout rate
)
```

### Embedder Configuration
```python
EmbedderConfig(
    type="knn",            # Embedder type: "knn", "max", or "direct"
    k=4,                   # Number of nearest neighbors (KNN only)
    temperature=0.1,       # Temperature for softmax (KNN only)
    similarity_metric="cosine_similarity"  # Similarity metric (Max only): "cosine_similarity" or "cdist"
)
```

### LLMVIT Configuration

The main LLMVIT class supports additional parameters for fine-tuning control:

```python
LLMVIT(
    model,                          # Base HuggingFace transformer model
    img_processor_config,           # EncoderConfig instance
    embedder_config,                # EmbedderConfig instance
    frozen_backbone_steps=-1,       # Steps before unfreezing backbone (-1 = never unfreeze)
    always_freeze_backbone=False,   # Permanently freeze backbone regardless of steps
    criterion=nn.CrossEntropyLoss(), # Loss function
    embedding_loss_weight=0.0       # Weight for embedding regularization loss
)
```

**Backbone Freezing**: Control LLM fine-tuning with `frozen_backbone_steps` and `always_freeze_backbone`. When frozen, only classifier/score layers are trained, reducing memory usage and computation.

**Embedding Regularization**: Set `embedding_loss_weight > 0` to add Gaussian KL divergence regularization between batch embeddings and model embeddings, encouraging smoother embedding distributions.

## Utility Functions

LLMVIT provides several utility functions for training and evaluation:

### Training Utilities

```python
from llmvit.utils.train_utils import get_classification_model, DEFAULT_LORA_CFG, DEFAULT_BNB_CFG

# Load a model with QLoRA and quantization
model = get_classification_model(
    "distilbert-base-uncased",
    depth=2,              # Reduce to 2 transformer layers
    num_classes=10,
    lora_config=DEFAULT_LORA_CFG,    # LoRA: r=16, α=32, dropout=0.05
    bnb_config=DEFAULT_BNB_CFG       # 4-bit NF4 quantization
)
```

**Default Configurations:**
- `DEFAULT_LORA_CFG`: r=16, alpha=32, dropout=0.05, targets all linear layers
- `DEFAULT_BNB_CFG`: 4-bit NF4 quantization with double quantization

### Dataset Loading

```python
from llmvit.utils.datasets import get_dataset

# Load MNIST with automatic train/eval splits and augmentation
datasets = get_dataset("MNIST")
train_dataset = datasets["train"]
eval_dataset = datasets["eval"]
```

### Metrics

```python
from llmvit.utils.metrics import compute_metrics

# Use with HuggingFace Trainer for accuracy computation
trainer = Trainer(
    model=model,
    compute_metrics=compute_metrics,
    ...
)
```

## Running the Demo

LLMVIT includes a demo script that trains a model on the MNIST dataset. To run it:

1. First, set up your environment variables:
```bash
# Create a .env file with your HuggingFace token
echo "HUGGINGFACE_TOKEN=your_token_here" > .env
```

2. Run the demo script:
```bash
python -m llmvit.demo
```

The demo uses the following configuration:
```python
model = LLMVIT(
    model=get_classification_model(
        "distilbert-base-uncased",  # Base LLM
        depth=2,                    # Number of transformer layers
        num_classes=10,            # MNIST has 10 classes
        lora_config=DEFAULT_LORA_CFG,
        bnb_config=DEFAULT_BNB_CFG,
    ),
    img_processor_config=EncoderConfig(
        type="patch_embed",        # Use simple patch embedding
        in_channels=1,            # MNIST images are grayscale
    ),
    embedder_config=EmbedderConfig(
        type="direct",            # Direct mapping to embedding space
        k=2,                     # Only used for KNN embedder
        temperature=1.0,         # Only used for KNN embedder
    ),
)
```

The demo uses:
- QLoRA for efficient fine-tuning
- 4-bit quantization with bitsandbytes
- Batch size of 1 per device with gradient accumulation of 4 steps (effective batch size: 4)
- Paged AdamW 32-bit optimizer for memory efficiency
- Learning rate: 2e-4
- 3 epochs of training
- Weights & Biases for experiment tracking (disabled by default)
- HuggingFace's Trainer for training loop management

You can modify the training arguments in the demo script to adjust:
- Batch size and gradient accumulation
- Learning rate and optimizer
- Number of epochs
- Evaluation and logging frequency
- W&B integration

The demo will save the model checkpoints to `./outputs/mnist_vit/`



## License

MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this package in your research, please cite:

```bibtex
@software{bodner2024llmvit,
  author = {Benjamin Jacob Bodner},
  title = {LLMVIT: Language Models as Vision Transformer Backbones},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/BjBodner/llmvit}
}
```
