# Image Captioning

Automated image captioning using two model architectures trained on MS-COCO and Flickr30k.
Served via FastAPI + ONNX Runtime — no PyTorch dependency at inference time.

---

## Models

### Baseline (V3)
- Encoder: Custom CNN (4 ConvBlock + Coordinate Attention)
- Decoder: Dual-LSTM with X-Linear (Bilinear) Attention
- Dataset: MS-COCO 50k + Flickr30k 30k (raw images)
- CIDEr: 0.4005 | BLEU-4: 0.1609

### Advanced (V13)
- Encoder: ConvNeXt-Base (pretrained via timm)
- Decoder: 6-layer Transformer with Pre-LayerNorm
- Dataset: MS-COCO 50k (pre-extracted ConvNeXt features)
- CIDEr: 1.1512 | BLEU-4: 0.3614

Both models are exported to ONNX and loaded at runtime via ONNX Runtime.

---

## Project Structure

```
image_captioning/
├── captioner/                  # ONNX weights + tokenizers (not in git)
│   ├── convnext_encoder.onnx
│   ├── transformer_decoder.onnx
│   ├── baseline_encoder.onnx
│   ├── baseline_decoder_init.onnx
│   ├── baseline_decoder_step.onnx
│   ├── v13_tokenizer.json
│   └── v3_tokenizer.json
│
├── src/
│   ├── config.py               # Shared hyperparameters and paths
│   ├── dataset_utils.py        # CaptionDataset, CollateV13, build_tokenizer
│   ├── extract_features.py     # Pre-extract ConvNeXt features to .pt files
│   │
│   ├── baseline/               # Baseline model (CNN + LSTM)
│   │   ├── model.py
│   │   ├── train.py
│   │   └── layers/
│   │       ├── coord_att.py
│   │       ├── x_linear_attn.py
│   │       ├── encoder.py
│   │       └── decoder.py
│   │
│   ├── advanced/               # Advanced model (ConvNeXt + Transformer)
│   │   ├── model.py
│   │   ├── train.py
│   │   └── layers/
│   │       ├── attention.py
│   │       └── transformer.py
│   │
│   ├── export_onnx_baseline.py # Export baseline model to ONNX
│   ├── export_onnx_v13.py      # Export advanced model to ONNX
│   │
│   ├── test/
│   │   ├── test_v3_local.py    # Local inference test for baseline
│   │   └── test_v13_local.py   # Local inference test for advanced
│   │
│   └── web/
│       ├── app.py              # FastAPI application
│       └── caption.html        # Web UI
│
├── notebooks/                  # Training notebooks (Kaggle)
│   ├── v3.ipynb                # Baseline training
│   └── v13.ipynb               # Advanced training
│
├── Dockerfile.image_captioning
└── config.json                 # Runtime model toggle (created manually)
```

---

## Setup

### Requirements

Python 3.10+ and the following packages for inference:

```
fastapi
uvicorn[standard]
onnxruntime
tokenizers
Pillow
numpy
requests
python-multipart
```

For training, additionally:

```
torch
torchvision
timm
pycocoevalcap
pandas
tqdm
```

### Install (local dev)

```bash
pip install -e .
# or
uv sync
```

---

## Training

Training is designed for Kaggle Dual T4 (2x GPU, DDP).

### Step 1 — Pre-extract features (Advanced model only)

```bash
torchrun --nproc_per_node=2 -m src.extract_features
```

This saves ConvNeXt grid features as `.pt` files to `Config.feat_dir`.

### Step 2 — Train

Baseline:
```bash
torchrun --nproc_per_node=2 -m src.baseline.train
```

Advanced:
```bash
torchrun --nproc_per_node=2 -m src.advanced.train
```

Checkpoints are saved to `captioner/` when a new best CIDEr is achieved.

### Step 3 — Export to ONNX

```bash
python -m src.export_onnx_baseline
python -m src.export_onnx_v13
```

---

## Local Inference Test

```bash
# Advanced model
python src/test/test_v13_local.py --image path/to/image.jpg --beam 3

# Baseline model
python src/test/test_v3_local.py --image path/to/image.jpg
```

---

## Deployment

### Build Docker image

```bash
docker build -f Dockerfile.image_captioning -t image_captioning .
```

The image copies only inference artifacts: ONNX weights, tokenizers, and the web app.
No PyTorch or timm inside the container.

### Run with docker-compose

```yaml
services:
  image_captioning:
    image: image_captioning
    ports:
      - "8002:8002"
    volumes:
      - ./config.json:/app/config.json
    restart: unless-stopped
```

```bash
docker compose up -d
```

Web UI available at: http://localhost:8002

### Toggle models at runtime

Create or edit `config.json` in the project root:

```json
{
  "ENABLE_BASE": true,
  "ENABLE_ADVANCED": true
}
```

Set a value to `false` to unload that model from memory. The change takes effect on the next request — no restart needed.

To apply via CLI while the container is running:

```bash
docker compose exec image_captioning python toggle.py --base off
docker compose exec image_captioning python toggle.py --advanced off
```

---

## Architecture Notes

**Why two models?**
The baseline was built from scratch to understand the full pipeline. The advanced model replaces the CNN with a pretrained ConvNeXt and the LSTM with a Transformer decoder to overcome the template bias and word repetition issues observed in the baseline.

**Why ONNX at inference?**
Removes PyTorch from the production container, reducing image size and runtime memory. ONNX Runtime also allows per-session thread control, preventing CPU contention when both models run concurrently.

**Why Pre-LayerNorm in the Transformer?**
Pre-LN (normalize before each sub-layer) gives more stable gradients during training. BatchNorm is excluded from the decoder entirely — it is incompatible with variable-length sequences and causes instability under DDP.

**Precision**
Softmax inside MultiHeadAttention is cast to FP32 before computation even under mixed precision autocast, then cast back to the working dtype. This prevents numerical overflow in the attention scores.
