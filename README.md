# Snake Skin Fine-Grained Classification: CNN vs ViT vs CNN-Transformer Hybrid

A comparative experiment on fine-grained snake skin image classification using three architectures:
- **CNN Baseline** — ResNet18 with pretrained ImageNet weights
- **Vision Transformer (ViT)** — handwritten from scratch, no external library dependency
- **CNN-Transformer Hybrid** — ResNet18 feature extractor + Transformer encoder

---

## Dataset

Three snake species are used:
- *Morelia viridis* (Green Tree Python)
- *Python bivittatus* (Burmese Python)
- PRGB images (third class)

Images are automatically split into **train / val / test** (70% / 15% / 15%) by the script. No manual preparation is needed.

---

## Project Structure

```
cnn/
├── snake_skin_classification.py   # Main script (training + evaluation + plotting)
├── checkpoints/                   # Saved model weights and output figures
│   ├── best_cnn.pth
│   ├── best_vit.pth
│   ├── best_hybrid.pth
│   ├── cm_cnn.png                 # Confusion matrices
│   ├── cm_vit.png
│   ├── cm_hybrid.png
│   ├── curve_cnn.png              # Training curves
│   ├── curve_vit.png
│   ├── curve_hybrid.png
│   └── model_comparison.png       # Side-by-side metric comparison
├── Morelia viridis/               # Raw images, class 1
├── Python bivittatus/             # Raw images, class 2
└── PRGB_images/                   # Raw images, class 3
```

---

## Environment

| Item | Version |
|------|---------|
| Python | 3.9+ |
| PyTorch | 2.x (CUDA) |
| torchvision | compatible with PyTorch version |
| scikit-learn | any recent |
| matplotlib / seaborn | any recent |

GPU tested on **RTX 3050 4GB VRAM**. Runs on CPU as well (slower).

Install dependencies:

```bash
pip install torch torchvision scikit-learn matplotlib seaborn
```

---

## How to Run

```bash
python snake_skin_classification.py
```

The script will:
1. Auto-split the raw image folders into `split_data/train|val|test`
2. Train CNN → ViT → Hybrid sequentially
3. Save the best checkpoint per model to `checkpoints/`
4. Output confusion matrices, training curves, and a final comparison bar chart

---

## Model Details

### CNN Baseline (ResNet18)
- Pretrained on ImageNet1K
- Replaced final FC with `Dropout(0.3) → Linear(512, num_classes)`
- Optional backbone freezing via `freeze_backbone`

### Vision Transformer (ViT)
- Patch size: 16 × 16, embed dim: 192, depth: 6, heads: 3
- Trained from scratch — no pretrained weights
- CLS token + learnable positional embedding

### CNN-Transformer Hybrid
- ResNet18 stem + layer1–3 as CNN backbone → feature map (B, 256, 14×14)
- Flattened into 196 tokens, projected to `trans_dim=256`
- 4-layer Transformer encoder with 8 heads
- Mean pooling over all tokens → classifier head

---

## Training Config

| Hyperparameter | CNN / Hybrid | ViT |
|---|---|---|
| Epochs | 30 | 40 |
| Learning rate | 1e-4 | 3e-4 |
| Batch size | 16 | 16 |
| Optimizer | AdamW | AdamW |
| Scheduler | CosineAnnealing | CosineAnnealing |
| Label smoothing | 0.1 | 0.1 |
| Early stopping patience | 7 | 7 |

---

## Results

Output figures are saved in `checkpoints/`:

- `model_comparison.png` — Accuracy / F1 / Precision / Recall bar chart across all three models
- `cm_*.png` — Per-model confusion matrix on the test set
- `curve_*.png` — Per-model train/val loss and accuracy curves

---

## Author

**McYILEI**
