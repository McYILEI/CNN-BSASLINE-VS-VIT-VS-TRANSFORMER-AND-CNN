# Reptile Skin Fine-Grained Classification: CNN vs ViT vs CNN-Transformer Hybrid

A comparative experiment on fine-grained reptile skin image classification using three architectures:
- **CNN Baseline** — ResNet18 with pretrained ImageNet weights
- **Vision Transformer (ViT)** — handwritten from scratch, no external library dependency
- **CNN-Transformer Hybrid** — ResNet18 feature extractor + Transformer encoder

---

## Dataset

**9 classes across 3 reptile groups**, 8,579 clean images (after deduplication from 9,040 original):

| Group | Class | Clean Images |
|-------|-------|-------------|
| Snake | *Morelia viridis* (Green Tree Python) | 754 |
| Snake | *Python bivittatus* (Burmese Python) | 1,248 |
| Snake | PRGB_images | 891 |
| Turtle | Asian_Box_Turtles | 1,000 |
| Turtle | Freshwater_Turtles | 1,000 |
| Turtle | Sea_Turtles | 1,000 |
| Monitor Lizard | *Varanus bengalensis* | 996 |
| Monitor Lizard | *Varanus exanthematicus* | 691 |
| Monitor Lizard | *Varanus salvator* | 999 |

Images are automatically split into **train / val / test** (70% / 15% / 15%) by the script after data cleaning.

---

## Data Cleaning

`data_cleaning.py` runs before training to clean each class directory:

1. **Corrupted image detection** — skips unreadable files
2. **Exact deduplication** — MD5 hash matching (461 duplicates removed)
3. **Near-deduplication** — perceptual hash (pHash) via `imagehash`
4. Removed files are archived to `trash/` (not deleted), and a report is saved to `checkpoints/cleaning_report.txt`

---

## Project Structure

```
cnn/
├── snake_skin_classification.py   # Main script (training + evaluation + plotting)
├── data_cleaning.py               # Data cleaning module (dedup + corruption check)
├── checkpoints/                   # Saved model weights and output figures
│   ├── best_cnn.pth
│   ├── best_vit.pth
│   ├── best_hybrid.pth
│   ├── cm_*.png                   # Confusion matrices (per model)
│   ├── curve_*.png                # Training curves (per model)
│   ├── model_comparison.png       # Side-by-side metric bar chart
│   ├── per_class_f1.png           # Per-class F1 grouped bar chart
│   └── cleaning_report.txt        # Data cleaning summary
├── Morelia viridis/               # Raw images, snake class 1
├── Python bivittatus/             # Raw images, snake class 2
├── PRGB_images/                   # Raw images, snake class 3
├── Turtle_images/
│   ├── Asian_Box_Turtles/
│   ├── Freshwater_Turtles/
│   └── Sea_Turtles/
├── Varanus_dataset/
│   ├── Varanus_bengalensis/
│   ├── Varanus_exanthematicus/
│   └── Varanus_salvator/
├── split_data/                    # Auto-generated train/val/test split (gitignored)
└── trash/                         # Archived duplicates/corrupted files from cleaning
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
| Pillow | any recent |
| imagehash | any recent (optional, enables near-dedup) |

GPU tested on **RTX 3050 4GB VRAM**. Runs on CPU as well (slower).

Install dependencies:

```bash
pip install torch torchvision scikit-learn matplotlib seaborn Pillow imagehash
```

---

## How to Run

```bash
python snake_skin_classification.py
```

The script will:
1. Run data cleaning on all raw class directories
2. Auto-split clean images into `split_data/train|val|test`
3. Train CNN → ViT → Hybrid sequentially
4. Save the best checkpoint per model to `checkpoints/`
5. Output confusion matrices, training curves, a final comparison bar chart, and a per-class F1 chart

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
| Epochs | 30 | 50 |
| Learning rate | 1e-4 | 3e-4 |
| Batch size | 16 | 16 |
| Optimizer | AdamW | AdamW |
| Scheduler | CosineAnnealing | CosineAnnealing |
| Label smoothing | 0.1 | 0.1 |
| Early stopping patience | 10 | 10 |

---

## Results

Output figures are saved in `checkpoints/`:

- `model_comparison.png` — Accuracy / F1 / Precision / Recall bar chart across all three models
- `per_class_f1.png` — Per-class F1 score grouped bar chart for all models
- `cm_*.png` — Per-model confusion matrix on the test set
- `curve_*.png` — Per-model train/val loss and accuracy curves

---

## Author

**McYILEI**
