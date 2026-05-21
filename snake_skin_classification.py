# =============================================================================
# Snake Skin Fine-Grained Classification Comparison Experiment
# Models: CNN Baseline (ResNet18) / Vision Transformer / CNN-Transformer Hybrid
# Environment: Windows + CUDA (local GPU)
# Data: 3 snake species, script auto-splits into train/val/test
# =============================================================================

import os
import random
import shutil
import warnings
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler

import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend, avoids Windows GUI thread issues
import matplotlib.pyplot as plt
import seaborn as sns

from data_cleaning import clean_dataset, discover_class_dirs

warnings.filterwarnings("ignore")

# =============================================================================
# Paths: relative to the script directory, auto-adapts to local environment
# =============================================================================
SCRIPT_DIR  = Path(__file__).resolve().parent   # d:/test/project/cnn
SINGLE_DIR  = str(SCRIPT_DIR)                   # raw class folders reside here
DATA_ROOT   = str(SCRIPT_DIR / "split_data")    # auto-split destination for train/val/test
SAVE_DIR    = str(SCRIPT_DIR / "checkpoints")

# =============================================================================
# 1. Random Seed & Device
# =============================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    if device.type == "cuda":
        print(f"         GPU: {torch.cuda.get_device_name(0)}")
    return device


# =============================================================================
# 2. Hyperparameter Configuration
# =============================================================================

class Config:
    # ── Paths ──────────────────────────────────────────────────────────────
    data_root   = DATA_ROOT
    single_dir  = SINGLE_DIR
    auto_split  = True             # auto-split from single_dir to data_root
    split_ratio = (0.7, 0.15, 0.15)

    # ── Training ──────────────────────────────────────────────────────────
    model_type   = "cnn"           # overridden dynamically at runtime
    num_classes  = 7               # overridden dynamically after class discovery
    batch_size   = 16    # RTX 3050 4GB VRAM: 16 is stable; increase to 24 if headroom allows
    num_epochs   = 30
    lr           = 1e-4
    weight_decay = 1e-4
    img_size     = 224
    seed         = 42
    # Recommended 0 on Windows to avoid DataLoader multiprocess deadlocks
    # Can be set to 2/4 if CPU cores and memory are sufficient
    num_workers  = 0

    # ── Saving ──────────────────────────────────────────────────────────────
    save_dir   = SAVE_DIR
    model_name = "best_model.pth"  # replaced at runtime with per-model filename

    # ── Early Stopping ────────────────────────────────────────────────────
    patience = 10

    # ── CNN backbone ──────────────────────────────────────────────────────
    freeze_backbone = False

    # ── ViT Hyperparameters ────────────────────────────────────────────────────────
    vit_patch_size = 16
    vit_embed_dim  = 192
    vit_depth      = 6
    vit_num_heads  = 3
    vit_mlp_ratio  = 4.0
    vit_dropout    = 0.1

    # ── Hybrid Hyperparameters ─────────────────────────────────────────────────────
    hybrid_trans_dim   = 256
    hybrid_trans_depth = 4
    hybrid_trans_heads = 8


CFG = Config()


# =============================================================================
# 3. Dataset Split (single directory → train/val/test)
# =============================================================================

def auto_split_dataset(src_dir: str, dst_root: str,
                       ratio=(0.7, 0.15, 0.15), seed=42) -> str:
    """
    Copies each class directory to dst_root/train|val|test by ratio.
    Class discovery delegates to discover_class_dirs() so Varanus_dataset/*
    subdirs are handled automatically alongside root-level class folders.
    Skips if destination already exists to avoid duplicate copies.
    """
    assert abs(sum(ratio) - 1.0) < 1e-6
    random.seed(seed)
    dst_path = Path(dst_root)

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    # discover_class_dirs already excludes split_data, trash, __pycache__, etc.
    class_dirs = discover_class_dirs(src_dir, extra_skip={dst_path.name})

    if not class_dirs:
        raise RuntimeError(f"[Dataset] No class subdirectories found in {src_dir}!")

    for cls_dir in class_dirs:
        images = [f for f in sorted(cls_dir.iterdir())
                  if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        random.shuffle(images)
        n = len(images)
        n_train = int(n * ratio[0])
        n_val   = int(n * ratio[1])
        cuts = [0, n_train, n_train + n_val, n]

        for i, split in enumerate(["train", "val", "test"]):
            out_dir = dst_path / split / cls_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            for img in images[cuts[i]:cuts[i + 1]]:
                dst_file = out_dir / img.name
                if not dst_file.exists():
                    shutil.copy2(img, dst_file)

    print(f"[Dataset] Split complete → {dst_root}")
    for split in ["train", "val", "test"]:
        total = sum(1 for _ in (dst_path / split).rglob("*") if _.is_file())
        print(f"          {split:5s}: {total} images")
    return str(dst_path)


# =============================================================================
# 4. Data Augmentation & DataLoader
# =============================================================================

def get_transforms(img_size: int = 224, is_train: bool = True):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def build_dataloaders(cfg: Config):
    if cfg.auto_split:
        data_root = auto_split_dataset(
            cfg.single_dir, cfg.data_root, cfg.split_ratio, cfg.seed)
    else:
        data_root = cfg.data_root

    train_ds = ImageFolder(
        os.path.join(data_root, "train"),
        transform=get_transforms(cfg.img_size, is_train=True))
    val_ds = ImageFolder(
        os.path.join(data_root, "val"),
        transform=get_transforms(cfg.img_size, is_train=False))
    test_ds = ImageFolder(
        os.path.join(data_root, "test"),
        transform=get_transforms(cfg.img_size, is_train=False))

    print(f"[Dataset] Train: {len(train_ds)} | Val: {len(val_ds)} | "
          f"Test: {len(test_ds)}")
    print(f"[Dataset] Classes: {train_ds.classes}")

    loader_kw = dict(batch_size=cfg.batch_size,
                     num_workers=cfg.num_workers,
                     pin_memory=(cfg.num_workers == 0))  # pin_memory with 0 workers

    # WeightedRandomSampler to handle class imbalance after cleaning
    class_counts = np.bincount(train_ds.targets)
    sample_weights = 1.0 / class_counts[train_ds.targets]
    sampler = WeightedRandomSampler(sample_weights,
                                    num_samples=len(sample_weights),
                                    replacement=True)

    train_loader = DataLoader(train_ds, sampler=sampler, **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False,   **loader_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False,   **loader_kw)
    return train_loader, val_loader, test_loader, train_ds.classes


# =============================================================================
# 5. Model Definitions
# =============================================================================

# ── 5-A  CNN Baseline: ResNet18 + pretrained weights ─────────────────────────────────

class CNNBaseline(nn.Module):
    """ResNet18 fine-tune：backbone → Dropout → Linear(num_classes)"""

    def __init__(self, num_classes: int = 3, freeze_backbone: bool = False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        if freeze_backbone:
            for layer in [self.backbone.conv1, self.backbone.bn1,
                          self.backbone.layer1, self.backbone.layer2]:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x):
        return self.backbone(x)


# ── 5-B  Vision Transformer (handwritten from scratch, no timm dependency) ─────────────────────────

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=192):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)          # (B, D, H/P, W/P)
        x = x.flatten(2)          # (B, D, N)
        x = x.transpose(1, 2)     # (B, N, D)
        return x


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer Encoder Block (shared by ViT and Hybrid)"""

    def __init__(self, embed_dim: int, num_heads: int,
                 mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        n = self.norm1(x)
        attn_out, _ = self.attn(n, n, n)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ViTClassifier(nn.Module):
    """
    Handwritten ViT: PatchEmbed → CLS+PosEmbed → N×EncoderBlock → CLS → head
    Trained from scratch (no pretrained weights), lightweight config suited for small/medium datasets.
    """

    def __init__(self, img_size=224, patch_size=16, num_classes=3,
                 embed_dim=192, depth=6, num_heads=3,
                 mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)                    # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)             # (B, N+1, D)
        x = self.dropout(x + self.pos_embed)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])                  # CLS token → logits


# ── 5-C  CNN + Transformer Hybrid ────────────────────────────────────────────

class CNNTransformerHybrid(nn.Module):
    """
    ResNet18 first three stages extract local features → Transformer models global relationships → classification.

    Data flow (224×224 input):
      ResNet18 stem+layer1+2+3 → (B, 256, 14, 14)
      Flatten → (B, 196, 256)
      Linear proj → (B, 196, trans_dim)
      + CLS token & Pos embed → (B, 197, trans_dim)
      Transformer Encoder × depth
      Mean pooling → (B, trans_dim) → Linear → logits
    """

    def __init__(self, num_classes=3, trans_dim=256,
                 trans_depth=4, trans_heads=8,
                 mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        _r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.cnn_backbone = nn.Sequential(
            _r.conv1, _r.bn1, _r.relu, _r.maxpool,
            _r.layer1, _r.layer2, _r.layer3,   # out: (B, 256, 14, 14)
        )
        cnn_channels = 256
        num_tokens   = 14 * 14  # 196

        self.token_proj = nn.Linear(cnn_channels, trans_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, trans_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_tokens + 1, trans_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.dropout = nn.Dropout(dropout)
        self.trans_blocks = nn.Sequential(*[
            TransformerEncoderBlock(trans_dim, trans_heads, mlp_ratio, dropout)
            for _ in range(trans_depth)
        ])
        self.norm = nn.LayerNorm(trans_dim)
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(trans_dim, num_classes),
        )

    def forward(self, x):
        feat = self.cnn_backbone(x)                    # (B, 256, 14, 14)
        B = feat.size(0)
        tokens = feat.flatten(2).transpose(1, 2)       # (B, 196, 256)
        tokens = self.token_proj(tokens)               # (B, 196, trans_dim)

        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)       # (B, 197, trans_dim)
        tokens = self.dropout(tokens + self.pos_embed)

        tokens = self.trans_blocks(tokens)
        tokens = self.norm(tokens)
        pooled = tokens.mean(dim=1)                    # Mean pooling
        return self.head(pooled)


# =============================================================================
# 6. Model Factory
# =============================================================================

def build_model(cfg: Config) -> nn.Module:
    t = cfg.model_type.lower()
    if t == "cnn":
        model = CNNBaseline(cfg.num_classes, cfg.freeze_backbone)
    elif t == "vit":
        model = ViTClassifier(
            img_size=cfg.img_size, patch_size=cfg.vit_patch_size,
            num_classes=cfg.num_classes, embed_dim=cfg.vit_embed_dim,
            depth=cfg.vit_depth, num_heads=cfg.vit_num_heads,
            mlp_ratio=cfg.vit_mlp_ratio, dropout=cfg.vit_dropout)
    elif t == "hybrid":
        model = CNNTransformerHybrid(
            num_classes=cfg.num_classes,
            trans_dim=cfg.hybrid_trans_dim,
            trans_depth=cfg.hybrid_trans_depth,
            trans_heads=cfg.hybrid_trans_heads)
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")

    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {cfg.model_type.upper():6s} | Trainable parameters: {n:,}")
    return model


# =============================================================================
# 7. Evaluation Metrics
# =============================================================================

def compute_metrics(all_labels, all_preds, class_names=None, prefix="") -> dict:
    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec  = recall_score   (all_labels, all_preds, average="macro", zero_division=0)
    f1   = f1_score       (all_labels, all_preds, average="macro", zero_division=0)

    tag = f"[{prefix}] " if prefix else ""
    print(f"{tag}Acc:{acc:.4f}  Prec:{prec:.4f}  Recall:{rec:.4f}  F1:{f1:.4f}")
    if class_names:
        print(classification_report(all_labels, all_preds,
                                    target_names=class_names, digits=4))
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1}


def plot_confusion_matrix(all_labels, all_preds, class_names,
                          title="Confusion Matrix", save_path=None):
    cm = confusion_matrix(all_labels, all_preds)
    n = len(class_names)
    fig_size = max(7, n * 1.1)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size - 1))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0,  fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Confusion matrix saved → {save_path}")
    plt.close(fig)


# =============================================================================
# 8. Training / Validation / Testing
# =============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device, epoch) -> tuple:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(loader):
            print(f"  Epoch[{epoch}] Step[{batch_idx+1}/{len(loader)}] "
                  f"Loss:{loss.item():.4f}")

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device,
             class_names=None, prefix="Val") -> tuple:
    model.eval()
    total_loss, total = 0.0, 0
    all_labels, all_preds = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        total      += images.size(0)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / total
    print(f"[{prefix}] Loss:{avg_loss:.4f}")
    metrics = compute_metrics(all_labels, all_preds, class_names, prefix)
    metrics["loss"] = avg_loss
    return avg_loss, metrics, all_labels, all_preds


# =============================================================================
# 9. Early Stopping
# =============================================================================

class EarlyStopping:
    def __init__(self, patience=7, delta=1e-4):
        self.patience = patience
        self.delta    = delta
        self.best     = float("inf")
        self.counter  = 0

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best - self.delta:
            self.best    = val_loss
            self.counter = 0
        else:
            self.counter += 1
            print(f"[EarlyStopping] {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                return True
        return False


# =============================================================================
# 10. Plotting Utilities
# =============================================================================

def plot_training_curves(history: dict, model_type: str, save_path=None):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training Curves — {model_type.upper()}", fontsize=13)

    axes[0].plot(epochs, history["train_loss"], label="Train", marker="o", ms=3)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   marker="s", ms=3)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train", marker="o", ms=3)
    axes[1].plot(epochs, history["val_acc"],   label="Val",   marker="s", ms=3)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Training curve saved → {save_path}")
    plt.close(fig)


def plot_model_comparison(all_results: dict, save_path=None):
    """
    Bar chart comparing Accuracy / F1 / Precision / Recall across the three models.
    all_results: {"cnn": {...}, "vit": {...}, "hybrid": {...}}
    """
    models  = list(all_results.keys())
    metrics = ["acc", "f1", "precision", "recall"]
    labels  = ["Accuracy", "F1 (macro)", "Precision (macro)", "Recall (macro)"]
    colors  = ["#4C72B0", "#DD8452", "#55A868"]

    x = np.arange(len(metrics))
    width = 0.22

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (m, col) in enumerate(zip(models, colors)):
        vals = [all_results[m].get(k, 0) for k in metrics]
        bars = ax.bar(x + i * width, vals, width, label=m.upper(), color=col)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Test Set — Snake Skin Classification")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Model comparison chart saved → {save_path}")
    plt.close(fig)


def plot_per_class_f1(per_class_results: dict, class_names: list, save_path=None):
    """
    Grouped bar chart: per-class F1 for each model.
    per_class_results: {"cnn": {"ClassName": f1, ...}, "vit": {...}, "hybrid": {...}}
    """
    models = list(per_class_results.keys())
    n_cls  = len(class_names)
    x      = np.arange(n_cls)
    width  = 0.22
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig_w = max(10, n_cls * 1.6)
    fig, ax = plt.subplots(figsize=(fig_w, 5))

    for i, (m, col) in enumerate(zip(models, colors)):
        vals = [per_class_results[m].get(cls, 0.0) for cls in class_names]
        bars = ax.bar(x + i * width, vals, width, label=m.upper(), color=col)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score — Model Comparison")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[Plot] Per-class F1 chart saved → {save_path}")
    plt.close(fig)


# =============================================================================
# 11. Single Model Training Pipeline
# =============================================================================

def train_model(cfg: Config, device,
                train_loader, val_loader, test_loader,
                class_names) -> dict:
    """Train and evaluate one model, returns a dict of test-set metrics."""

    model = build_model(cfg).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=1e-6)
    stopper   = EarlyStopping(patience=cfg.patience)

    history = {"train_loss": [], "train_acc": [],
               "val_loss":   [], "val_acc":   []}

    best_val_loss  = float("inf")
    best_ckpt_path = os.path.join(cfg.save_dir, cfg.model_name)

    print("\n" + "=" * 60)
    print(f"  Start Training | {cfg.model_type.upper()} | {cfg.num_epochs} epochs")
    print("=" * 60)

    for epoch in range(1, cfg.num_epochs + 1):
        print(f"\n{'─'*50}  Epoch {epoch}/{cfg.num_epochs}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_metrics, _, _ = evaluate(
            model, val_loader, criterion, device, class_names, prefix="Val")

        scheduler.step()
        print(f"[LR] {scheduler.get_last_lr()[0]:.2e}")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_metrics["acc"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_type": cfg.model_type,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_acc":  val_metrics["acc"],
                "class_names": class_names,
            }, best_ckpt_path)
            print(f"[Ckpt] Best model saved val_loss={val_loss:.4f} → {best_ckpt_path}")

        if stopper(val_loss):
            print(f"[EarlyStopping] Stopped early at Epoch {epoch}")
            break

    # Plot training curves
    curve_path = os.path.join(cfg.save_dir,
                              f"curve_{cfg.model_type}.png")
    plot_training_curves(history, cfg.model_type, save_path=curve_path)

    # Load best weights and evaluate on test set
    print("\n" + "=" * 60)
    print(f"  Test Set Evaluation [{cfg.model_type.upper()}]")
    print("=" * 60)
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, test_metrics, test_labels, test_preds = evaluate(
        model, test_loader, criterion, device, class_names, prefix="Test")

    cm_path = os.path.join(cfg.save_dir, f"cm_{cfg.model_type}.png")
    plot_confusion_matrix(
        test_labels, test_preds, class_names,
        title=f"Confusion Matrix ({cfg.model_type.upper()})",
        save_path=cm_path)

    # Per-class F1 and weighted F1
    report_dict = classification_report(
        test_labels, test_preds, target_names=class_names,
        output_dict=True, zero_division=0)
    per_class_f1 = {cls: report_dict[cls]["f1-score"] for cls in class_names}
    weighted_f1  = report_dict["weighted avg"]["f1-score"]
    test_metrics["per_class_f1"]  = per_class_f1
    test_metrics["weighted_f1"]   = weighted_f1

    print(f"\n{'='*60}")
    print(f"  [{cfg.model_type.upper()}] Final Test Set Results")
    print(f"{'='*60}")
    for k, v in test_metrics.items():
        if k == "per_class_f1":
            print(f"  {'per_class_f1':12s}:")
            for cls, f in v.items():
                print(f"    {cls:<28}: {f:.4f}")
        else:
            print(f"  {k:12s}: {v:.4f}")

    return test_metrics


# =============================================================================
# 12. Train All Three Models Sequentially and Compare
# =============================================================================

def run_all():
    set_seed(CFG.seed)
    device = get_device()
    os.makedirs(CFG.save_dir, exist_ok=True)

    # ── §0 Data Cleaning (must run before split) ───────────────────────────
    clean_dataset(
        src_dir     = CFG.single_dir,
        trash_dir   = str(Path(CFG.single_dir) / "trash"),
        report_path = str(Path(CFG.save_dir) / "cleaning_report.txt"),
    )

    # Data only needs to be split once
    train_loader, val_loader, test_loader, class_names = build_dataloaders(CFG)
    CFG.num_classes = len(class_names)
    print(f"\n[Info] Num classes = {CFG.num_classes}, class list: {class_names}")

    all_results      = {}
    per_class_all    = {}   # {model_type: {class_name: f1}}

    for model_type in ["cnn", "vit", "hybrid"]:
        CFG.model_type = model_type
        CFG.model_name = f"best_{model_type}.pth"
        CFG.patience   = 10

        # ViT trained from scratch: higher lr and more epochs
        if model_type == "vit":
            CFG.lr         = 3e-4
            CFG.num_epochs = 50
        else:
            CFG.lr         = 1e-4
            CFG.num_epochs = 30

        test_metrics = train_model(
            CFG, device, train_loader, val_loader, test_loader, class_names)
        per_class_all[model_type] = test_metrics.pop("per_class_f1")
        all_results[model_type]   = test_metrics

    # ── Comparison Summary ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  All Models Test Set Comparison Summary")
    print("=" * 60)
    header = (f"{'Model':8s}  {'Acc':>7s}  {'MacroF1':>8s}  "
              f"{'WtdF1':>7s}  {'Prec':>7s}  {'Recall':>7s}")
    print(header)
    print("─" * len(header))
    for m, r in all_results.items():
        print(f"{m.upper():8s}  {r['acc']:7.4f}  {r['f1']:8.4f}  "
              f"{r.get('weighted_f1', 0):7.4f}  "
              f"{r['precision']:7.4f}  {r['recall']:7.4f}")

    cmp_path = os.path.join(CFG.save_dir, "model_comparison.png")
    plot_model_comparison(all_results, save_path=cmp_path)

    pcf1_path = os.path.join(CFG.save_dir, "per_class_f1.png")
    plot_per_class_f1(per_class_all, list(class_names), save_path=pcf1_path)

    print(f"\n[Done] All results saved to {CFG.save_dir}/")


# =============================================================================
# 13. Entry Point
# =============================================================================

if __name__ == "__main__":
    run_all()
