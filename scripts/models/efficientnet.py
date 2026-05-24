"""EfficientNet-B0 two-stage fine-tuning for Food-11.

Pretrained on ImageNet via `timm`, fine-tuned in two phases:
  1. Freeze backbone, train only the classifier head (5 epochs)
  2. Unfreeze all parameters, train end-to-end at smaller LR (5 epochs)

Augmentation: RandomResizedCrop + horizontal flip + color jitter, plus
standard ImageNet normalization. Validation uses center-crop only.

Designed to run on:
- Local Apple Silicon (MPS) — slower, no batch parallelism over 64
- Google Colab T4 — faster, used for the canonical run

Usage:
    python -m scripts.models.efficientnet --data-root data/processed --epochs-head 5 --epochs-full 5
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

DEFAULT_DATA_ROOT = Path("data/processed")
DEFAULT_MODEL_DIR = Path("models")
DEFAULT_OUTPUT_DIR = Path("data/outputs")

# ImageNet normalization for pretrained models
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    """Hyperparameters for two-stage fine-tuning."""

    data_root: Path
    model_dir: Path
    output_dir: Path
    batch_size: int = 64
    num_workers: int = 4
    img_size: int = 224
    epochs_head: int = 5
    epochs_full: int = 5
    lr_head: float = 1e-3
    lr_full: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 42


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform)."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.143)),  # 256 if img_size=224
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def build_dataloaders(
    cfg: TrainConfig,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Return (train_loader, val_loader, test_loader, class_names)."""
    train_tf, eval_tf = build_transforms(cfg.img_size)
    train_ds = datasets.ImageFolder(cfg.data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(cfg.data_root / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(cfg.data_root / "test", transform=eval_tf)

    common = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)

    return train_loader, val_loader, test_loader, train_ds.classes


def build_model(num_classes: int) -> nn.Module:
    """Create EfficientNet-B0 with a fresh classifier head sized to num_classes."""
    return timm.create_model("efficientnet_b0", pretrained=True, num_classes=num_classes)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze all params except the classifier."""
    classifier_name = "classifier"
    for name, p in model.named_parameters():
        p.requires_grad = trainable or name.startswith(classifier_name)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (accuracy, y_true, y_pred) on a DataLoader."""
    model.eval()
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
    return correct / max(total, 1), np.concatenate(ys), np.concatenate(ps)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    desc: str,
) -> float:
    """Run one training epoch; return mean loss."""
    model.train()
    losses: list[float] = []
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def run_training(cfg: TrainConfig) -> dict:
    """Two-stage fine-tune; save best (by val accuracy) checkpoint."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = select_device()
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, classes = build_dataloaders(cfg)
    print(f"Classes: {classes}")
    print(
        f"Sizes: train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}"
    )

    model = build_model(num_classes=len(classes)).to(device)

    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    best_path = cfg.model_dir / "efficientnet_b0.pt"
    history: list[dict] = []

    # --- Stage 1: head only ---
    print("\n=== Stage 1: classifier head only ===")
    set_backbone_trainable(model, trainable=False)
    head_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in head_params):,}")
    optimizer = torch.optim.AdamW(head_params, lr=cfg.lr_head, weight_decay=cfg.weight_decay)

    for epoch in range(cfg.epochs_head):
        loss = train_one_epoch(model, train_loader, optimizer, device, f"S1 ep{epoch+1}")
        val_acc, _, _ = evaluate_loader(model, val_loader, device)
        print(f"  S1 epoch {epoch+1}: loss={loss:.4f}  val_acc={val_acc:.4f}")
        history.append({"stage": 1, "epoch": epoch + 1, "loss": loss, "val_acc": val_acc})
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes, "config": cfg.__dict__},
                best_path,
            )

    # --- Stage 2: full network ---
    print("\n=== Stage 2: full network ===")
    set_backbone_trainable(model, trainable=True)
    all_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in all_params):,}")
    optimizer = torch.optim.AdamW(all_params, lr=cfg.lr_full, weight_decay=cfg.weight_decay)

    for epoch in range(cfg.epochs_full):
        loss = train_one_epoch(model, train_loader, optimizer, device, f"S2 ep{epoch+1}")
        val_acc, _, _ = evaluate_loader(model, val_loader, device)
        print(f"  S2 epoch {epoch+1}: loss={loss:.4f}  val_acc={val_acc:.4f}")
        history.append({"stage": 2, "epoch": epoch + 1, "loss": loss, "val_acc": val_acc})
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes, "config": cfg.__dict__},
                best_path,
            )

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Best checkpoint saved to: {best_path}")

    # --- Final test evaluation with best ckpt ---
    print("\nLoading best checkpoint for test evaluation ...")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_acc, y_true, y_pred = evaluate_loader(model, test_loader, device)
    print(f"Test accuracy (raw): {test_acc:.4f}")

    history_path = cfg.output_dir / "tuning" / "efficientnet" / "training_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(
            {
                "history": history,
                "best_val_acc": best_val_acc,
                "test_acc_raw": test_acc,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()},
            },
            f,
            indent=2,
        )
    print(f"Training history saved to: {history_path}")

    return {
        "best_val_acc": best_val_acc,
        "test_acc_raw": test_acc,
        "classes": classes,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--epochs-head", type=int, default=5)
    p.add_argument("--epochs-full", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        data_root=args.data_root,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs_head=args.epochs_head,
        epochs_full=args.epochs_full,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()