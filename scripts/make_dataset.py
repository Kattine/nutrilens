"""Food-11 dataset preparation.

The Food-11 download already provides a 3-way split (training/validation/
evaluation). This script copies those splits into the project's expected
layout (data/processed/{train,val,test}/{class}/), normalizing the split
names, and writes a per-class summary CSV.

Expected raw layout:
    data/raw/archive/training/{class_name}/*.jpg
    data/raw/archive/validation/{class_name}/*.jpg
    data/raw/archive/evaluation/{class_name}/*.jpg

Output layout:
    data/processed/train/{class_name}/*.jpg
    data/processed/val/{class_name}/*.jpg
    data/processed/test/{class_name}/*.jpg
    data/processed/split_summary.csv

Usage:
    python -m scripts.make_dataset
"""
from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/archive")
PROCESSED_DIR = Path("data/processed")
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Map dataset-provided split name → project-standard split name.
SPLIT_RENAME = {
    "training": "train",
    "validation": "val",
    "evaluation": "test",
}


def count_images(split_dir: Path) -> dict[str, int]:
    """Return {class_name: image_count} for one split directory."""
    counts: dict[str, int] = {}
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        n = sum(
            1
            for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS
        )
        counts[class_dir.name] = n
    return counts


def copy_split(src_split_dir: Path, dst_split_dir: Path) -> int:
    """Copy class-organized images from src to dst. Returns number copied."""
    n_copied = 0
    for class_dir in sorted(p for p in src_split_dir.iterdir() if p.is_dir()):
        dst_class_dir = dst_split_dir / class_dir.name
        dst_class_dir.mkdir(parents=True, exist_ok=True)
        for img in class_dir.iterdir():
            if not (img.is_file() and img.suffix.lower() in IMG_EXTENSIONS):
                continue
            dst = dst_class_dir / img.name
            if not dst.exists():
                shutil.copy2(img, dst)
                n_copied += 1
    return n_copied


def build_summary_dataframe(splits_counts: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Build a long-format DataFrame of per-split per-class image counts."""
    rows = []
    for split_name, class_counts in splits_counts.items():
        for cls, n in class_counts.items():
            rows.append({"split": split_name, "class": cls, "count": n})
    return pd.DataFrame(rows).sort_values(["split", "class"]).reset_index(drop=True)


def print_summary(df: pd.DataFrame) -> None:
    """Pretty-print a wide-format split-by-class table to stdout."""
    pivot = (
        df.pivot(index="class", columns="split", values="count")
        .fillna(0)
        .astype(int)
    )
    # Force standard column order if all present
    ordered_cols = [c for c in ["train", "val", "test"] if c in pivot.columns]
    pivot = pivot[ordered_cols]
    pivot["total"] = pivot.sum(axis=1)

    print("\nPer-class image counts:")
    print(pivot.to_string())
    print(f"\nNumber of classes: {len(pivot)}")
    print(f"Total images: {int(pivot['total'].sum())}")
    for col in ordered_cols:
        print(f"  {col}: {int(pivot[col].sum())}")


def main() -> None:
    """Copy the pre-split Food-11 archive into the project's standard layout."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw directory not found: {RAW_DIR}. "
            f"Download Food-11 from Kaggle and unzip into data/raw/archive/."
        )

    missing = [s for s in SPLIT_RENAME if not (RAW_DIR / s).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing expected raw subdirectories: {missing}. "
            f"Found instead: {[p.name for p in RAW_DIR.iterdir()]}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Copying pre-split data from {RAW_DIR} → {PROCESSED_DIR} ...")
    splits_counts: dict[str, dict[str, int]] = {}
    for src_name, dst_name in SPLIT_RENAME.items():
        src = RAW_DIR / src_name
        dst = PROCESSED_DIR / dst_name
        n = copy_split(src, dst)
        splits_counts[dst_name] = count_images(dst)
        print(f"  {src_name} → {dst_name}: copied {n} new images")

    df = build_summary_dataframe(splits_counts)
    summary_path = PROCESSED_DIR / "split_summary.csv"
    df.to_csv(summary_path, index=False)
    print_summary(df)
    print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()