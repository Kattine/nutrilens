"""Extract CLIP image embeddings for all dataset splits.

Uses OpenCLIP ViT-B/32 (OpenAI weights) as a frozen feature extractor. Outputs
one .npz per split containing L2-normalized 512-dim embeddings, string labels,
and source file paths.

Source attribution: OpenCLIP (https://github.com/mlfoundations/open_clip)

Usage:
    python -m scripts.features.clip_features
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = PROCESSED_DIR / "features"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def select_device() -> str:
    """Prefer MPS on Apple Silicon, fall back to CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class CLIPFeatureExtractor:
    """Frozen CLIP image encoder producing L2-normalized embeddings."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or select_device()
        print(f"Loading {MODEL_NAME} ({PRETRAINED}) on {self.device} ...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        self.model = self.model.to(self.device).eval()
        # Embedding dim for ViT-B/32 is 512
        self.embedding_dim = 512

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encode a single PIL image to a normalized 1D embedding."""
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        feat = self.model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Encode a batch of PIL images. Batch size kept modest for MPS memory."""
        tensors = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        feats = self.model.encode_image(tensors)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def encode_directory(
        self,
        split_dir: Path,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, list[str], list[str]]:
        """Encode all images under split_dir/{class}/*.

        Returns (features [N, D], labels [N], paths [N]).
        """
        # Enumerate all images first so we can show a progress bar over the total
        items: list[tuple[Path, str]] = []
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for img in class_dir.iterdir():
                if img.is_file() and img.suffix.lower() in IMG_EXTENSIONS:
                    items.append((img, class_dir.name))

        all_feats: list[np.ndarray] = []
        all_labels: list[str] = []
        all_paths: list[str] = []
        batch_imgs: list[Image.Image] = []
        batch_meta: list[tuple[Path, str]] = []

        def flush() -> None:
            if not batch_imgs:
                return
            feats = self.encode_batch(batch_imgs)
            all_feats.append(feats)
            for path, lbl in batch_meta:
                all_labels.append(lbl)
                all_paths.append(str(path))
            batch_imgs.clear()
            batch_meta.clear()

        for img_path, label in tqdm(items, desc=split_dir.name):
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"  skip (open failed): {img_path} ({e})")
                continue
            batch_imgs.append(img)
            batch_meta.append((img_path, label))
            if len(batch_imgs) >= batch_size:
                flush()
        flush()

        if not all_feats:
            return np.zeros((0, self.embedding_dim), np.float32), [], []
        return np.concatenate(all_feats, axis=0), all_labels, all_paths


def save_features(
    features: np.ndarray,
    labels: list[str],
    paths: list[str],
    out_path: Path,
) -> None:
    """Save features, labels, paths to a single .npz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        features=features,
        labels=np.array(labels),
        paths=np.array(paths),
    )
    print(f"  saved {out_path} (shape={features.shape})")


def main() -> None:
    """Encode train / val / test splits with CLIP and save to .npz."""
    extractor = CLIPFeatureExtractor()
    for split in ["train", "val", "test"]:
        split_dir = PROCESSED_DIR / split
        if not split_dir.exists():
            print(f"  skip: {split_dir} not found")
            continue
        print(f"\n=== Encoding {split} ===")
        feats, labels, paths = extractor.encode_directory(split_dir)
        save_features(feats, labels, paths, FEATURES_DIR / f"{split}.npz")


if __name__ == "__main__":
    main()