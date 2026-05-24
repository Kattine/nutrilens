"""Naive majority-class baseline for Food-11.

Always predicts the most frequent training class. Establishes the lower-bound
reference any meaningful model must exceed.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from scripts.evaluation import (
    append_to_results_table,
    evaluate,
    plot_confusion_matrix,
    plot_per_class_f1,
)

PROCESSED_DIR = Path("data/processed")
OUTPUTS_DIR = Path("data/outputs")
RESULTS_CSV = OUTPUTS_DIR / "results_summary.csv"


class MajorityClassClassifier:
    """Predicts the training-set mode for every input."""

    def __init__(self) -> None:
        self.majority_class_: str | None = None
        self.classes_: list[str] = []

    def fit(self, labels: Sequence[str]) -> "MajorityClassClassifier":
        counts = Counter(labels)
        self.majority_class_ = counts.most_common(1)[0][0]
        self.classes_ = sorted(counts.keys())
        return self

    def predict(self, n_samples: int) -> list[str]:
        if self.majority_class_ is None:
            raise RuntimeError("Call fit() first.")
        return [self.majority_class_] * n_samples

    def predict_proba(self, n_samples: int) -> np.ndarray:
        """Return one-hot probabilities at the majority class column."""
        if self.majority_class_ is None:
            raise RuntimeError("Call fit() first.")
        proba = np.zeros((n_samples, len(self.classes_)), dtype=float)
        majority_idx = self.classes_.index(self.majority_class_)
        proba[:, majority_idx] = 1.0
        return proba


def load_labels_from_directory(split_dir: Path) -> list[str]:
    """Return class labels for all images in a class-organized split directory."""
    labels: list[str] = []
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        for img in class_dir.iterdir():
            if img.is_file():
                labels.append(class_dir.name)
    return labels


def main() -> None:
    """Train the majority baseline on train split and evaluate on test split."""
    train_labels = load_labels_from_directory(PROCESSED_DIR / "train")
    test_labels = load_labels_from_directory(PROCESSED_DIR / "test")

    model = MajorityClassClassifier().fit(train_labels)
    print(f"Majority class: {model.majority_class_}")

    y_pred = model.predict(len(test_labels))
    y_proba = model.predict_proba(len(test_labels))

    result = evaluate(
        y_true=test_labels,
        y_pred=y_pred,
        class_names=model.classes_,
        model_name="naive_majority",
        split_name="test",
        y_proba=y_proba,
    )

    print(f"\nMacro-F1: {result.macro_f1:.4f}")
    print(f"Top-1 Accuracy: {result.top1_accuracy:.4f}")
    print(f"Top-3 Accuracy: {result.top3_accuracy}")
    print("\nClassification report:")
    print(result.classification_report_text)

    plot_confusion_matrix(
        result, OUTPUTS_DIR / "figures" / "naive_confusion_matrix.png"
    )
    plot_per_class_f1(
        result, OUTPUTS_DIR / "figures" / "naive_per_class_f1.png"
    )
    append_to_results_table(result, RESULTS_CSV)
    print(f"\nResults appended to {RESULTS_CSV}")


if __name__ == "__main__":
    main()