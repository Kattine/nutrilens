"""Shared evaluation utilities for all NutriLens models.

All three models (naive, CLIP+XGBoost, EfficientNet) call into these functions
so metric computation is identical across models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)


@dataclass
class EvaluationResult:
    """Container for one model's evaluation on one dataset."""

    model_name: str
    split_name: str
    macro_f1: float
    top1_accuracy: float
    top3_accuracy: float | None
    per_class_f1: dict[str, float]
    confusion: np.ndarray
    class_names: list[str]
    classification_report_text: str = field(repr=False)

    def to_summary_row(self) -> dict[str, float | str]:
        return {
            "model": self.model_name,
            "split": self.split_name,
            "macro_f1": round(self.macro_f1, 4),
            "top1_accuracy": round(self.top1_accuracy, 4),
            "top3_accuracy": (
                round(self.top3_accuracy, 4) if self.top3_accuracy is not None else None
            ),
        }


def evaluate(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_names: Sequence[str],
    model_name: str,
    split_name: str,
    y_proba: np.ndarray | None = None,
) -> EvaluationResult:
    """Compute Macro-F1, Top-1, Top-3, per-class F1, and confusion matrix.

    Args:
        y_true: ground-truth class labels (strings).
        y_pred: predicted class labels (strings).
        class_names: sorted list of all class names, defining label order.
        model_name: free-form name used in reports.
        split_name: 'test', 'val', 'real_world', etc.
        y_proba: optional (N, C) probability matrix for Top-K accuracy.
                 Columns must match class_names ordering.
    """
    class_names = list(class_names)
    macro_f1 = f1_score(y_true, y_pred, labels=class_names, average="macro", zero_division=0)
    top1 = accuracy_score(y_true, y_pred)

    top3: float | None = None
    if y_proba is not None and y_proba.shape[1] >= 3:
        # top_k_accuracy_score wants integer-encoded labels
        label_to_idx = {c: i for i, c in enumerate(class_names)}
        y_true_idx = [label_to_idx[y] for y in y_true]
        top3 = top_k_accuracy_score(y_true_idx, y_proba, k=3, labels=range(len(class_names)))

    per_class_f1_array = f1_score(
        y_true, y_pred, labels=class_names, average=None, zero_division=0
    )
    per_class_f1 = dict(zip(class_names, per_class_f1_array.tolist()))

    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    report_text = classification_report(
        y_true, y_pred, labels=class_names, zero_division=0
    )

    return EvaluationResult(
        model_name=model_name,
        split_name=split_name,
        macro_f1=macro_f1,
        top1_accuracy=top1,
        top3_accuracy=top3,
        per_class_f1=per_class_f1,
        confusion=cm,
        class_names=class_names,
        classification_report_text=report_text,
    )


def plot_confusion_matrix(
    result: EvaluationResult,
    out_path: Path,
    normalize: bool = True,
    figsize: tuple[float, float] = (9, 7),
) -> None:
    """Save a confusion matrix figure (colorblind-friendly palette)."""
    cm = result.confusion.astype(float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, where=row_sums != 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="viridis",  # colorblind-friendly
        xticklabels=result.class_names,
        yticklabels=result.class_names,
        cbar=True,
    )
    plt.title(f"{result.model_name} on {result.split_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_per_class_f1(
    result: EvaluationResult,
    out_path: Path,
    figsize: tuple[float, float] = (9, 5),
) -> None:
    """Save a per-class F1 bar chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(result.per_class_f1.items(), key=lambda kv: kv[1])
    classes, scores = zip(*items)

    plt.figure(figsize=figsize)
    sns.barplot(x=list(scores), y=list(classes), color="steelblue")
    plt.xlabel("F1 score")
    plt.title(f"Per-class F1: {result.model_name} on {result.split_name}")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def append_to_results_table(result: EvaluationResult, csv_path: Path) -> pd.DataFrame:
    """Append a one-row summary to a cumulative CSV; returns the full table."""
    row = result.to_summary_row()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)
    return df