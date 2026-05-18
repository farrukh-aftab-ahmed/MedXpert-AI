"""Medical-specific evaluation metrics.

Provides AUC-ROC, sensitivity, specificity, Cohen's kappa, and
confusion-matrix utilities for multi-class medical classification.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class ClassificationReport:
    accuracy: float
    sensitivity: np.ndarray
    specificity: np.ndarray
    precision: np.ndarray
    f1_scores: np.ndarray
    auc_per_class: np.ndarray
    cohens_kappa: float
    confusion_matrix: np.ndarray
    class_names: list[str] = field(default_factory=list)


def compute_sensitivity(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """True positive rate per class."""
    sens = np.zeros(num_classes)
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        sens[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return sens


def compute_specificity(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """True negative rate per class."""
    spec = np.zeros(num_classes)
    for c in range(num_classes):
        tn = np.sum((y_pred != c) & (y_true != c))
        fp = np.sum((y_pred == c) & (y_true != c))
        spec[c] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return spec


def compute_precision(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    prec = np.zeros(num_classes)
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        prec[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return prec


def cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Cohen's kappa for inter-rater agreement."""
    n = len(y_true)
    if n == 0:
        return 0.0
    po = np.sum(y_true == y_pred) / n
    classes = np.unique(np.concatenate([y_true, y_pred]))
    pe = sum(
        (np.sum(y_true == c) / n) * (np.sum(y_pred == c) / n)
        for c in classes
    )
    return (po - pe) / (1 - pe) if (1 - pe) != 0 else 0.0


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def auc_roc_ovr(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """One-vs-rest AUC-ROC per class using trapezoidal rule."""
    aucs = np.zeros(num_classes)
    for c in range(num_classes):
        binary = (y_true == c).astype(np.int32)
        scores = y_probs[:, c]
        sorted_idx = np.argsort(-scores)
        binary_sorted = binary[sorted_idx]

        tps = np.cumsum(binary_sorted)
        fps = np.cumsum(1 - binary_sorted)
        total_pos = tps[-1] if len(tps) > 0 else 0
        total_neg = fps[-1] if len(fps) > 0 else 0

        if total_pos == 0 or total_neg == 0:
            aucs[c] = 0.0
            continue

        tpr = tps / total_pos
        fpr = fps / total_neg
        tpr = np.concatenate([[0], tpr])
        fpr = np.concatenate([[0], fpr])
        aucs[c] = np.trapz(tpr, fpr)
    return aucs


def build_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray | None = None,
    class_names: Sequence[str] | None = None,
) -> ClassificationReport:
    num_classes = max(y_true.max(), y_pred.max()) + 1
    cm = confusion_matrix(y_true, y_pred, num_classes)
    auc = (
        auc_roc_ovr(y_true, y_probs, num_classes)
        if y_probs is not None
        else np.zeros(num_classes)
    )
    return ClassificationReport(
        accuracy=float(np.sum(y_true == y_pred) / len(y_true)),
        sensitivity=compute_sensitivity(y_true, y_pred, num_classes),
        specificity=compute_specificity(y_true, y_pred, num_classes),
        precision=compute_precision(y_true, y_pred, num_classes),
        f1_scores=2
        * compute_precision(y_true, y_pred, num_classes)
        * compute_sensitivity(y_true, y_pred, num_classes)
        / (
            compute_precision(y_true, y_pred, num_classes)
            + compute_sensitivity(y_true, y_pred, num_classes)
            + 1e-12
        ),
        auc_per_class=auc,
        cohens_kappa=cohens_kappa(y_true, y_pred),
        confusion_matrix=cm,
        class_names=list(class_names) if class_names else [str(i) for i in range(num_classes)],
    )
