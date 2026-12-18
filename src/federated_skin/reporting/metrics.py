"""Common metrics for multiclass and binary feature experiments."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    auc, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, roc_auc_score,
)


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    scores: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    truth = np.asarray(y_true).astype(str)
    pred = np.asarray(y_pred).astype(str)
    label_list = list(labels) if labels is not None else sorted(set(truth) | set(pred))
    result: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=label_list, average="macro", zero_division=0)),
        "labels": label_list,
        "confusion_matrix": confusion_matrix(truth, pred, labels=label_list).tolist(),
    }
    if len(label_list) == 2:
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=label_list).ravel()
        result["positive_label"] = label_list[1]
        result["sensitivity"] = float(tp / (tp + fn)) if tp + fn else 0.0
        result["specificity"] = float(tn / (tn + fp)) if tn + fp else 0.0
        result["precision"] = float(precision_score(
            truth, pred, pos_label=label_list[1], zero_division=0,
        ))
        result["f1"] = float(f1_score(
            truth, pred, pos_label=label_list[1], zero_division=0,
        ))
        if scores is not None:
            try:
                result["auc_roc"] = float(roc_auc_score(truth, scores))
            except ValueError:
                result["auc_roc"] = None
            try:
                precision, recall, _ = precision_recall_curve(
                    truth == label_list[1], scores,
                )
                result["pr_auc"] = float(auc(recall, precision))
            except ValueError:
                result["pr_auc"] = None
    return result


def apply_label_mapping(y: Sequence[str], mapping: dict[str, str] | None) -> np.ndarray:
    """Apply an explicit label mapping; no default clinical grouping is assumed."""
    labels = np.asarray(y).astype(str)
    if mapping is None:
        return labels
    if set(mapping.values()) != {"0", "1"}:
        raise ValueError("El mapeo configurado debe definir globalmente las clases '0' y '1'.")
    absent = sorted(set(labels) - set(mapping))
    if absent:
        raise ValueError(f"El mapeo binario no define etiquetas presentes: {absent}")
    mapped = np.asarray([mapping[label] for label in labels])
    return mapped
