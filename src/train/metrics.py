"""Pure NumPy evaluation metrics for disease classification (no torch dependency)."""

from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Compute raw confusion matrix of shape (num_classes, num_classes).

    Rows represent true class indices and columns represent predicted class indices.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.shape != y_pred_arr.shape or y_true_arr.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays of equal length.")
    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute confusion matrix on empty predictions.")
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if (
        y_true_arr.min() < 0
        or y_true_arr.max() >= num_classes
        or y_pred_arr.min() < 0
        or y_pred_arr.max() >= num_classes
    ):
        raise ValueError(f"Class indices must lie in [0, {num_classes - 1}].")

    flat_idx = y_true_arr * num_classes + y_pred_arr
    return np.bincount(flat_idx, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    varieties: np.ndarray,
    min_group_size: int = 20,
    low_support_threshold: int = 20,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Compute overall, per-class, by-variety, worst-group, and healthy-class metrics.

    macro_f1 is the unweighted mean of F1 over classes with support > 0 in y_true,
    so splits lacking certain classes (such as the Ponni stress split missing
    bacterial_leaf_streak) do not dilute macro-F1 with absent categories while
    matching standard macro-F1 whenever all classes appear.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    var_arr = np.asarray(varieties, dtype=object)

    if not (len(y_true_arr) == len(y_pred_arr) == len(var_arr)):
        raise ValueError("y_true, y_pred, and varieties must have identical length.")
    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute metrics on an empty split.")

    num_classes = len(classes)
    cm = confusion_matrix_counts(y_true_arr, y_pred_arr, num_classes)
    correct = y_true_arr == y_pred_arr
    accuracy = float(correct.mean())

    per_class: dict[str, dict[str, Any]] = {}
    present_f1s: list[float] = []

    for idx, cls_name in enumerate(classes):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        support = int(cm[idx, :].sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / support) if support > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        per_class[cls_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "low_support": bool(support < low_support_threshold),
        }
        if support > 0:
            present_f1s.append(f1)

    n_classes_in_macro_f1 = len(present_f1s)
    macro_f1 = float(np.mean(present_f1s)) if present_f1s else 0.0

    # Healthy ("normal") metrics
    if "normal" in classes:
        normal_idx = classes.index("normal")
        normal_mask = y_true_arr == normal_idx
        n_normal = int(normal_mask.sum())
        if n_normal > 0:
            tp_normal = int((y_pred_arr[normal_mask] == normal_idx).sum())
            healthy_recall: float | None = float(tp_normal / n_normal)
            false_alarm_rate: float | None = float((n_normal - tp_normal) / n_normal)
        else:
            healthy_recall = None
            false_alarm_rate = None
    else:
        healthy_recall = None
        false_alarm_rate = None

    # Accuracy by variety
    by_variety: dict[str, dict[str, Any]] = {}
    for variety_val in sorted({str(v) for v in var_arr}):
        mask = np.array([str(v) == variety_val for v in var_arr], dtype=bool)
        by_variety[variety_val] = {
            "n": int(mask.sum()),
            "accuracy": float(correct[mask].mean()),
        }

    # Accuracy by (label x variety) group and min_group_size worst-group threshold
    true_labels = np.array([classes[i] for i in y_true_arr], dtype=object)
    group_pairs = sorted({(str(lbl), str(var)) for lbl, var in zip(true_labels, var_arr)})

    by_label_variety: dict[str, dict[str, Any]] = {}
    eligible_groups: list[tuple[str, dict[str, Any]]] = []
    excluded_groups = 0
    excluded_images = 0

    for lbl, var in group_pairs:
        mask = np.array(
            [str(l) == lbl and str(v) == var for l, v in zip(true_labels, var_arr)],
            dtype=bool,
        )
        n_group = int(mask.sum())
        acc_group = float(correct[mask].mean())
        included = bool(n_group >= min_group_size)
        key = f"{lbl}/{var}"

        entry = {
            "label": lbl,
            "variety": var,
            "n": n_group,
            "accuracy": acc_group,
            "included": included,
        }
        by_label_variety[key] = entry

        if included:
            eligible_groups.append((key, entry))
        else:
            excluded_groups += 1
            excluded_images += n_group

    if eligible_groups:
        worst_key, worst_entry = min(eligible_groups, key=lambda item: item[1]["accuracy"])
        worst_group_accuracy: float | None = float(worst_entry["accuracy"])
        worst_group_info: dict[str, Any] = {
            "accuracy": worst_group_accuracy,
            "group": worst_key,
            "n": worst_entry["n"],
            "min_group_size": int(min_group_size),
            "included_groups": len(eligible_groups),
            "excluded_groups": excluded_groups,
            "excluded_images": excluded_images,
        }
    else:
        worst_group_accuracy = None
        worst_group_info = {
            "accuracy": None,
            "group": None,
            "n": None,
            "min_group_size": int(min_group_size),
            "included_groups": 0,
            "excluded_groups": excluded_groups,
            "excluded_images": excluded_images,
        }

    metrics = {
        "n_samples": int(len(y_true_arr)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "n_classes_in_macro_f1": n_classes_in_macro_f1,
        "healthy_recall": healthy_recall,
        "false_alarm_rate": false_alarm_rate,
        "worst_group_accuracy": worst_group_accuracy,
        "worst_group": worst_group_info,
        "per_class": per_class,
        "by_variety": by_variety,
        "by_label_variety": by_label_variety,
    }
    return metrics, cm
