"""Tests for pure-NumPy classification, variety, and worst-group metrics."""

import ast
import inspect

import numpy as np
import pytest
import train.metrics as metrics_mod
from train.metrics import compute_classification_metrics, confusion_matrix_counts


def test_metrics_module_has_no_torch_dependency():
    tree = ast.parse(inspect.getsource(metrics_mod))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name == "torch" or name.startswith("torch.") for name in imported)


def test_confusion_matrix_orientation():
    # 0 -> 0 (x2), 0 -> 1 (x1), 2 -> 0 (x1)
    y_true = np.array([0, 0, 0, 2])
    y_pred = np.array([0, 0, 1, 0])
    cm = confusion_matrix_counts(y_true, y_pred, num_classes=3)

    expected = np.array([
        [2, 1, 0],  # true 0: two 0s, one 1
        [0, 0, 0],  # true 1: none
        [1, 0, 0],  # true 2: one predicted 0
    ])
    np.testing.assert_array_equal(cm, expected)


def test_hand_computed_metrics_and_worst_group():
    classes = ["blast", "brown_spot", "normal"]
    # 6 samples:
    # blast (0): 2 samples (1 correct -> rec 0.5; pred 0 total: 2 -> prec 0.5 -> f1 0.5)
    # brown_spot (1): 1 sample (1 correct -> rec 1.0; pred 1 total: 2 -> prec 0.5 -> f1 2/3)
    # normal (2): 3 samples (2 correct, 1 pred blast -> rec 2/3, far 1/3; pred 2 total: 2 -> prec 1.0 -> f1 0.8)
    y_true = np.array([0, 0, 1, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 2, 2, 0])
    varieties = np.array(["V1", "V1", "V2", "V1", "V1", "V2"])

    # With min_group_size=2:
    # Included groups: blast/V1 (n=2, acc=0.5), normal/V1 (n=2, acc=1.0)
    # Excluded groups: brown_spot/V2 (n=1), normal/V2 (n=1) -> 2 excluded groups, 2 excluded images
    metrics, _ = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        classes=classes,
        varieties=varieties,
        min_group_size=2,
        low_support_threshold=20,
    )

    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["n_classes_in_macro_f1"] == 3
    expected_macro_f1 = (0.5 + (2 / 3) + 0.8) / 3.0
    assert metrics["macro_f1"] == pytest.approx(expected_macro_f1)
    assert metrics["healthy_recall"] == pytest.approx(2 / 3)
    assert metrics["false_alarm_rate"] == pytest.approx(1 / 3)

    assert metrics["worst_group_accuracy"] == pytest.approx(0.5)
    assert metrics["worst_group"]["group"] == "blast/V1"
    assert metrics["worst_group"]["excluded_groups"] == 2
    assert metrics["worst_group"]["excluded_images"] == 2

    assert metrics["by_variety"]["V1"]["n"] == 4
    assert metrics["by_variety"]["V1"]["accuracy"] == pytest.approx(0.75)
    assert metrics["by_variety"]["V2"]["n"] == 2
    assert metrics["by_variety"]["V2"]["accuracy"] == pytest.approx(0.5)


def test_low_support_flag_threshold():
    classes = ["rare", "common"]
    # rare: 19 images (< 20 -> flagged), common: 20 images (>= 20 -> not flagged)
    y_true = np.array([0] * 19 + [1] * 20)
    y_pred = y_true.copy()
    varieties = np.array(["ADT45"] * len(y_true))

    metrics, _ = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        classes=classes,
        varieties=varieties,
        min_group_size=20,
        low_support_threshold=20,
    )
    assert metrics["n_classes_in_macro_f1"] == 2
    assert metrics["per_class"]["rare"]["support"] == 19
    assert metrics["per_class"]["rare"]["low_support"] is True
    assert metrics["per_class"]["common"]["support"] == 20
    assert metrics["per_class"]["common"]["low_support"] is False
