"""Verify every module in src/train imports cleanly under its single public name."""

import importlib
import sys
from pathlib import Path

EXPECTED_TRAIN_MODULES = [
    "train",
    "train.config",
    "train.data",
    "train.metrics",
    "train.model",
    "train.train",
    "train.viz_aug",
]


def test_train_modules_import_by_public_name():
    train_dir = Path(__file__).resolve().parents[1] / "src" / "train"
    discovered = sorted(
        "train" if p.stem == "__init__" else f"train.{p.stem}"
        for p in train_dir.glob("*.py")
    )
    assert discovered == sorted(EXPECTED_TRAIN_MODULES)

    for mod_name in EXPECTED_TRAIN_MODULES:
        mod = importlib.import_module(mod_name)
        assert mod.__name__ == mod_name

    assert not any(name.startswith("src.") for name in sys.modules)
