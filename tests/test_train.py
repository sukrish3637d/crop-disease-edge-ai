"""End-to-end CPU smoke tests for training, eval-only, overfit guard, CUDA guard, and viz_aug."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from train.config import TrainConfig
from train.train import (
    parse_eval_splits,
    resolve_device,
    run_eval_only,
    run_overfit_sanity,
    run_training,
)
from train.viz_aug import generate_aug_grid


def _create_synthetic_dataset(
    root: Path,
    n_per_class_per_split: int = 2,
    splits: tuple[str, ...] = ("train", "val"),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    classes = ["blast", "brown_spot", "normal"]
    varieties = ["ADT45", "CO51"]
    rows = []
    rng = np.random.default_rng(7)

    idx = 0
    for split_name in splits:
        for cls in classes:
            for j in range(n_per_class_per_split):
                img_path = root / f"{split_name}_{cls}_{j}.jpg"
                arr = rng.integers(0, 255, size=(96, 72, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG")
                rows.append({
                    "file_path": str(img_path),
                    "image_id": img_path.name,
                    "label": cls,
                    "variety": varieties[idx % len(varieties)],
                    "age": 45,
                    "split": split_name,
                })
                idx += 1

    split_csv = root / "split.csv"
    pd.DataFrame(rows).to_csv(split_csv, index=False)
    return split_csv


def test_parse_eval_splits():
    assert parse_eval_splits("val") == ("val",)
    assert parse_eval_splits("val, test, stress") == ("val", "test", "stress")

    with pytest.raises(ValueError, match="Invalid split in eval_splits"):
        parse_eval_splits("val,train")


def test_cuda_requested_when_unavailable_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")


def test_smoke_training_and_viz_aug_on_cpu(tmp_path: Path):
    split_csv = _create_synthetic_dataset(tmp_path / "imgs", n_per_class_per_split=2)
    out_dir = tmp_path / "runs"

    cfg = TrainConfig(
        name="smoke",
        backbone="mobilenet_v3_large",
        pretrained=False,
        image_width=64,
        image_height=64,
        seed=42,
        batch_size=3,
        max_epochs=2,
        patience=2,
        num_workers=0,
        device="cpu",
        min_group_size=1,
        split_csv=str(split_csv),
        output_dir=str(out_dir),
    )

    run_dir = run_training(cfg)

    for rel in (
        "config.yaml",
        "classes.json",
        "history.csv",
        "best.pt",
        "logits_val.npy",
        "val/metrics.json",
        "val/confusion_matrix.csv",
        "val/predictions.csv",
    ):
        assert (run_dir / rel).is_file(), f"Missing artifact: {rel}"

    metrics = json.loads((run_dir / "val" / "metrics.json").read_text(encoding="utf-8"))
    for key in (
        "accuracy",
        "macro_f1",
        "n_classes_in_macro_f1",
        "per_class",
        "by_variety",
        "by_label_variety",
        "worst_group_accuracy",
        "worst_group",
        "healthy_recall",
        "false_alarm_rate",
    ):
        assert key in metrics

    history = pd.read_csv(run_dir / "history.csv")
    assert len(history) == 2

    grid_path = generate_aug_grid(cfg)
    assert grid_path.is_file()


def test_eval_only_matches_training_val_logits_and_runs_without_val(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    split_csv = _create_synthetic_dataset(
        tmp_path / "imgs",
        n_per_class_per_split=2,
        splits=("train", "val", "test"),
    )
    out_dir = tmp_path / "runs"

    cfg = TrainConfig(
        name="eval_only_smoke",
        backbone="mobilenet_v3_large",
        pretrained=False,
        image_width=64,
        image_height=64,
        seed=42,
        batch_size=3,
        max_epochs=1,
        patience=2,
        num_workers=0,
        device="cpu",
        min_group_size=1,
        split_csv=str(split_csv),
        output_dir=str(out_dir),
    )

    run_dir = run_training(cfg)
    orig_val_logits = np.load(run_dir / "logits_val.npy")

    # Remove val artifacts and regenerate via eval-only
    (run_dir / "logits_val.npy").unlink()
    shutil.rmtree(run_dir / "val")

    run_eval_only(run_dir, eval_splits=("val",))
    new_val_logits = np.load(run_dir / "logits_val.npy")
    assert np.array_equal(new_val_logits, orig_val_logits)
    assert (run_dir / "val" / "metrics.json").is_file()

    # Also verify eval-only works without val in --eval-splits and prints warning banner
    run_eval_only(run_dir, eval_splits=("test",))
    captured = capsys.readouterr()
    assert "EVALUATING ON test: do not use this to choose between configurations." in captured.out
    assert (run_dir / "test" / "metrics.json").is_file()
    assert (run_dir / "logits_test.npy").is_file()


def test_overfit_sanity_raises_when_accuracy_below_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    split_csv = _create_synthetic_dataset(tmp_path / "imgs", n_per_class_per_split=4)
    cfg = TrainConfig(
        name="overfit_guard",
        backbone="mobilenet_v3_large",
        pretrained=False,
        image_width=64,
        image_height=64,
        seed=42,
        batch_size=16,
        max_epochs=1,
        patience=1,
        num_workers=0,
        device="cpu",
        split_csv=str(split_csv),
        output_dir=str(tmp_path / "runs"),
    )

    with pytest.raises(RuntimeError, match="Overfit sanity check failed"):
        run_overfit_sanity(cfg, overfit_n=12, max_epochs_override=1)

    captured = capsys.readouterr()
    assert "Final eval-mode accuracy" in captured.out
