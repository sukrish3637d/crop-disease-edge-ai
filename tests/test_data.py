"""Tests for preprocessing, EXIF orientation, resolution shapes, splits, and seeds."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from train.config import TrainConfig, load_config
from train.data import (
    build_dataloaders,
    build_train_transform,
    load_and_orient_image,
    load_split_metadata,
    preprocess_image,
    seed_everything,
)


def _save_asymmetric_rgb(
    path: Path, width: int, height: int, exif_orientation: int | None = None
) -> Path:
    """Create image with bright red top half and bright blue bottom half."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height // 2, :, 0] = 255
    arr[height // 2 :, :, 2] = 255
    img = Image.fromarray(arr, mode="RGB")
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation  # 274 = Orientation
        img.save(path, format="JPEG", quality=95, exif=exif.tobytes())
    else:
        img.save(path, format="JPEG", quality=95)
    return path


@pytest.mark.parametrize(
    ("cfg_name", "expected_h", "expected_w"),
    [("res_a.yaml", 224, 224), ("res_b.yaml", 256, 192), ("res_c.yaml", 384, 288)],
)
def test_preprocessing_landscape_to_portrait_and_target_shapes(
    tmp_path: Path, cfg_name: str, expected_h: int, expected_w: int
):
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / cfg_name)

    img_path = _save_asymmetric_rgb(tmp_path / "landscape.jpg", width=160, height=120)
    oriented = load_and_orient_image(img_path)
    assert oriented.size == (120, 160)  # rotated into portrait

    eval_tensor = preprocess_image(img_path, cfg.image_width, cfg.image_height)
    assert eval_tensor.shape == (3, expected_h, expected_w)

    train_tf = build_train_transform(cfg)
    train_tensor = preprocess_image(img_path, cfg.image_width, cfg.image_height, transform=train_tf)
    assert train_tensor.shape == (3, expected_h, expected_w)


def test_exif_orientation_tag_is_applied(tmp_path: Path):
    # Top red / bottom blue with Orientation=3 (180 deg) -> after transpose top becomes blue!
    img_path = _save_asymmetric_rgb(
        tmp_path / "exif_180.jpg", width=120, height=160, exif_orientation=3
    )
    oriented = load_and_orient_image(img_path)
    arr = np.asarray(oriented)
    assert arr[:20, :, 2].mean() > arr[:20, :, 0].mean()


def test_eval_transform_is_deterministic(tmp_path: Path):
    img_path = _save_asymmetric_rgb(tmp_path / "sample.jpg", width=120, height=160)
    t1 = preprocess_image(img_path, 192, 256)
    t2 = preprocess_image(img_path, 192, 256)
    assert torch.equal(t1, t2)


def test_load_split_metadata_missing_variety_column_raises(tmp_path: Path):
    split_csv = tmp_path / "no_variety.csv"
    pd.DataFrame([
        {"file_path": "a.jpg", "label": "blast", "split": "train"},
    ]).to_csv(split_csv, index=False)

    with pytest.raises(ValueError, match="missing required 'variety' column"):
        load_split_metadata(split_csv)


def test_load_split_metadata_null_variety_raises(tmp_path: Path):
    split_csv = tmp_path / "null_variety.csv"
    pd.DataFrame([
        {"file_path": "a.jpg", "label": "blast", "variety": "ADT45", "split": "train"},
        {"file_path": "b.jpg", "label": "blast", "variety": None, "split": "val"},
    ]).to_csv(split_csv, index=False)

    with pytest.raises(ValueError, match="null or empty 'variety'"):
        load_split_metadata(split_csv)


def test_build_dataloaders_rejects_train_in_eval_splits(tmp_path: Path):
    img = _save_asymmetric_rgb(tmp_path / "a.jpg", width=64, height=80)
    split_csv = tmp_path / "split.csv"
    pd.DataFrame([
        {"file_path": str(img), "image_id": "a.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "train"},
        {"file_path": str(img), "image_id": "b.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "val"},
    ]).to_csv(split_csv, index=False)

    cfg = TrainConfig(name="t", split_csv=str(split_csv), device="cpu", num_workers=0)
    with pytest.raises(ValueError, match="Invalid split in eval_splits"):
        build_dataloaders(cfg, eval_splits=("train",))


def test_class_index_from_sorted_train_and_unseen_val_raises(tmp_path: Path):
    img = _save_asymmetric_rgb(tmp_path / "a.jpg", width=64, height=80)
    split_csv = tmp_path / "split.csv"
    pd.DataFrame([
        {"file_path": str(img), "image_id": "a.jpg", "label": "normal", "variety": "V1", "age": 40, "split": "train"},
        {"file_path": str(img), "image_id": "b.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "train"},
        {"file_path": str(img), "image_id": "c.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "val"},
    ]).to_csv(split_csv, index=False)

    cfg = TrainConfig(name="t", split_csv=str(split_csv), device="cpu", num_workers=0)
    classes, loaders, _ = build_dataloaders(cfg, eval_splits=("val",))
    assert classes == ["blast", "normal"]
    assert loaders["train"].dataset.class_to_idx == {"blast": 0, "normal": 1}

    # Unseen class in val must raise ValueError
    pd.DataFrame([
        {"file_path": str(img), "image_id": "a.jpg", "label": "normal", "variety": "V1", "age": 40, "split": "train"},
        {"file_path": str(img), "image_id": "b.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "train"},
        {"file_path": str(img), "image_id": "c.jpg", "label": "tungro", "variety": "V1", "age": 40, "split": "val"},
    ]).to_csv(split_csv, index=False)

    with pytest.raises(ValueError, match="not present in train"):
        build_dataloaders(cfg, eval_splits=("val",))


def test_default_dataloaders_never_load_test_or_stress_rows(tmp_path: Path):
    valid_img = _save_asymmetric_rgb(tmp_path / "ok.jpg", width=64, height=80)
    split_csv = tmp_path / "split.csv"
    pd.DataFrame([
        {"file_path": str(valid_img), "image_id": "1.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "train"},
        {"file_path": str(valid_img), "image_id": "2.jpg", "label": "blast", "variety": "V1", "age": 40, "split": "val"},
        # Unseen class + missing files in test and stress must not be touched by default val-only build
        {"file_path": str(tmp_path / "missing_test.jpg"), "image_id": "3.jpg", "label": "unseen_x", "variety": "V1", "age": 40, "split": "test"},
        {"file_path": str(tmp_path / "missing_stress.jpg"), "image_id": "4.jpg", "label": "unseen_y", "variety": "Ponni", "age": 40, "split": "stress"},
    ]).to_csv(split_csv, index=False)

    cfg = TrainConfig(name="t", split_csv=str(split_csv), device="cpu", num_workers=0, batch_size=2)
    _, loaders, tables = build_dataloaders(cfg)
    assert set(loaders.keys()) == {"train", "val"}
    assert set(tables.keys()) == {"train", "val"}
    for loader in loaders.values():
        for x, _ in loader:
            assert x.shape[0] == 1


@pytest.mark.parametrize("num_workers", [0, 2])
def test_seed_reproducibility_batch_order_and_augmentation(tmp_path: Path, num_workers: int):
    rows = []
    for idx in range(6):
        p = _save_asymmetric_rgb(tmp_path / f"img_{idx}.jpg", width=80 + idx * 2, height=100)
        rows.append({
            "file_path": str(p),
            "image_id": f"img_{idx}.jpg",
            "label": f"cls_{idx}",
            "variety": "V1",
            "age": 40,
            "split": "train",
        })
    val_img = _save_asymmetric_rgb(tmp_path / "val_0.jpg", width=80, height=100)
    rows.append({
        "file_path": str(val_img),
        "image_id": "val_0.jpg",
        "label": "cls_0",
        "variety": "V1",
        "age": 40,
        "split": "val",
    })
    split_csv = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(split_csv, index=False)

    cfg = TrainConfig(
        name="seed_test",
        image_width=64,
        image_height=64,
        split_csv=str(split_csv),
        device="cpu",
        num_workers=num_workers,
        batch_size=3,
    )

    def _draw_first_batch(s: int) -> tuple[torch.Tensor, torch.Tensor]:
        seed_everything(s)
        _, loaders, _ = build_dataloaders(cfg, seed=s)
        return next(iter(loaders["train"]))

    x_a1, y_a1 = _draw_first_batch(123)
    x_a2, y_a2 = _draw_first_batch(123)
    x_b, y_b = _draw_first_batch(999)

    assert torch.equal(y_a1, y_a2)
    assert torch.equal(x_a1, x_a2)
    assert not torch.equal(x_a1, x_b) or not torch.equal(y_a1, y_b)
