"""Shared image preprocessing, train augmentations, split loading, and DataLoaders."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import TrainConfig

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGENET_MEAN_UINT8: tuple[int, int, int] = (124, 116, 104)
VALID_SPLITS = frozenset({"train", "val", "test", "stress"})
VALID_EVAL_SPLITS = frozenset({"val", "test", "stress"})


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and enable deterministic flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs deterministically inside DataLoader workers."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def orient_pil_image(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation tag, convert to RGB, and rotate landscape images to portrait."""
    oriented = ImageOps.exif_transpose(img).convert("RGB")
    width, height = oriented.size
    if width > height:
        oriented = oriented.transpose(Image.Transpose.ROTATE_90)
    return oriented


def load_and_orient_image(path: str | Path) -> Image.Image:
    """Open an image file with Pillow, decode eagerly, and orient to portrait RGB."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file not found: {img_path}")
    try:
        with Image.open(img_path) as img:
            return orient_pil_image(img)
    except Exception as err:
        raise RuntimeError(f"Failed to read image '{img_path}': {err}") from err


def build_eval_transform(image_width: int, image_height: int) -> transforms.Compose:
    """Deterministic resize to (height, width) + ImageNet normalization."""
    return transforms.Compose([
        transforms.Resize(
            (image_height, image_width),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_train_transform(cfg: TrainConfig) -> transforms.Compose:
    """Training augmentation pipeline applied after EXIF orientation and portrait rotation."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=cfg.hflip_prob),
        transforms.RandomVerticalFlip(p=cfg.vflip_prob),
        transforms.RandomRotation(
            degrees=cfg.rotate_deg,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=IMAGENET_MEAN_UINT8,
        ),
        transforms.RandomResizedCrop(
            size=(cfg.image_height, cfg.image_width),
            scale=(cfg.crop_scale_min, cfg.crop_scale_max),
            ratio=(cfg.crop_ratio_min, cfg.crop_ratio_max),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ColorJitter(
            brightness=cfg.jitter_brightness,
            contrast=cfg.jitter_contrast,
            saturation=cfg.jitter_saturation,
            hue=cfg.jitter_hue,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_image(
    img_or_path: str | Path | Image.Image,
    image_width: int,
    image_height: int,
    transform: Callable[[Image.Image], torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Shared preprocessing entry point for training, evaluation, and app inference.

    1. Open with Pillow (if path), apply ImageOps.exif_transpose, convert to RGB.
    2. Rotate 90 degrees into portrait if width > height.
    3. Resize whole image to (image_height, image_width) and normalize (or apply transform).
    """
    if isinstance(img_or_path, (str, Path)):
        img = load_and_orient_image(img_or_path)
    elif isinstance(img_or_path, Image.Image):
        img = orient_pil_image(img_or_path)
    else:
        raise TypeError(f"Expected path or PIL.Image.Image, got {type(img_or_path)!r}")

    fn = transform if transform is not None else build_eval_transform(image_width, image_height)
    return fn(img)


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized CHW tensor back to HWC float array in [0, 1] for visualization."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    img = (tensor.detach().cpu() * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def load_split_metadata(split_csv: str | Path) -> pd.DataFrame:
    """Load split.csv and strictly require non-null 'variety' and valid split columns."""
    split_path = Path(split_csv)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_path}")

    df = pd.read_csv(split_path)
    if "variety" not in df.columns:
        raise ValueError(f"Split CSV '{split_path}' is missing required 'variety' column.")

    missing_cols = {"file_path", "label", "split"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Split CSV '{split_path}' missing required columns: {sorted(missing_cols)}")

    is_null_variety = df["variety"].isna() | (df["variety"].astype(str).str.strip() == "")
    if is_null_variety.any():
        bad = df.loc[is_null_variety, "file_path"].tolist()
        raise ValueError(
            f"Split CSV '{split_path}' has null or empty 'variety' values for "
            f"{len(bad)} row(s), e.g. {bad[:5]}"
        )

    unknown_splits = set(df["split"].unique()) - VALID_SPLITS
    if unknown_splits:
        raise ValueError(f"Unknown split value(s) in '{split_path}': {sorted(unknown_splits)}")

    return df


def validate_eval_splits(eval_splits: tuple[str, ...] | list[str]) -> None:
    """Ensure eval_splits contains only valid evaluation split names (val, test, stress)."""
    for s in eval_splits:
        if s not in VALID_EVAL_SPLITS:
            raise ValueError(
                f"Invalid split in eval_splits: {s!r}. Valid eval splits: {sorted(VALID_EVAL_SPLITS)}"
            )


def prepare_split_tables(
    split_csv: str | Path,
    eval_splits: tuple[str, ...] | list[str] = ("val",),
) -> tuple[list[str], dict[str, pd.DataFrame]]:
    """
    Build sorted class list from train split and return ONLY train + requested eval DataFrames.

    Rows in unrequested splits (such as test or stress by default) are excluded before
    creating any dataset or checking images.
    """
    validate_eval_splits(eval_splits)

    df = load_split_metadata(split_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError(f"No rows with split == 'train' found in '{split_csv}'.")

    classes = sorted(train_df["label"].astype(str).unique().tolist())
    class_set = set(classes)

    tables: dict[str, pd.DataFrame] = {"train": train_df}
    for s in eval_splits:
        sub = df[df["split"] == s].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"Requested eval split {s!r} has 0 rows in '{split_csv}'.")
        unseen = sorted(set(sub["label"].astype(str).unique()) - class_set)
        if unseen:
            raise ValueError(f"Split {s!r} contains class(es) not present in train: {unseen}")
        tables[s] = sub

    return classes, tables


class PaddyDataset(Dataset):
    """Dataset returning preprocessed (image_tensor, label_index) pairs."""

    def __init__(
        self,
        df: pd.DataFrame,
        classes: list[str],
        image_width: int,
        image_height: int,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.file_paths: list[str] = df["file_path"].astype(str).tolist()
        self.labels_str: list[str] = df["label"].astype(str).tolist()
        self.varieties: list[str] = df["variety"].astype(str).tolist()
        self.class_to_idx: dict[str, int] = {cls: i for i, cls in enumerate(classes)}
        self.targets: list[int] = [self.class_to_idx[lbl] for lbl in self.labels_str]
        self.image_width = image_width
        self.image_height = image_height
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        tensor = preprocess_image(
            self.file_paths[idx],
            image_width=self.image_width,
            image_height=self.image_height,
            transform=self.transform,
        )
        return tensor, self.targets[idx]


def build_dataloaders(
    cfg: TrainConfig,
    eval_splits: tuple[str, ...] | list[str] = ("val",),
    seed: int | None = None,
) -> tuple[list[str], dict[str, DataLoader], dict[str, pd.DataFrame]]:
    """Create train and requested eval DataLoaders without touching unrequested splits."""
    active_seed = cfg.seed if seed is None else seed
    classes, tables = prepare_split_tables(cfg.split_csv, eval_splits=eval_splits)

    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg.image_width, cfg.image_height)

    generator = torch.Generator()
    generator.manual_seed(active_seed)

    use_persistent = cfg.num_workers > 0
    use_pin_memory = cfg.device.startswith("cuda")

    loaders: dict[str, DataLoader] = {}
    train_ds = PaddyDataset(
        tables["train"],
        classes=classes,
        image_width=cfg.image_width,
        image_height=cfg.image_height,
        transform=train_tf,
    )
    loaders["train"] = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=use_persistent,
        pin_memory=use_pin_memory,
    )

    for split_name in eval_splits:
        eval_ds = PaddyDataset(
            tables[split_name],
            classes=classes,
            image_width=cfg.image_width,
            image_height=cfg.image_height,
            transform=eval_tf,
        )
        loaders[split_name] = DataLoader(
            eval_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            worker_init_fn=seed_worker,
            persistent_workers=use_persistent,
            pin_memory=use_pin_memory,
        )

    return classes, loaders, tables


def build_eval_dataloaders(
    cfg: TrainConfig,
    classes: list[str],
    eval_splits: tuple[str, ...] | list[str],
) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame]]:
    """Create deterministic eval DataLoaders ONLY for eval_splits using a fixed class list."""
    if not eval_splits:
        raise ValueError("eval_splits must contain at least one split.")
    validate_eval_splits(eval_splits)

    df = load_split_metadata(cfg.split_csv)
    class_set = set(classes)
    eval_tf = build_eval_transform(cfg.image_width, cfg.image_height)

    use_persistent = cfg.num_workers > 0
    use_pin_memory = cfg.device.startswith("cuda")

    loaders: dict[str, DataLoader] = {}
    tables: dict[str, pd.DataFrame] = {}

    for split_name in eval_splits:
        sub = df[df["split"] == split_name].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"Requested eval split {split_name!r} has 0 rows in '{cfg.split_csv}'.")
        unseen = sorted(set(sub["label"].astype(str).unique()) - class_set)
        if unseen:
            raise ValueError(
                f"Split {split_name!r} contains class(es) not in classes.json: {unseen}"
            )
        ds = PaddyDataset(
            sub,
            classes=classes,
            image_width=cfg.image_width,
            image_height=cfg.image_height,
            transform=eval_tf,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            worker_init_fn=seed_worker,
            persistent_workers=use_persistent,
            pin_memory=use_pin_memory,
        )
        tables[split_name] = sub

    return loaders, tables
