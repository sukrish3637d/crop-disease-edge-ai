"""Configuration dataclass and strict YAML loader for training runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    """Validated configuration for training and evaluation experiments."""

    name: str
    backbone: str = "mobilenet_v3_large"
    pretrained: bool = True
    image_width: int = 224
    image_height: int = 224
    seed: int = 42
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 6
    head_lr: float = 1e-3
    backbone_lr: float = 1e-4
    weight_decay: float = 0.01
    num_workers: int = 4
    device: str = "cuda"
    hflip_prob: float = 0.5
    vflip_prob: float = 0.5
    rotate_deg: float = 20.0
    crop_scale_min: float = 0.7
    crop_scale_max: float = 1.0
    crop_ratio_min: float = 0.7
    crop_ratio_max: float = 0.8
    jitter_brightness: float = 0.2
    jitter_contrast: float = 0.2
    jitter_saturation: float = 0.0
    jitter_hue: float = 0.02
    min_group_size: int = 20
    split_csv: str = "data/processed/split.csv"
    output_dir: str = "models/runs"

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"Config 'name' must be a non-empty string, got {self.name!r}")
        if not isinstance(self.pretrained, bool):
            raise ValueError(f"Config 'pretrained' must be a bool, got {self.pretrained!r}")
        if isinstance(self.image_width, bool) or self.image_width <= 0:
            raise ValueError(f"Config 'image_width' must be > 0, got {self.image_width!r}")
        if isinstance(self.image_height, bool) or self.image_height <= 0:
            raise ValueError(f"Config 'image_height' must be > 0, got {self.image_height!r}")
        if isinstance(self.seed, bool):
            raise ValueError(f"Config 'seed' must be an int, got {self.seed!r}")
        if isinstance(self.batch_size, bool) or self.batch_size < 1:
            raise ValueError(f"Config 'batch_size' must be >= 1, got {self.batch_size!r}")
        if isinstance(self.max_epochs, bool) or self.max_epochs < 1:
            raise ValueError(f"Config 'max_epochs' must be >= 1, got {self.max_epochs!r}")
        if isinstance(self.patience, bool) or self.patience < 1:
            raise ValueError(f"Config 'patience' must be >= 1, got {self.patience!r}")
        if isinstance(self.num_workers, bool) or self.num_workers < 0:
            raise ValueError(f"Config 'num_workers' must be >= 0, got {self.num_workers!r}")
        if isinstance(self.min_group_size, bool) or self.min_group_size < 1:
            raise ValueError(f"Config 'min_group_size' must be >= 1, got {self.min_group_size!r}")
        if self.head_lr <= 0 or self.backbone_lr < 0 or self.weight_decay < 0:
            raise ValueError("Learning rates must be positive (backbone >= 0) and weight_decay >= 0.")
        if not (0.0 <= self.hflip_prob <= 1.0) or not (0.0 <= self.vflip_prob <= 1.0):
            raise ValueError("Flip probabilities must be in [0.0, 1.0].")
        if self.rotate_deg < 0:
            raise ValueError(f"rotate_deg must be >= 0, got {self.rotate_deg!r}")
        if not (0.0 < self.crop_scale_min <= self.crop_scale_max <= 1.0):
            raise ValueError("crop_scale must satisfy 0 < min <= max <= 1.0.")
        if not (0.0 < self.crop_ratio_min <= self.crop_ratio_max):
            raise ValueError("crop_ratio must satisfy 0 < min <= max.")
        if self.device != "cpu" and self.device != "cuda" and not self.device.startswith("cuda:"):
            raise ValueError(f"Unsupported device string: {self.device!r}")


def load_config(path: str | Path) -> TrainConfig:
    """Load YAML config strictly into TrainConfig, failing on unknown or missing keys."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config file '{cfg_path}' must define a YAML mapping.")

    expected_keys = {f.name for f in fields(TrainConfig)}
    provided_keys = set(raw.keys())

    unknown_keys = provided_keys - expected_keys
    if unknown_keys:
        raise ValueError(f"Unknown config key(s) in '{cfg_path}': {sorted(unknown_keys)}")

    missing_keys = expected_keys - provided_keys
    if missing_keys:
        raise ValueError(f"Missing required config key(s) in '{cfg_path}': {sorted(missing_keys)}")

    return TrainConfig(**raw)


def save_config(cfg: TrainConfig, path: str | Path) -> None:
    """Write TrainConfig to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)
