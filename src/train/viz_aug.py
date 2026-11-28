"""Generate an augmentation inspection grid PNG in the run folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import TrainConfig, load_config
from .data import (
    build_train_transform,
    denormalize_tensor,
    prepare_split_tables,
    preprocess_image,
    seed_everything,
)


def _select_four_train_images(train_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Pick 4 fixed train images (preferring distinct classes when >= 4 exist)."""
    shuffled = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    distinct = shuffled.drop_duplicates(subset=["label"], keep="first")
    if len(distinct) >= 4:
        return distinct.iloc[:4].reset_index(drop=True)
    return shuffled.iloc[: min(4, len(shuffled))].reset_index(drop=True)


def generate_aug_grid(
    cfg: TrainConfig,
    seed: int | None = None,
    n_aug: int = 7,
) -> Path:
    """Save a 4x(1+n_aug) PNG grid of original and augmented images to the run folder."""
    active_seed = cfg.seed if seed is None else seed
    seed_everything(active_seed)

    _, tables = prepare_split_tables(cfg.split_csv, eval_splits=())
    selected = _select_four_train_images(tables["train"], seed=active_seed)
    train_tf = build_train_transform(cfg)

    n_rows = len(selected)
    n_cols = 1 + n_aug
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 3.0 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, n_cols)

    for row_idx, (_, row) in enumerate(selected.iterrows()):
        orig_tensor = preprocess_image(
            row["file_path"],
            image_width=cfg.image_width,
            image_height=cfg.image_height,
            transform=None,
        )
        orig_img = denormalize_tensor(orig_tensor)
        axes[row_idx, 0].imshow(orig_img)
        axes[row_idx, 0].set_ylabel(
            f"{row['label']}\n{Path(row['file_path']).name}",
            fontsize=8,
        )
        if row_idx == 0:
            axes[row_idx, 0].set_title("Original", fontsize=9)
        axes[row_idx, 0].set_xticks([])
        axes[row_idx, 0].set_yticks([])

        for aug_idx in range(1, n_cols):
            aug_tensor = preprocess_image(
                row["file_path"],
                image_width=cfg.image_width,
                image_height=cfg.image_height,
                transform=train_tf,
            )
            aug_img = denormalize_tensor(aug_tensor)
            axes[row_idx, aug_idx].imshow(aug_img)
            if row_idx == 0:
                axes[row_idx, aug_idx].set_title(f"Aug {aug_idx}", fontsize=9)
            axes[row_idx, aug_idx].axis("off")

    fig.suptitle(f"Train Augmentations ({cfg.name}, seed={active_seed})", fontsize=11)
    fig.tight_layout()

    run_dir = Path(cfg.output_dir) / f"{cfg.name}_seed{active_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "aug_grid.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize training augmentations in a 4x8 grid.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_path = generate_aug_grid(cfg, seed=args.seed)
    print(f"Augmentation grid saved to: {out_path}")


if __name__ == "__main__":
    main()
