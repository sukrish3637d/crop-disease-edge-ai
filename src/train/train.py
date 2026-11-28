"""Config-driven training, sanity overfitting, and evaluation CLI."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import TrainConfig, load_config, save_config
from .data import (
    PaddyDataset,
    VALID_EVAL_SPLITS,
    build_dataloaders,
    build_eval_dataloaders,
    build_eval_transform,
    prepare_split_tables,
    seed_everything,
    seed_worker,
    validate_eval_splits,
)
from .metrics import compute_classification_metrics
from .model import build_model, set_epoch_train_mode, split_head_and_backbone_params


def resolve_device(device_str: str) -> torch.device:
    """Resolve torch.device, failing loudly if CUDA is requested but unavailable."""
    if device_str == "cuda" or device_str.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{device_str}' requested, but CUDA is not available. "
                "Refusing to fall back to CPU."
            )
        return torch.device(device_str)
    if device_str == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device string: {device_str!r}")


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: TrainConfig,
    steps_per_epoch: int,
    max_epochs: int,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    """
    Create two-group AdamW (head lr, backbone lr) and per-step warmup + cosine schedule.

    Epoch 1 performs linear warmup over steps_per_epoch steps; epochs 2..max_epochs
    follow cosine decay to 0. Both parameter groups share the same multiplier.
    """
    head_params, backbone_params = split_head_and_backbone_params(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": cfg.head_lr},
            {"params": backbone_params, "lr": cfg.backbone_lr},
        ],
        weight_decay=cfg.weight_decay,
    )

    warmup_steps = max(1, steps_per_epoch)
    decay_steps = max(0, (max_epochs - 1) * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if decay_steps <= 0:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    backbone_trainable: bool,
) -> tuple[float, float]:
    """Run one epoch of training and return (mean_loss, accuracy)."""
    set_epoch_train_mode(model, backbone_trainable=backbone_trainable)
    use_amp = scaler is not None and device.type == "cuda"

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        scheduler.step()

        batch_n = targets.size(0)
        total_loss += float(loss.item()) * batch_n
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += batch_n

    return total_loss / max(1, total_samples), total_correct / max(1, total_samples)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run inference on a loader and return (mean_loss, logits_np, targets_np)."""
    model.eval()
    use_amp = device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets_dev = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets_dev)

        batch_n = targets_dev.size(0)
        total_loss += float(loss.item()) * batch_n
        total_samples += batch_n
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(targets.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return total_loss / max(1, total_samples), logits_np, targets_np


def _softmax_confidence(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)
    confidences = probs[np.arange(len(preds)), preds]
    return preds, confidences


def save_split_outputs(
    run_dir: Path,
    split_name: str,
    split_df: pd.DataFrame,
    classes: list[str],
    logits: np.ndarray,
    y_true: np.ndarray,
    min_group_size: int,
) -> dict:
    """Compute metrics and persist metrics.json, confusion_matrix.csv, predictions.csv, logits."""
    preds, confidences = _softmax_confidence(logits)
    varieties = split_df["variety"].astype(str).to_numpy()

    metrics, cm = compute_classification_metrics(
        y_true=y_true,
        y_pred=preds,
        classes=classes,
        varieties=varieties,
        min_group_size=min_group_size,
    )

    split_dir = run_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    with (split_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(split_dir / "confusion_matrix.csv", index=True, index_label="true_class")

    pred_df = pd.DataFrame({
        "path": split_df["file_path"].astype(str).tolist(),
        "true": [classes[i] for i in y_true],
        "pred": [classes[i] for i in preds],
        "confidence": confidences.astype(float).tolist(),
        "variety": split_df["variety"].astype(str).tolist(),
    })
    pred_df.to_csv(split_dir / "predictions.csv", index=False)

    np.save(run_dir / f"logits_{split_name}.npy", logits.astype(np.float32))
    return metrics


def parse_eval_splits(raw: str) -> tuple[str, ...]:
    """Parse comma-separated --eval-splits argument cleanly, allowing only val, test, stress."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--eval-splits must contain at least one split name.")
    deduped = tuple(dict.fromkeys(parts))
    validate_eval_splits(deduped)
    return deduped


def _print_startup_info(
    cfg: TrainConfig,
    device: torch.device,
    tables: dict[str, pd.DataFrame],
    eval_splits: tuple[str, ...],
) -> None:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print("=" * 72)
    print(f"Run config ({cfg.name}): {asdict(cfg)}")
    print(f"torch: {torch.__version__} | device: {device} ({gpu_name})")
    split_summary = {name: len(df) for name, df in tables.items()}
    print(f"Splits loaded: {split_summary} | eval_splits: {list(eval_splits)}")
    print("=" * 72)

    for split_name in eval_splits:
        if split_name in {"test", "stress"}:
            print("!" * 72)
            print(f"EVALUATING ON {split_name}: do not use this to choose between configurations.")
            print("!" * 72)


def run_overfit_sanity(
    cfg: TrainConfig,
    overfit_n: int,
    max_epochs_override: int | None = None,
    seed_override: int | None = None,
) -> float:
    """
    Prove the training pipeline can memorize a fixed subset of training images.

    Augmentation is disabled, batch_size is 16, epochs defaults to 60, no early stopping.
    After the final epoch, evaluates the same images ONCE in model.eval() mode with no
    gradients and raises RuntimeError if eval-mode accuracy < 0.98.
    """
    active_seed = cfg.seed if seed_override is None else seed_override
    epochs = max_epochs_override if max_epochs_override is not None else 60
    device = resolve_device(cfg.device)
    seed_everything(active_seed)

    classes, tables = prepare_split_tables(cfg.split_csv, eval_splits=())
    train_df = tables["train"]
    if overfit_n < 1 or overfit_n > len(train_df):
        raise ValueError(f"--overfit-n={overfit_n} out of range for train size {len(train_df)}.")

    subset_df = train_df.sample(n=overfit_n, random_state=active_seed).reset_index(drop=True)
    eval_tf = build_eval_transform(cfg.image_width, cfg.image_height)
    ds = PaddyDataset(
        subset_df,
        classes=classes,
        image_width=cfg.image_width,
        image_height=cfg.image_height,
        transform=eval_tf,
    )

    batch_size = min(16, overfit_n)
    use_persistent = cfg.num_workers > 0
    use_pin_memory = device.type == "cuda"

    generator = torch.Generator()
    generator.manual_seed(active_seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=use_persistent,
        pin_memory=use_pin_memory,
    )
    eval_loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        worker_init_fn=seed_worker,
        persistent_workers=use_persistent,
        pin_memory=use_pin_memory,
    )

    _print_startup_info(cfg, device, {"overfit_train": subset_df}, ())

    model = build_model(cfg.backbone, num_classes=len(classes), pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, cfg, steps_per_epoch=len(loader), max_epochs=epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if device.type == "cuda" else None

    for epoch in range(1, epochs + 1):
        backbone_trainable = epoch >= 2
        train_loss, train_acc = train_one_epoch(
            model, loader, criterion, optimizer, scheduler, scaler, device, backbone_trainable
        )
        print(f"[Overfit] Epoch {epoch:>2}/{epochs} | loss={train_loss:.4f} | train_acc={train_acc:.4f}")

    _, eval_logits, eval_targets = evaluate_loader(model, eval_loader, criterion, device)
    eval_preds = eval_logits.argmax(axis=1)
    eval_acc = float((eval_preds == eval_targets).mean())
    print(f"[Overfit] Final eval-mode accuracy on {overfit_n} image(s): {eval_acc:.4f}")

    if eval_acc < 0.98:
        raise RuntimeError(
            f"Overfit sanity check failed: final eval-mode accuracy {eval_acc:.4f} < 0.98"
        )
    return eval_acc


def run_eval_only(
    run_dir: str | Path,
    eval_splits: tuple[str, ...] = ("val",),
    seed_override: int | None = None,
) -> Path:
    """
    Evaluate an existing run folder using its saved config.yaml, classes.json, and best.pt.

    Does no training, does not require 'val' in eval_splits, prints the same warning
    banner for test/stress, and writes outputs under <run_dir>/<split>/.
    """
    validate_eval_splits(eval_splits)

    run_path = Path(run_dir)
    cfg_path = run_path / "config.yaml"
    classes_path = run_path / "classes.json"
    ckpt_path = run_path / "best.pt"

    for required_file in (cfg_path, classes_path, ckpt_path):
        if not required_file.is_file():
            raise FileNotFoundError(
                f"Required run artifact not found for --eval-only: {required_file}"
            )

    cfg = load_config(cfg_path)
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"Invalid or empty classes.json at '{classes_path}'.")

    active_seed = cfg.seed if seed_override is None else seed_override
    device = resolve_device(cfg.device)
    seed_everything(active_seed)

    loaders, tables = build_eval_dataloaders(cfg, classes=classes, eval_splits=eval_splits)
    _print_startup_info(cfg, device, tables, eval_splits)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if "classes" in ckpt and ckpt["classes"] != classes:
        raise ValueError("Mismatch between classes.json and checkpoint classes.")

    model = build_model(cfg.backbone, num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    criterion = nn.CrossEntropyLoss()

    for split_name in eval_splits:
        _, split_logits, split_targets = evaluate_loader(
            model, loaders[split_name], criterion, device
        )
        split_metrics = save_split_outputs(
            run_dir=run_path,
            split_name=split_name,
            split_df=tables[split_name],
            classes=classes,
            logits=split_logits,
            y_true=split_targets,
            min_group_size=cfg.min_group_size,
        )
        print(
            f"[eval-only:{split_name}] acc={split_metrics['accuracy']:.4f} | "
            f"macro_f1={split_metrics['macro_f1']:.4f} | "
            f"worst_group_acc={split_metrics['worst_group_accuracy']}"
        )

    return run_path


def run_training(
    cfg: TrainConfig,
    eval_splits: tuple[str, ...] = ("val",),
    seed_override: int | None = None,
    max_epochs_override: int | None = None,
) -> Path:
    """Execute full config-driven training and evaluate requested splits using best.pt."""
    validate_eval_splits(eval_splits)
    if "val" not in eval_splits:
        raise ValueError("Early stopping and checkpoint selection require 'val' in eval_splits.")

    active_seed = cfg.seed if seed_override is None else seed_override
    max_epochs = cfg.max_epochs if max_epochs_override is None else max_epochs_override

    run_cfg = copy.deepcopy(cfg)
    run_cfg.seed = active_seed
    run_cfg.max_epochs = max_epochs

    device = resolve_device(run_cfg.device)
    seed_everything(active_seed)

    classes, loaders, tables = build_dataloaders(
        run_cfg,
        eval_splits=eval_splits,
        seed=active_seed,
    )
    _print_startup_info(run_cfg, device, tables, eval_splits)

    run_dir = Path(run_cfg.output_dir) / f"{run_cfg.name}_seed{active_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(run_cfg, run_dir / "config.yaml")

    with (run_dir / "classes.json").open("w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)

    model = build_model(
        run_cfg.backbone, num_classes=len(classes), pretrained=run_cfg.pretrained
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, run_cfg, steps_per_epoch=len(loaders["train"]), max_epochs=max_epochs
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if device.type == "cuda" else None

    val_loader = loaders["val"]
    val_varieties = tables["val"]["variety"].astype(str).to_numpy()

    best_val_macro_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history_rows: list[dict] = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        backbone_trainable = epoch >= 2

        train_loss, _ = train_one_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            scheduler,
            scaler,
            device,
            backbone_trainable=backbone_trainable,
        )
        val_loss, val_logits, val_targets = evaluate_loader(model, val_loader, criterion, device)
        val_preds = val_logits.argmax(axis=1)
        val_metrics, _ = compute_classification_metrics(
            y_true=val_targets,
            y_pred=val_preds,
            classes=classes,
            varieties=val_varieties,
            min_group_size=run_cfg.min_group_size,
        )
        val_acc = val_metrics["accuracy"]
        val_macro_f1 = val_metrics["macro_f1"]
        current_head_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.perf_counter() - t0

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_macro_f1,
            "lr": current_head_lr,
            "seconds": round(elapsed, 2),
        })
        print(
            f"Epoch {epoch:>2}/{max_epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_macro_f1:.4f} | lr={current_head_lr:.6f} | {elapsed:.1f}s"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            patience_counter = 0
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "state_dict": cpu_state,
                    "config": asdict(run_cfg),
                    "classes": classes,
                    "epoch": best_epoch,
                    "val_macro_f1": best_val_macro_f1,
                },
                run_dir / "best.pt",
            )
        else:
            patience_counter += 1
            if patience_counter >= run_cfg.patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
                break

    history_fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "lr",
        "seconds",
    ]
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(history_rows)

    best_ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])

    for split_name in eval_splits:
        _, split_logits, split_targets = evaluate_loader(
            model, loaders[split_name], criterion, device
        )
        split_metrics = save_split_outputs(
            run_dir=run_dir,
            split_name=split_name,
            split_df=tables[split_name],
            classes=classes,
            logits=split_logits,
            y_true=split_targets,
            min_group_size=run_cfg.min_group_size,
        )
        print(
            f"[{split_name}] acc={split_metrics['accuracy']:.4f} | "
            f"macro_f1={split_metrics['macro_f1']:.4f} | "
            f"worst_group_acc={split_metrics['worst_group_accuracy']}"
        )

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate rice leaf disease classifier.")
    parser.add_argument("--config", default=None, help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    parser.add_argument(
        "--eval-splits",
        default="val",
        help=f"Comma-separated eval splits ({sorted(VALID_EVAL_SPLITS)}; default: val).",
    )
    parser.add_argument(
        "--overfit-n",
        type=int,
        default=None,
        help="Run memorization sanity check on N training images with augmentation off.",
    )
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max_epochs.")
    parser.add_argument(
        "--eval-only",
        default=None,
        help="Path to existing run folder to evaluate best.pt without training.",
    )
    args = parser.parse_args()

    if args.eval_only is not None and args.overfit_n is not None:
        parser.error("Cannot combine --eval-only with --overfit-n.")
    if args.eval_only is None and args.config is None:
        parser.error("--config is required unless --eval-only is set.")

    eval_splits = parse_eval_splits(args.eval_splits)

    if args.eval_only is not None:
        run_eval_only(
            run_dir=args.eval_only,
            eval_splits=eval_splits,
            seed_override=args.seed,
        )
    else:
        cfg = load_config(args.config)
        if args.overfit_n is not None:
            run_overfit_sanity(
                cfg,
                overfit_n=args.overfit_n,
                max_epochs_override=args.max_epochs,
                seed_override=args.seed,
            )
        else:
            run_training(
                cfg,
                eval_splits=eval_splits,
                seed_override=args.seed,
                max_epochs_override=args.max_epochs,
            )


if __name__ == "__main__":
    main()
