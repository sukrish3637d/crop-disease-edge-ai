"""Model registry and head/backbone freezing helpers."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from torchvision import models

_BACKBONE_BUILDERS: dict[str, Callable[[int, bool], nn.Module]] = {}


def _build_mobilenet_v3_large(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_large(weights=weights)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, num_classes)
    return net


_BACKBONE_BUILDERS["mobilenet_v3_large"] = _build_mobilenet_v3_large


def build_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Instantiate a classifier backbone with a replaced final Linear head."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if backbone not in _BACKBONE_BUILDERS:
        valid = ", ".join(sorted(_BACKBONE_BUILDERS))
        raise ValueError(f"Unknown backbone {backbone!r}. Valid backbones: {valid}")
    return _BACKBONE_BUILDERS[backbone](num_classes, pretrained)


def split_head_and_backbone_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Separate classifier head parameters from backbone parameters."""
    if not hasattr(model, "classifier"):
        raise ValueError("Model must expose a '.classifier' module for head/backbone split.")
    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return head_params, backbone_params


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """
    Freeze or unfreeze backbone parameters and backbone BatchNorm running stats.

    Head parameters remain trainable in both phases.
    """
    head_params, backbone_params = split_head_and_backbone_params(model)
    for param in head_params:
        param.requires_grad = True
    for param in backbone_params:
        param.requires_grad = trainable

    for name, module in model.named_modules():
        if name == "classifier" or name.startswith("classifier."):
            continue
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.train(trainable)


def set_epoch_train_mode(model: nn.Module, backbone_trainable: bool) -> None:
    """
    Put model in training mode while enforcing backbone BatchNorm eval mode if frozen.

    Calling model.train() sets every submodule to train mode, so backbone freeze
    must always be re-applied immediately afterward during head-only epochs.
    """
    model.train()
    set_backbone_trainable(model, backbone_trainable)
