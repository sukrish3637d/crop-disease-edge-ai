"""Tests for model registry, unknown backbones, and head-only / unfreeze phases."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from train.config import TrainConfig
from train.model import (
    build_model,
    set_backbone_trainable,
    set_epoch_train_mode,
    split_head_and_backbone_params,
)
from train.train import build_optimizer_and_scheduler, train_one_epoch


def test_build_model_output_shape_and_unknown_backbone():
    net = build_model("mobilenet_v3_large", num_classes=7, pretrained=False)
    x = torch.randn(2, 3, 256, 192)
    out = net(x)
    assert out.shape == (2, 7)

    with pytest.raises(ValueError, match="mobilenet_v3_large"):
        build_model("nonexistent_backbone", num_classes=7, pretrained=False)


def test_head_only_freeze_and_unfreeze_phase():
    net = build_model("mobilenet_v3_large", num_classes=5, pretrained=False)

    # Head-only epoch: backbone frozen + backbone BatchNorm eval mode
    set_epoch_train_mode(net, backbone_trainable=False)

    head_params = list(net.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in net.parameters() if id(p) not in head_ids]

    assert all(p.requires_grad for p in head_params)
    assert all(not p.requires_grad for p in backbone_params)

    backbone_bns = [
        m
        for name, m in net.named_modules()
        if not (name == "classifier" or name.startswith("classifier."))
        and isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    assert len(backbone_bns) > 0
    assert all(not bn.training for bn in backbone_bns)

    # Full training epoch: everything trainable and backbone BN in train mode
    set_backbone_trainable(net, trainable=True)
    set_epoch_train_mode(net, backbone_trainable=True)
    assert all(p.requires_grad for p in net.parameters())
    assert all(bn.training for bn in backbone_bns)


def test_head_only_optimizer_step_leaves_backbone_and_bn_buffers_unchanged():
    torch.manual_seed(0)
    net = build_model("mobilenet_v3_large", num_classes=4, pretrained=False)
    set_epoch_train_mode(net, backbone_trainable=False)

    head_params, backbone_params = split_head_and_backbone_params(net)
    head_snapshot = [p.detach().clone() for p in head_params]
    backbone_snapshot = [p.detach().clone() for p in backbone_params]

    bn_snapshots: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for name, module in net.named_modules():
        if name == "classifier" or name.startswith("classifier."):
            continue
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            bn_snapshots.append((
                name,
                module.running_mean.detach().clone(),
                module.running_var.detach().clone(),
                module.num_batches_tracked.detach().clone(),
            ))
    assert len(bn_snapshots) > 0

    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    cfg = TrainConfig(
        name="head_only_step",
        head_lr=1e-2,
        backbone_lr=1e-3,
        weight_decay=0.01,
        device="cpu",
        batch_size=4,
        max_epochs=2,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer_and_scheduler(
        net, cfg, steps_per_epoch=len(loader), max_epochs=cfg.max_epochs
    )

    train_one_epoch(
        net,
        loader,
        criterion,
        optimizer,
        scheduler,
        scaler=None,
        device=torch.device("cpu"),
        backbone_trainable=False,
    )

    for snap, cur in zip(backbone_snapshot, backbone_params):
        assert torch.equal(snap, cur)

    mod_map = dict(net.named_modules())
    for name, rm_snap, rv_snap, nbt_snap in bn_snapshots:
        bn = mod_map[name]
        assert torch.equal(rm_snap, bn.running_mean), f"running_mean changed on {name}"
        assert torch.equal(rv_snap, bn.running_var), f"running_var changed on {name}"
        assert torch.equal(nbt_snap, bn.num_batches_tracked), f"num_batches_tracked changed on {name}"

    assert any(not torch.equal(snap, cur) for snap, cur in zip(head_snapshot, head_params))
