"""Tests for YAML config loading, validation, and resolution experiment consistency."""

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml
from train.config import TrainConfig, load_config


def test_real_configs_load_and_differ_only_in_name_and_resolution():
    repo_root = Path(__file__).resolve().parents[1]
    cfg_a = load_config(repo_root / "configs" / "res_a.yaml")
    cfg_b = load_config(repo_root / "configs" / "res_b.yaml")
    cfg_c = load_config(repo_root / "configs" / "res_c.yaml")

    assert (cfg_a.name, cfg_a.image_width, cfg_a.image_height) == ("res_a", 224, 224)
    assert (cfg_b.name, cfg_b.image_width, cfg_b.image_height) == ("res_b", 192, 256)
    assert (cfg_c.name, cfg_c.image_width, cfg_c.image_height) == ("res_c", 288, 384)

    dict_a = asdict(cfg_a)
    dict_b = asdict(cfg_b)
    dict_c = asdict(cfg_c)
    for k in ("name", "image_width", "image_height"):
        dict_a.pop(k)
        dict_b.pop(k)
        dict_c.pop(k)

    assert dict_a == dict_b == dict_c


def test_unknown_config_key_raises(tmp_path: Path):
    base = asdict(TrainConfig(name="test_cfg"))
    base["unknown_typo_key"] = 123
    cfg_file = tmp_path / "bad_unknown.yaml"
    cfg_file.write_text(yaml.safe_dump(base), encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(cfg_file)


def test_missing_config_key_raises(tmp_path: Path):
    base = asdict(TrainConfig(name="test_cfg"))
    base.pop("patience")
    cfg_file = tmp_path / "bad_missing.yaml"
    cfg_file.write_text(yaml.safe_dump(base), encoding="utf-8")

    with pytest.raises(ValueError, match="Missing required config key"):
        load_config(cfg_file)
