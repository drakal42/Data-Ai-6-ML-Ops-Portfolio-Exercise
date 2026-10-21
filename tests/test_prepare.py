"""Tests for the Hydra entry point of the data stages."""

from pathlib import Path

import pytest
from hydra import compose, initialize

from flower_classifier import prepare

CONF = "../conf"   # relative to this test file


def config(tmp_path: Path, raw: Path, *overrides: str):
    with initialize(config_path=CONF, version_base="1.3"):
        return compose("config", overrides=[
            f"data.raw_dir={raw}", f"data.split_dir={tmp_path / 'split'}",
            f"data.augmented_dir={tmp_path / 'aug'}", "data.image_size=[32,32]",
            "data.load_margin=8", "data.augmentation.copies_per_image=1", *overrides])


def test_config_has_no_hardcoded_gaps():
    with initialize(config_path=CONF, version_base="1.3"):
        cfg = compose("config")
    assert cfg.data.split.val_fraction + cfg.data.split.test_fraction < 1
    assert len(cfg.data.image_size) == 2


def test_run_stages(tmp_path, raw_dataset, monkeypatch):
    cfg = config(tmp_path, raw_dataset)
    assert prepare.run_stage(cfg, "download") == {"daisy": 20, "roses": 20, "tulips": 20}  # already present
    split = prepare.run_stage(cfg, "split")
    assert sum(split["test"].values()) == 9
    pytest.importorskip("tensorflow")
    assert prepare.run_stage(cfg, "augment") == {"daisy": 28, "roses": 28, "tulips": 28}


def test_unknown_stage(tmp_path, raw_dataset):
    with pytest.raises(ValueError, match="Unknown stage"):
        prepare.run_stage(config(tmp_path, raw_dataset), "train")
