"""Shared test fixtures: a tiny synthetic flower dataset, so tests need no download."""

from pathlib import Path

import cv2
import numpy as np
import pytest

CLASSES = ("daisy", "roses", "tulips")


def make_image(path: Path, colour: tuple[int, int, int], size: int = 64) -> None:
    """Write a small solid-colour JPEG with some noise."""
    rng = np.random.default_rng(abs(hash(path.name)) % 2**32)
    image = np.full((size, size, 3), colour, dtype=np.uint8)
    image = np.clip(image + rng.integers(0, 30, image.shape), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


@pytest.fixture
def raw_dataset(tmp_path: Path) -> Path:
    """Three classes with 20 images each (plus files that must be ignored)."""
    raw = tmp_path / "raw"
    colours = {"daisy": (255, 255, 255), "roses": (0, 0, 200), "tulips": (0, 200, 200)}
    for cls in CLASSES:
        for i in range(20):
            make_image(raw / cls / f"{cls}_{i:02d}.jpg", colours[cls])
    (raw / "LICENSE.txt").write_text("not an image")            # file at top level
    (raw / "daisy" / "notes.txt").write_text("not an image")    # wrong extension
    return raw


@pytest.fixture
def pipeline_cfg(tmp_path: Path, raw_dataset: Path, monkeypatch):
    """Full Hydra config pointing every path at tmp_path, with tiny, fast settings."""
    from hydra import compose, initialize

    # MLflow with a sqlite backend stores artifacts in ./mlruns: keep them out of the project.
    monkeypatch.chdir(tmp_path)

    with initialize(config_path="../conf", version_base="1.3"):
        return compose("config", overrides=[
            f"data.raw_dir={raw_dataset}", f"data.split_dir={tmp_path / 'split'}",
            f"data.augmented_dir={tmp_path / 'aug'}", "data.image_size=[32,32]", "data.load_margin=8",
            "data.augmentation.copies_per_image=1",
            "features.weights=null", f"features.output_dir={tmp_path / 'features'}", "features.batch_size=16",
            f"train.model_dir={tmp_path / 'models'}", "train.max_epochs=3", "train.min_test_accuracy=0.0",
            "tune.n_trials=3", "tune.max_epochs=3", "tune.pruner.n_warmup_steps=1",
            f"tune.output_config={tmp_path / 'tuned.yaml'}",
            f"mlflow.tracking_uri=sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        ])


@pytest.fixture
def features_dir(pipeline_cfg) -> Path:
    """Split + augment + extract features for the synthetic dataset."""
    from flower_classifier.features import build_features
    from flower_classifier.prepare import run_stage

    run_stage(pipeline_cfg, "split")
    run_stage(pipeline_cfg, "augment")
    build_features(pipeline_cfg)
    return Path(pipeline_cfg.features.output_dir)
