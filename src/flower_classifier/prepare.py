"""Command-line entry points for the data stages of the DVC pipeline.

Usage::

    python -m flower_classifier.prepare stage=download
    python -m flower_classifier.prepare stage=split
    python -m flower_classifier.prepare stage=augment
"""

import json
import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from flower_classifier import data

log = logging.getLogger(__name__)


def run_stage(cfg: DictConfig, stage: str) -> dict:
    """Run one data stage with the given configuration.

    Args:
        cfg: The full Hydra configuration.
        stage: ``download``, ``split`` or ``augment``.

    Returns:
        A small summary (counts per split/class) that is also logged.
    """
    d = cfg.data
    if stage == "download":
        raw = data.download_dataset(d.url, d.raw_dir)
        return {cls: len(files) for cls, files in data.list_class_images(raw, d.image_extensions).items()}
    if stage == "split":
        return data.split_dataset(d.raw_dir, d.split_dir, d.split.val_fraction, d.split.test_fraction,
                                  cfg.seed, list(d.image_extensions))
    if stage == "augment":
        return data.augment_training_set(Path(d.split_dir) / "train", d.augmented_dir,
                                         tuple(d.image_size), d.load_margin, d.augmentation, cfg.seed)
    raise ValueError(f"Unknown stage {stage!r}: use download, split or augment")


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entry point; the stage is chosen with ``stage=<name>`` on the command line."""
    stage = cfg.get("stage", "split")
    summary = run_stage(cfg, stage)
    log.info("%s finished: %s", stage, json.dumps(summary))


if __name__ == "__main__":
    main()
