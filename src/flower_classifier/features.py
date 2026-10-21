"""DVC stage ``features``: run every image through the frozen backbone once.

The backbone never changes during training, so its output per image is fixed. Computing it
once makes each training epoch (and each Optuna trial) a matter of seconds on a CPU.

Usage::

    python -m flower_classifier.features
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig
from tensorflow import keras

from flower_classifier.model import build_feature_extractor

log = logging.getLogger(__name__)


def image_dataset(directory: str | Path, image_size: tuple[int, int], batch_size: int,
                  class_names: list[str] | None = None):
    """Load a ``class/image`` folder as an un-shuffled ``tf.data`` dataset of (RGB image, label).

    Args:
        directory: Folder with one subfolder per class.
        image_size: Images are resized to ``(height, width)``, like uploaded images.
        batch_size: Batch size.
        class_names: Fix the class order (label index), so all splits use the same labels.

    Returns:
        The dataset; its ``class_names`` attribute holds the label order.
    """
    return keras.utils.image_dataset_from_directory(
        directory, image_size=tuple(image_size), batch_size=batch_size, shuffle=False,
        label_mode="int", class_names=class_names)


def extract(extractor: keras.Model, dataset) -> tuple[np.ndarray, np.ndarray]:
    """Compute the feature vectors and collect the labels of a dataset.

    Args:
        extractor: The frozen feature extractor.
        dataset: A ``tf.data`` dataset of (image, label) batches.

    Returns:
        ``(features, labels)`` as NumPy arrays.
    """
    features, labels = [], []
    for images, batch_labels in dataset:
        features.append(extractor(images, training=False).numpy())
        labels.append(batch_labels.numpy())
    return np.concatenate(features), np.concatenate(labels)


def build_features(cfg: DictConfig) -> dict[str, int]:
    """Write ``train.npz``, ``val.npz``, ``test.npz`` and ``class_names.json``.

    Training uses the augmented training set; validation and test use the untouched split.

    Args:
        cfg: The full Hydra configuration.

    Returns:
        Number of images per split.
    """
    f, d = cfg.features, cfg.data
    keras.utils.set_random_seed(cfg.seed)
    extractor = build_feature_extractor(f.backbone, tuple(d.image_size), f.weights, f.pooling,
                                        f.preprocess.scale, f.preprocess.offset)
    sources = {"train": Path(d.augmented_dir), "val": Path(d.split_dir) / "val",
               "test": Path(d.split_dir) / "test"}
    out = Path(f.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    class_names = sorted(p.name for p in sources["train"].iterdir() if p.is_dir())
    counts = {}
    for split, directory in sources.items():
        dataset = image_dataset(directory, d.image_size, f.batch_size, class_names)
        x, y = extract(extractor, dataset)
        np.savez_compressed(out / f"{split}.npz", features=x, labels=y)
        counts[split] = int(len(y))
        log.info("%s: %d images -> features %s", split, len(y), x.shape)
    (out / "class_names.json").write_text(json.dumps(class_names))
    return counts


def load_features(output_dir: str | Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[str]]:
    """Read the stored features.

    Args:
        output_dir: The ``features.output_dir`` folder.

    Returns:
        ``({"train": (X, y), "val": (X, y), "test": (X, y)}, class_names)``.
    """
    out = Path(output_dir)
    splits = {}
    for split in ("train", "val", "test"):
        with np.load(out / f"{split}.npz") as npz:
            splits[split] = (npz["features"], npz["labels"])
    return splits, json.loads((out / "class_names.json").read_text())


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entry point of the ``features`` stage."""
    log.info("features finished: %s", json.dumps(build_features(cfg)))


if __name__ == "__main__":
    main()
