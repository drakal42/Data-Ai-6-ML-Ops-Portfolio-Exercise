"""Dataset preparation for the flower classifier.

Based on the course's flower_data.py, with two fixes:

* **Leak-free split.** The original photos are split into train/val/test *first*
  (stratified per class); only the training split is augmented. In the starter code
  the augmented copies were created before an 80/20 split, so copies of the same
  photo ended up in both training and validation and inflated the validation score.
* **Consistent preprocessing.** The un-augmented original is stored resized to the
  model input size, exactly like validation/test photos and uploaded photos are
  resized at inference time (the starter centre-cropped only the training originals).
"""

import logging
import random
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np
import requests

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def download_dataset(url: str, raw_dir: str | Path, timeout: int = 60) -> Path:
    """Download and extract the flower photos archive, unless it is already there.

    Args:
        url: Location of the ``.tgz`` archive.
        raw_dir: Target folder that will contain one subfolder per class.
        timeout: Seconds to wait for the server.

    Returns:
        The path of ``raw_dir``.
    """
    raw_dir = Path(raw_dir)
    if raw_dir.is_dir() and any(raw_dir.iterdir()):
        log.info("Raw dataset already present in %s", raw_dir)
        return raw_dir

    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = raw_dir.parent / "flower_photos.tgz"
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(archive, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)

    with tarfile.open(archive) as tar:
        tar.extractall(raw_dir.parent, filter="data")   # 'data' filter blocks unsafe paths
    archive.unlink()
    # The archive's top folder is called flower_photos; it also contains a LICENSE.txt.
    extracted = raw_dir.parent / "flower_photos"
    if extracted != raw_dir:
        extracted.rename(raw_dir)
    log.info("Dataset extracted to %s", raw_dir)
    return raw_dir


def list_class_images(raw_dir: str | Path, extensions: list[str]) -> dict[str, list[Path]]:
    """Map each class (subfolder name) to its sorted list of image files.

    Args:
        raw_dir: Folder with one subfolder per class.
        extensions: Accepted file extensions, e.g. ``[".jpg"]``.

    Returns:
        ``{class_name: [image paths]}``, classes in alphabetical order.
    """
    allowed = {e.lower() for e in extensions}
    classes = {}
    for class_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        images = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in allowed)
        if images:
            classes[class_dir.name] = images
    if not classes:
        raise ValueError(f"No class folders with images found in {raw_dir}")
    return classes


def split_files(files: list[Path], val_fraction: float, test_fraction: float,
                seed: int) -> dict[str, list[Path]]:
    """Shuffle one class's files reproducibly and divide them over train/val/test.

    Args:
        files: The images of a single class.
        val_fraction: Share of the files for validation.
        test_fraction: Share of the files for testing.
        seed: Random seed, so the split is identical on every run.

    Returns:
        ``{"train": [...], "val": [...], "test": [...]}``.
    """
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to less than 1")
    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)
    n_test = round(len(shuffled) * test_fraction)
    n_val = round(len(shuffled) * val_fraction)
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def split_dataset(raw_dir: str | Path, split_dir: str | Path, val_fraction: float,
                  test_fraction: float, seed: int, extensions: list[str]) -> dict[str, dict[str, int]]:
    """Copy the original photos into ``split_dir/{train,val,test}/<class>/`` (stratified).

    Args:
        raw_dir: Folder with one subfolder per class.
        split_dir: Output folder; it is recreated from scratch.
        val_fraction: Share per class for validation.
        test_fraction: Share per class for testing.
        seed: Random seed.
        extensions: Accepted image extensions.

    Returns:
        Number of images per split and class.
    """
    split_dir = Path(split_dir)
    if split_dir.exists():
        shutil.rmtree(split_dir)
    counts: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
    for class_name, files in list_class_images(raw_dir, extensions).items():
        parts = split_files(files, val_fraction, test_fraction, seed)
        for split, split_list in parts.items():
            target = split_dir / split / class_name
            target.mkdir(parents=True, exist_ok=True)
            for file in split_list:
                shutil.copy2(file, target / file.name)
            counts[split][class_name] = len(split_list)
    return counts


def build_augmentation(image_size: tuple[int, int], aug_cfg, seed: int):
    """Keras pipeline that turns one (slightly oversized) image into a random variant.

    Args:
        image_size: Final ``(height, width)``.
        aug_cfg: The ``data.augmentation`` config (rotation, zoom, flip, brightness, contrast).
        seed: Seed for the random layers.

    Returns:
        A ``keras.Sequential`` model, to be called with ``training=True``.
    """
    # Imported lazily: TensorFlow is heavy and not needed for splitting.
    from tensorflow import keras
    from tensorflow.keras import layers

    steps = []
    if aug_cfg.horizontal_flip:
        steps.append(layers.RandomFlip("horizontal", seed=seed))
    steps += [
        layers.RandomRotation(aug_cfg.rotation, fill_mode="reflect", seed=seed),
        layers.RandomZoom(aug_cfg.zoom, fill_mode="reflect", seed=seed),
        layers.RandomCrop(image_size[0], image_size[1], seed=seed),
        layers.RandomBrightness(aug_cfg.brightness, value_range=(0, 255), seed=seed),
        layers.RandomContrast(aug_cfg.contrast, seed=seed),
    ]
    return keras.Sequential(steps, name="data_augmentation")


def augment_training_set(train_dir: str | Path, augmented_dir: str | Path,
                         image_size: tuple[int, int], load_margin: int, aug_cfg,
                         seed: int) -> dict[str, int]:
    """Write every training photo plus ``copies_per_image`` augmented copies to disk.

    The original is stored resized to ``image_size`` (the same preprocessing as validation,
    test and uploaded images). Each copy is resized to ``image_size + load_margin`` and then
    augmented, ending with a random crop back to ``image_size``.

    Args:
        train_dir: The train split (``split_dir/train``), one subfolder per class.
        augmented_dir: Output folder; it is recreated from scratch.
        image_size: ``(height, width)``.
        load_margin: Extra pixels before the random crop.
        aug_cfg: The ``data.augmentation`` config.
        seed: Random seed.

    Returns:
        Number of images written per class.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    augmented_dir = Path(augmented_dir)
    if augmented_dir.exists():
        shutil.rmtree(augmented_dir)
    augmentation = build_augmentation(image_size, aug_cfg, seed)
    height, width = image_size
    counts = {}
    for class_dir in sorted(p for p in Path(train_dir).iterdir() if p.is_dir()):
        out_dir = augmented_dir / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for image_path in sorted(class_dir.iterdir()):
            # cv2 reads and writes BGR; the channel order on disk is therefore unchanged.
            image = cv2.imread(str(image_path))
            if image is None:
                log.warning("Skipping unreadable image %s", image_path)
                continue
            cv2.imwrite(str(out_dir / image_path.name), cv2.resize(image, (width, height)))
            written += 1
            larger = cv2.resize(image, (width + load_margin, height + load_margin))
            batch = np.expand_dims(larger, axis=0).astype("float32")
            for i in range(aug_cfg.copies_per_image):
                copy = augmentation(batch, training=True).numpy()[0]
                copy = np.clip(copy, 0, 255).astype(np.uint8)
                cv2.imwrite(str(out_dir / f"{image_path.stem}_aug{i}{image_path.suffix}"), copy)
                written += 1
        counts[class_dir.name] = written
    return counts
