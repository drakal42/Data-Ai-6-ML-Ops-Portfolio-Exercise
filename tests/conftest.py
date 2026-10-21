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
