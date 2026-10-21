"""Tests for the data preparation (split + augmentation)."""

from pathlib import Path

import cv2
import pytest
from omegaconf import OmegaConf

from flower_classifier import data
from tests.conftest import CLASSES

EXT = [".jpg", ".jpeg", ".png"]


def names_in(folder: Path) -> set[str]:
    return {p.name for p in folder.rglob("*.jpg")}


def test_list_class_images_ignores_other_files(raw_dataset):
    classes = data.list_class_images(raw_dataset, EXT)
    assert list(classes) == list(CLASSES)
    assert all(len(files) == 20 for files in classes.values())


def test_list_class_images_empty_folder_raises(tmp_path):
    with pytest.raises(ValueError):
        data.list_class_images(tmp_path, EXT)


def test_split_files_is_reproducible_and_complete():
    files = [Path(f"img{i}.jpg") for i in range(100)]
    a = data.split_files(files, 0.15, 0.15, seed=1)
    b = data.split_files(files, 0.15, 0.15, seed=1)
    assert a == b
    assert [len(a[s]) for s in ("train", "val", "test")] == [70, 15, 15]
    assert sorted(a["train"] + a["val"] + a["test"]) == sorted(files)


@pytest.mark.parametrize("val, test", [(0.5, 0.5), (-0.1, 0.2), (1.0, 0.0)])
def test_split_files_rejects_bad_fractions(val, test):
    with pytest.raises(ValueError):
        data.split_files([Path("a.jpg")], val, test, seed=1)


def test_split_dataset_is_stratified_and_disjoint(raw_dataset, tmp_path):
    counts = data.split_dataset(raw_dataset, tmp_path / "split", 0.15, 0.15, seed=42, extensions=EXT)
    for cls in CLASSES:   # every class is represented in every split
        assert counts["train"][cls] == 14 and counts["val"][cls] == 3 and counts["test"][cls] == 3
    train, val, test = (names_in(tmp_path / "split" / s) for s in ("train", "val", "test"))
    assert not (train & val) and not (train & test) and not (val & test)   # no photo in two splits


def test_augmentation_only_uses_training_photos(raw_dataset, tmp_path):
    """The leak the starter code had: no copy of a val/test photo may end up in training."""
    pytest.importorskip("tensorflow")
    data.split_dataset(raw_dataset, tmp_path / "split", 0.15, 0.15, seed=42, extensions=EXT)
    aug_cfg = OmegaConf.create({"copies_per_image": 2, "rotation": 0.1, "zoom": 0.1,
                                "horizontal_flip": True, "brightness": 0.1, "contrast": 0.1})
    counts = data.augment_training_set(tmp_path / "split" / "train", tmp_path / "aug",
                                       (32, 32), 8, aug_cfg, seed=42)
    assert counts == {cls: 14 * 3 for cls in CLASSES}        # original + 2 copies

    held_out = {p.stem for s in ("val", "test") for p in (tmp_path / "split" / s).rglob("*.jpg")}
    augmented_sources = {p.stem.split("_aug")[0] for p in (tmp_path / "aug").rglob("*.jpg")}
    assert not augmented_sources & held_out

    image = cv2.imread(str(next((tmp_path / "aug").rglob("*_aug0.jpg"))))
    assert image.shape == (32, 32, 3)


def test_download_extracts_archive_and_skips_when_present(tmp_path, raw_dataset, monkeypatch):
    """The download is faked with a local .tgz built from the synthetic dataset."""
    import io
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(raw_dataset, arcname="flower_photos")

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield buffer.getvalue()

    calls = []
    monkeypatch.setattr(data.requests, "get", lambda url, **kw: calls.append(url) or FakeResponse())
    target = tmp_path / "download" / "flower_photos"
    assert data.download_dataset("https://example.org/f.tgz", target) == target
    assert sorted(data.list_class_images(target, EXT)) == list(CLASSES)
    assert not (target.parent / "flower_photos.tgz").exists()   # archive removed

    data.download_dataset("https://example.org/f.tgz", target)  # second call: no download
    assert len(calls) == 1
