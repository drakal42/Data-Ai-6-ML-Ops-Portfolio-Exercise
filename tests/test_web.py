import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tensorflow import keras

from flower_classifier.features import image_dataset
from flower_classifier.flower_web import create_app, load_settings
from flower_classifier.predict import FlowerPredictor, InvalidImageError

CLASSES = ["daisy", "roses", "tulips"]


def encode(image_bgr: np.ndarray, ext: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(ext, image_bgr)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def model_files(tmp_path: Path) -> Path:
    """A tiny model with the same interface as the real one: raw RGB in, probabilities out."""
    keras.utils.set_random_seed(0)
    inputs = keras.Input((32, 32, 3))
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = keras.layers.GlobalAveragePooling2D()(x)
    model = keras.Model(inputs, keras.layers.Dense(len(CLASSES), activation="softmax")(x))
    model.save(tmp_path / "model.keras")
    (tmp_path / "class_names.json").write_text(json.dumps(CLASSES))
    (tmp_path / "metrics.json").write_text(json.dumps({"accuracy": 0.9, "confusion_matrix": [[1]]}))
    return tmp_path


@pytest.fixture
def web_config(model_files: Path, monkeypatch) -> Path:
    monkeypatch.setenv("MODEL_VERSION", "test-123")
    config = model_files / "web.yaml"
    config.write_text(
        f"model_path: {(model_files / 'model.keras').as_posix()}\n"
        f"class_names_path: {(model_files / 'class_names.json').as_posix()}\n"
        f"metrics_path: {(model_files / 'metrics.json').as_posix()}\n"
        "model_version: ${oc.env:MODEL_VERSION,local}\n"
        "host: 127.0.0.1\nport: 8000\nmax_upload_mb: 0.05\ntop_k: 2\n")
    return config


@pytest.fixture
def client(web_config: Path):
    with TestClient(create_app(web_config)) as test_client:    # `with` runs the startup (model loading)
        yield test_client


@pytest.fixture
def predictor(model_files: Path) -> FlowerPredictor:
    return FlowerPredictor.from_files(model_files / "model.keras", model_files / "class_names.json",
                                      model_files / "metrics.json", "v1")


# --- predictor -----------------------------------------------------------------------------------

def test_predictor_reads_size_and_metadata(predictor):
    assert predictor.image_size == (32, 32)
    assert predictor.info == {"version": "v1", "model_file": "model.keras", "test_metrics": {"accuracy": 0.9}}


def test_preprocess_gives_rgb_not_bgr(predictor):
    red = np.zeros((50, 40, 3), np.uint8)
    red[..., 2] = 255                                      # OpenCV stores BGR: channel 2 is red
    batch = predictor.preprocess(encode(red))
    assert batch.shape == (1, 32, 32, 3) and batch.dtype == np.float32
    assert batch[0, ..., 0].min() == 255 and batch[0, ..., 1:].max() == 0


def test_preprocess_matches_training_pipeline(predictor, tmp_path):
    """Uploads must be processed exactly like the validation/test photos during training."""
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, (75, 60, 3), dtype=np.uint8)
    path = tmp_path / "photos" / "daisy" / "photo.jpg"
    path.parent.mkdir(parents=True)
    path.write_bytes(encode(photo, ".jpg"))
    images, _ = next(iter(image_dataset(tmp_path / "photos", (32, 32), 1)))
    np.testing.assert_allclose(predictor.preprocess(path.read_bytes()), images.numpy(), atol=1e-4)


def test_predict_returns_sorted_top_k(predictor):
    result = predictor.predict(encode(np.full((40, 40, 3), 120, np.uint8)), top_k=3)
    probabilities = [r["probability"] for r in result]
    assert probabilities == sorted(probabilities, reverse=True)
    assert {r["label"] for r in result} == set(CLASSES)
    assert sum(r["probability"] for r in result) == pytest.approx(1.0, abs=1e-5)


def test_invalid_bytes_raise(predictor):
    with pytest.raises(InvalidImageError):
        predictor.preprocess(b"definitely not an image")


def test_class_count_must_match_model(model_files):
    model = keras.models.load_model(model_files / "model.keras")
    with pytest.raises(ValueError, match="3 outputs but there are 2"):
        FlowerPredictor(model, ["daisy", "roses"])


# --- web app -------------------------------------------------------------------------------------

def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "api/v1/predict" in response.text


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test-123"}


def test_model_info(client):
    info = client.get("/api/v1/model").json()
    assert info["classes"] == CLASSES
    assert info["input_size"] == [32, 32]
    assert info["version"] == "test-123"
    assert info["test_metrics"] == {"accuracy": 0.9}


@pytest.mark.parametrize("ext, mime", [(".jpg", "image/jpeg"), (".png", "image/png"),
                                       (".webp", "image/webp")])
def test_predict_upload(client, ext, mime):
    image = encode(np.full((64, 64, 3), (40, 180, 220), np.uint8), ext)
    response = client.post("/api/v1/predict", files={"file": (f"flower{ext}", image, mime)})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in CLASSES and body["label"] == body["top_k"][0]["label"]
    assert len(body["top_k"]) == 2                                    # top_k from the config
    assert body["top_k"][0]["probability"] >= body["top_k"][1]["probability"]
    assert body["model_version"] == "test-123" and body["latency_ms"] >= 0


def test_rejects_non_image(client):
    response = client.post("/api/v1/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_rejects_unreadable_image(client):
    broken = ("broken.jpg", b"not really a jpeg", "image/jpeg")
    response = client.post("/api/v1/predict", files={"file": broken})
    assert response.status_code == 400
    assert "not a readable image" in response.json()["detail"]


def test_rejects_too_large_upload(client):
    big = encode(np.random.default_rng(0).integers(0, 256, (400, 400, 3), dtype=np.uint8))  # > 0.05 MB
    response = client.post("/api/v1/predict", files={"file": ("big.png", big, "image/png")})
    assert response.status_code == 413


def test_missing_file_field(client):
    assert client.post("/api/v1/predict").status_code == 422


def test_app_does_not_start_without_model(web_config, tmp_path):
    web_config.write_text(web_config.read_text().replace("model.keras", "missing.keras"))
    with pytest.raises(ValueError), TestClient(create_app(web_config)):
        pass


def test_settings_from_environment(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/models/v2.keras")
    monkeypatch.setenv("PORT", "9000")
    cfg = load_settings("conf/web/default.yaml")
    assert cfg.model_path == "/models/v2.keras" and int(cfg.port) == 9000
    assert cfg.class_names_path == "models/class_names.json"


def test_custom_predictor_factory(web_config, predictor):
    """Any predictor can be plugged in, e.g. a model loaded from the MLflow registry."""
    with TestClient(create_app(web_config, predictor_factory=lambda cfg: predictor)) as test_client:
        assert test_client.get("/health").json()["model_version"] == "v1"
