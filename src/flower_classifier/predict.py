"""Load the trained model and classify image bytes (used by the web app).

Uploaded images get exactly the same preprocessing as the validation and test photos during
training: decoded as RGB by TensorFlow and resized (bilinear) to the model's input size, just
like ``keras.utils.image_dataset_from_directory`` does. Scaling to [-1, 1] is part of the model.
"""

import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

log = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """The uploaded bytes are not an image TensorFlow can decode."""


class FlowerPredictor:
    """A trained flower model with its class names.

    Args:
        model: Keras model that takes raw RGB images (0-255) and returns class probabilities.
        class_names: Label of each output, in output order.
        info: Extra metadata shown by the API (version, test metrics, ...).

    Raises:
        ValueError: When the number of model outputs and class names differ.
    """

    def __init__(self, model: keras.Model, class_names: list[str], info: dict | None = None):
        """Check that model and class names belong together."""
        n_outputs = model.output_shape[-1]
        if n_outputs != len(class_names):
            raise ValueError(f"Model has {n_outputs} outputs but there are {len(class_names)} class names")
        self.model, self.class_names, self.info = model, list(class_names), info or {}

    @classmethod
    def from_files(cls, model_path: str | Path, class_names_path: str | Path,
                   metrics_path: str | Path | None = None, version: str = "local") -> "FlowerPredictor":
        """Load the model saved by the ``train`` stage.

        Args:
            model_path: The ``.keras`` file.
            class_names_path: JSON list of class names.
            metrics_path: Optional JSON with the test metrics of this model.
            version: Model version label, e.g. a git commit.

        Returns:
            The predictor.
        """
        model = keras.models.load_model(model_path)
        class_names = json.loads(Path(class_names_path).read_text())
        info = {"version": version, "model_file": Path(model_path).name}
        if metrics_path and Path(metrics_path).exists():
            info["test_metrics"] = {k: v for k, v in json.loads(Path(metrics_path).read_text()).items()
                                    if isinstance(v, float)}
        log.info("Loaded model %s (%d classes, version %s)", model_path, len(class_names), version)
        return cls(model, class_names, info)

    @property
    def image_size(self) -> tuple[int, int]:
        """Input ``(height, width)`` of the model."""
        _, height, width, _ = self.model.input_shape
        return int(height), int(width)

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Decode image bytes to a ``(1, height, width, 3)`` float32 RGB batch.

        Args:
            image_bytes: Contents of a JPEG, PNG, GIF, BMP or WebP file.

        Returns:
            The batch, values 0-255.

        Raises:
            InvalidImageError: When the bytes cannot be decoded as an image.
        """
        try:
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
        except (tf.errors.InvalidArgumentError, ValueError) as e:
            raise InvalidImageError(
                "The file is not a readable image (use JPEG, PNG, GIF, BMP or WebP)") from e
        image = tf.image.resize(image, self.image_size, method="bilinear")
        return image.numpy()[np.newaxis].astype("float32")

    def predict(self, image_bytes: bytes, top_k: int = 3) -> list[dict]:
        """Classify one image.

        Args:
            image_bytes: Contents of the image file.
            top_k: Number of classes to return.

        Returns:
            ``[{"label": ..., "probability": ...}, ...]``, most likely first.
        """
        probabilities = self.model(self.preprocess(image_bytes), training=False).numpy()[0]
        order = np.argsort(probabilities)[::-1][:top_k]
        return [{"label": self.class_names[i], "probability": float(probabilities[i])} for i in order]
