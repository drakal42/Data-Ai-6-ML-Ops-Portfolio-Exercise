"""Model building blocks: frozen pretrained feature extractor + small trainable head.

Based on the course's flower_model.py (MobileNetV2 transfer learning), with two fixes:
the images are now scaled to the range MobileNetV2 was trained on ([-1, 1]), and the
preprocessing is part of the saved model, so inference always matches training.
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_feature_extractor(backbone: str, image_size: tuple[int, int], weights: str | None,
                            pooling: str, scale: float, offset: float) -> keras.Model:
    """Frozen pretrained network that maps a raw RGB image (0-255) to a feature vector.

    Args:
        backbone: Name of a ``keras.applications`` model, e.g. ``"MobileNetV2"``.
        image_size: ``(height, width)`` of the input images.
        weights: ``"imagenet"``, or ``None`` for random weights (tests).
        pooling: Global pooling of the last feature map (``"avg"`` or ``"max"``).
        scale: Pixel scaling expected by the backbone.
        offset: Pixel offset expected by the backbone.

    Returns:
        A non-trainable Keras model: ``(None, height, width, 3) -> (None, n_features)``.
    """
    base = getattr(keras.applications, backbone)(
        include_top=False, weights=weights, pooling=pooling, input_shape=(*image_size, 3))
    base.trainable = False
    inputs = keras.Input(shape=(*image_size, 3), name="image")
    x = layers.Rescaling(scale, offset=offset, name="preprocess")(inputs)
    outputs = base(x, training=False)          # keeps BatchNorm layers in inference mode
    return keras.Model(inputs, outputs, name="feature_extractor")


def build_head(n_features: int, n_classes: int, dense_units: int, dropout: float, l2: float,
               learning_rate: float) -> keras.Model:
    """Trainable classification head on top of the feature vectors.

    Args:
        n_features: Length of the feature vector (1280 for MobileNetV2).
        n_classes: Number of flower classes.
        dense_units: Size of the hidden dense layer.
        dropout: Dropout rate before and after the hidden layer.
        l2: L2 weight-decay factor of the hidden layer.
        learning_rate: Adam learning rate.

    Returns:
        A compiled Keras model: ``(None, n_features) -> (None, n_classes)`` class probabilities.
    """
    head = keras.Sequential([
        keras.Input(shape=(n_features,), name="features"),
        layers.Dropout(dropout),
        layers.Dense(dense_units, activation="relu", kernel_regularizer=regularizers.l2(l2)),
        layers.Dropout(dropout),
        layers.Dense(n_classes, activation="softmax"),
    ], name="head")
    head.compile(optimizer=keras.optimizers.Adam(learning_rate),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return head


def assemble_model(extractor: keras.Model, head: keras.Model) -> keras.Model:
    """Join extractor and trained head into one model that classifies raw images.

    Args:
        extractor: Output of :func:`build_feature_extractor`.
        head: A trained head from :func:`build_head`.

    Returns:
        ``(None, height, width, 3)`` raw RGB images -> ``(None, n_classes)`` probabilities.
    """
    inputs = keras.Input(shape=extractor.input_shape[1:], name="image")
    outputs = head(extractor(inputs))
    return keras.Model(inputs, outputs, name="flower_classifier")
