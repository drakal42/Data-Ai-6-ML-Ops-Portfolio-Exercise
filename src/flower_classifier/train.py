"""DVC stage ``train``: train the head, evaluate on the test set, save and log the model.

Usage::

    python -m flower_classifier.train                # default head hyperparameters
    python -m flower_classifier.train model=tuned    # best hyperparameters from Optuna
"""

import json
import logging
from pathlib import Path

import hydra
import mlflow
import mlflow.tensorflow
import numpy as np
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras

from flower_classifier.evaluate import evaluate_predictions, plot_confusion_matrix, plot_history
from flower_classifier.features import load_features
from flower_classifier.model import assemble_model, build_feature_extractor, build_head
from flower_classifier.tracking import data_versions, flatten, git_commit, setup_mlflow

log = logging.getLogger(__name__)


def train_head(train: tuple[np.ndarray, np.ndarray], val: tuple[np.ndarray, np.ndarray],
               n_classes: int, params: dict, max_epochs: int, patience: int, seed: int,
               extra_callbacks: list | None = None) -> tuple[keras.Model, dict]:
    """Train the classification head on the stored features.

    Early stopping watches the validation loss and restores the best epoch's weights.

    Args:
        train: ``(features, labels)`` of the augmented training set.
        val: ``(features, labels)`` of the validation set.
        n_classes: Number of classes.
        params: Head hyperparameters (dense_units, dropout, l2, learning_rate, batch_size).
        max_epochs: Upper limit of epochs.
        patience: Early-stopping patience in epochs.
        seed: Random seed (weight initialisation, shuffling, dropout).
        extra_callbacks: e.g. the Optuna pruning callback.

    Returns:
        ``(trained head, history dict)``.
    """
    keras.utils.set_random_seed(seed)
    head = build_head(train[0].shape[1], n_classes, params["dense_units"], params["dropout"],
                      params["l2"], params["learning_rate"])
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                               restore_best_weights=True)]
    history = head.fit(*train, validation_data=val, epochs=max_epochs,
                       batch_size=params["batch_size"], callbacks=callbacks + (extra_callbacks or []),
                       verbose=0)
    return head, history.history


def run_training(cfg: DictConfig) -> dict:
    """Train with ``cfg.model`` hyperparameters, evaluate on test, save and log everything.

    Args:
        cfg: The full Hydra configuration.

    Returns:
        The test metrics.

    Raises:
        ValueError: When the test accuracy is below ``train.min_test_accuracy``.
    """
    t = cfg.train
    splits, class_names = load_features(cfg.features.output_dir)
    params = OmegaConf.to_container(cfg.model, resolve=True)
    setup_mlflow(cfg.mlflow.tracking_uri, cfg.mlflow.experiment_name)

    with mlflow.start_run(run_name="train") as run:
        mlflow.set_tags({"git_commit": git_commit(), "stage": "train", **data_versions()})
        mlflow.log_params(flatten({"model": params, "data": OmegaConf.to_container(cfg.data.augmentation),
                                   "features.backbone": cfg.features.backbone, "seed": cfg.seed}))
        mlflow.log_params({f"n_{split}": len(splits[split][1]) for split in splits})

        head, history = train_head(splits["train"], splits["val"], len(class_names), params,
                                   t.max_epochs, t.early_stopping_patience, cfg.seed)
        for epoch in range(len(history["loss"])):
            mlflow.log_metrics({k: float(v[epoch]) for k, v in history.items()}, step=epoch)

        # The test set is used exactly once, after all choices were made on validation.
        x_test, y_test = splits["test"]
        metrics = evaluate_predictions(y_test, head.predict(x_test, verbose=0), class_names)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items() if isinstance(v, float)})
        mlflow.log_metrics({f"test_f1_{c}": m["f1-score"] for c, m in metrics["per_class"].items()})
        mlflow.log_metric("epochs_trained", len(history["loss"]))

        plots = Path(t.plots_dir)
        mlflow.log_artifact(str(plot_confusion_matrix(metrics["confusion_matrix"], class_names,
                                                      plots / "confusion_matrix.png")), "plots")
        mlflow.log_artifact(str(plot_history(history, plots / "training_curves.png")), "plots")

        f = cfg.features
        model = assemble_model(build_feature_extractor(f.backbone, tuple(cfg.data.image_size), f.weights,
                                                       f.pooling, f.preprocess.scale, f.preprocess.offset),
                               head)
        Path(t.model_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(t.model_path)
        Path(t.class_names_path).write_text(json.dumps(class_names))
        Path(t.metrics_path).write_text(json.dumps(
            {k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
        mlflow.log_dict(metrics, "test_metrics.json")
        mlflow.log_artifact(t.class_names_path)
        mlflow.tensorflow.log_model(model, name="model",
                                    registered_model_name=cfg.mlflow.registered_model_name)
        log.info("Run %s: test accuracy %.3f, macro F1 %.3f", run.info.run_id,
                 metrics["accuracy"], metrics["macro_f1"])

    if metrics["accuracy"] < t.min_test_accuracy:
        raise ValueError(f"Test accuracy {metrics['accuracy']:.3f} is below the quality gate "
                         f"{t.min_test_accuracy}")
    return metrics


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entry point of the ``train`` stage."""
    run_training(cfg)


if __name__ == "__main__":
    main()
