"""Tests for the model building blocks, features, evaluation, training and tuning."""

import json

import mlflow
import numpy as np
import pytest
from omegaconf import OmegaConf
from tensorflow import keras

from flower_classifier import evaluate, model, tracking
from flower_classifier.features import load_features
from flower_classifier.train import run_training, train_head
from flower_classifier.tune import run_tuning, suggest_params


def extractor(size=32):
    return model.build_feature_extractor("MobileNetV2", (size, size), None, "avg", 1 / 127.5, -1.0)


def test_extractor_is_frozen_and_includes_preprocessing():
    ext = extractor()
    assert ext.output_shape == (None, 1280)
    assert not ext.trainable_weights
    assert ext.get_layer("preprocess").scale == pytest.approx(1 / 127.5)


def test_assembled_model_equals_head_on_features():
    """Classifying an image must give the same result as the head on its stored features."""
    ext = extractor()
    head = model.build_head(1280, 5, 16, 0.2, 1e-4, 1e-3)
    full = model.assemble_model(ext, head)
    images = np.random.default_rng(0).integers(0, 255, (4, 32, 32, 3)).astype("float32")
    np.testing.assert_allclose(full.predict(images, verbose=0),
                               head.predict(ext.predict(images, verbose=0), verbose=0), atol=1e-5)
    assert full.output_shape == (None, 5)


def test_features_written_for_every_split(features_dir):
    splits, class_names = load_features(features_dir)
    assert class_names == ["daisy", "roses", "tulips"]
    assert {k: len(v[1]) for k, v in splits.items()} == {"train": 84, "val": 9, "test": 9}
    assert splits["train"][0].shape[1] == 1280


def test_train_head_learns_separable_data():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    x = rng.normal(size=(100, 8)) + y[:, None] * 3
    params = {"dense_units": 8, "dropout": 0.0, "l2": 1e-6, "learning_rate": 1e-2, "batch_size": 16}
    head, history = train_head((x, y), (x, y), 2, params, max_epochs=30, patience=5, seed=1)
    assert history["val_accuracy"][-1] > 0.9


def test_evaluate_predictions_and_plots(tmp_path):
    y = np.array([0, 1, 2, 2])
    probs = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.6, .3, .1]])
    m = evaluate.evaluate_predictions(y, probs, ["a", "b", "c"])
    assert m["accuracy"] == 0.75 and m["top2_accuracy"] == 0.75
    assert m["confusion_matrix"][2] == [1, 0, 1]
    assert m["per_class"]["c"]["recall"] == 0.5
    cm_path = evaluate.plot_confusion_matrix(m["confusion_matrix"], ["a", "b", "c"], tmp_path / "cm.png")
    assert cm_path.exists()
    hist = {"loss": [1, .5], "val_loss": [1, .6], "accuracy": [.5, .8], "val_accuracy": [.4, .7]}
    assert evaluate.plot_history(hist, tmp_path / "h.png").exists()


def test_suggest_params_from_config():
    import optuna

    space = {"lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
             "units": {"type": "categorical", "choices": [8, 16]}, "n": {"type": "int", "low": 1, "high": 3}}
    params = suggest_params(optuna.create_study().ask(), space)
    assert 1e-4 <= params["lr"] <= 1e-2 and params["units"] in (8, 16) and 1 <= params["n"] <= 3
    with pytest.raises(ValueError):
        suggest_params(optuna.create_study().ask(), {"x": {"type": "string"}})


def test_tune_then_train_end_to_end(pipeline_cfg, features_dir, tmp_path):
    best = run_tuning(pipeline_cfg)
    tuned = OmegaConf.load(tmp_path / "tuned.yaml")
    assert set(best) == set(tuned) == {"dense_units", "dropout", "l2", "learning_rate", "batch_size"}

    cfg = OmegaConf.merge(pipeline_cfg, {"model": tuned})
    metrics = run_training(cfg)
    assert 0 <= metrics["accuracy"] <= 1

    models = tmp_path / "models"
    loaded = keras.models.load_model(models / "flower_model.keras")
    assert loaded.predict(np.zeros((1, 32, 32, 3)), verbose=0).shape == (1, 3)
    assert json.loads((models / "class_names.json").read_text()) == ["daisy", "roses", "tulips"]
    assert (models / "plots" / "confusion_matrix.png").exists()

    runs = mlflow.search_runs(experiment_names=["flower-classifier"])
    assert len(runs) == 1 + 3 + 1                         # study + trials + train
    train_run = runs[runs["tags.mlflow.runName"] == "train"].iloc[0]
    assert "metrics.test_accuracy" in train_run and "params.model.dropout" in train_run
    assert mlflow.MlflowClient().get_registered_model("flower-classifier").name == "flower-classifier"


def test_quality_gate(pipeline_cfg, features_dir):
    cfg = OmegaConf.merge(pipeline_cfg, {"train": {"min_test_accuracy": 1.01}})
    with pytest.raises(ValueError, match="quality gate"):
        run_training(cfg)


def test_unreachable_mlflow_server_fails_fast():
    with pytest.raises(RuntimeError, match="mlflow server"):
        tracking.setup_mlflow("http://127.0.0.1:9", "x")


def test_tracking_helpers(tmp_path):
    assert tracking.flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}
    lock = tmp_path / "dvc.lock"
    lock.write_text("stages:\n  split:\n    outs:\n    - path: data/split\n      md5: abc.dir\n")
    assert tracking.data_versions(lock) == {"data.split": "abc.dir"}
    assert tracking.data_versions(tmp_path / "missing.lock") == {}
    assert isinstance(tracking.git_commit(), str)
