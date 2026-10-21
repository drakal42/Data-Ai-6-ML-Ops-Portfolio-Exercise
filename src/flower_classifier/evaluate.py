"""Model evaluation: metrics per class, confusion matrix and training curves."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                     # no display needed (CI, servers)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score  # noqa: E402


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray,
                         class_names: list[str]) -> dict:
    """Compute the evaluation metrics from predicted class probabilities.

    Args:
        y_true: True label indices.
        probabilities: ``(n_samples, n_classes)`` predicted probabilities.
        class_names: Label order.

    Returns:
        Accuracy, top-2 accuracy, macro precision/recall/F1, per-class metrics and the
        confusion matrix (rows = true class, columns = predicted class).
    """
    labels = list(range(len(class_names)))
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": float(report["accuracy"]),
        "top2_accuracy": float(top_k_accuracy_score(y_true, probabilities, k=2, labels=labels)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {c: {k: float(v) for k, v in report[c].items()} for c in class_names},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion_matrix(matrix: list[list[int]], class_names: list[str], path: str | Path) -> Path:
    """Save the confusion matrix as a PNG.

    Args:
        matrix: Rows = true class, columns = predicted class.
        class_names: Label order.
        path: Output file.

    Returns:
        The output path.
    """
    m = np.array(matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black")
    fig.tight_layout()
    return _save(fig, path)


def plot_history(history: dict[str, list[float]], path: str | Path) -> Path:
    """Save loss and accuracy per epoch (train vs. validation) as a PNG.

    Args:
        history: ``keras.callbacks.History.history``.
        path: Output file.

    Returns:
        The output path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy"), strict=True):
        ax.plot(history[metric], label="train")
        ax.plot(history[f"val_{metric}"], label="validation")
        ax.set_xlabel("Epoch")
        ax.set_title(metric.capitalize())
        ax.legend()
    fig.tight_layout()
    return _save(fig, path)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
