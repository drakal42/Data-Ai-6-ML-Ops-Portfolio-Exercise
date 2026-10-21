"""MLflow helpers: connect to the tracking server and tag runs with code and data versions."""

import logging
import subprocess
from pathlib import Path

import mlflow
import requests
import yaml

log = logging.getLogger(__name__)


def setup_mlflow(tracking_uri: str, experiment_name: str) -> None:
    """Point MLflow at the tracking server and select the experiment.

    Fails fast with a clear message when an HTTP server is configured but not running
    (otherwise MLflow keeps retrying for minutes).

    Args:
        tracking_uri: e.g. ``http://127.0.0.1:5000`` or a ``file:``/``sqlite:`` URI.
        experiment_name: Created if it does not exist yet.
    """
    if tracking_uri.startswith("http"):
        try:
            requests.get(f"{tracking_uri.rstrip('/')}/health", timeout=5).raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(
                f"MLflow server not reachable at {tracking_uri}. Start it first with:\n"
                "    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000") from e
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def git_commit() -> str:
    """Current Git commit hash, or ``"unknown"`` outside a Git repository."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_versions(lock_file: str | Path = "dvc.lock") -> dict[str, str]:
    """DVC hashes of the pipeline outputs, so every run records which data it used.

    Args:
        lock_file: The ``dvc.lock`` file.

    Returns:
        ``{"data.<stage>": md5}`` for every stage output in the lock file.
    """
    path = Path(lock_file)
    if not path.exists():
        return {}
    lock = yaml.safe_load(path.read_text()) or {}
    return {f"data.{stage}": out["md5"]
            for stage, info in lock.get("stages", {}).items()
            for out in info.get("outs", []) if "md5" in out}


def flatten(params: dict, prefix: str = "") -> dict[str, object]:
    """Flatten nested config values into ``{"a.b": value}`` for ``mlflow.log_params``."""
    flat = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat
