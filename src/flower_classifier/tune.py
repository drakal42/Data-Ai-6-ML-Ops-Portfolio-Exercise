"""Hyperparameter tuning with Optuna (TPE sampler + median pruning), tracked in MLflow.

The search space lives in ``conf/tune/optuna.yaml``. Every trial is a nested MLflow run; the
best hyperparameters are written to ``conf/model/tuned.yaml`` for the ``train`` stage.

Usage::

    python -m flower_classifier.tune
    python -m flower_classifier.tune tune.n_trials=50
"""

import logging
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import optuna  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from tensorflow import keras  # noqa: E402

from flower_classifier.features import load_features  # noqa: E402
from flower_classifier.tracking import data_versions, git_commit, setup_mlflow  # noqa: E402
from flower_classifier.train import train_head  # noqa: E402

log = logging.getLogger(__name__)


def suggest_params(trial: optuna.Trial, search_space: dict) -> dict:
    """Draw one set of hyperparameters from the search space in the config.

    Args:
        trial: The Optuna trial.
        search_space: ``{name: {type: float|int|categorical, ...}}``.

    Returns:
        ``{name: value}``.
    """
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
        else:
            raise ValueError(f"Unknown parameter type {spec['type']!r} for {name}")
    return params


class PruningCallback(keras.callbacks.Callback):
    """Report the validation metric to Optuna after every epoch; stop hopeless trials."""

    def __init__(self, trial: optuna.Trial, monitor: str):
        """Store the trial and the metric to report."""
        super().__init__()
        self.trial, self.monitor = trial, monitor

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Report the metric and raise ``TrialPruned`` when Optuna says so."""
        self.trial.report(float(logs[self.monitor]), step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"pruned at epoch {epoch}")


def run_tuning(cfg: DictConfig) -> dict:
    """Run the Optuna study and write the best hyperparameters to ``tune.output_config``.

    Args:
        cfg: The full Hydra configuration.

    Returns:
        The best hyperparameters.
    """
    tc = cfg.tune
    splits, class_names = load_features(cfg.features.output_dir)
    space = OmegaConf.to_container(tc.search_space, resolve=True)
    setup_mlflow(cfg.mlflow.tracking_uri, cfg.mlflow.experiment_name)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, space)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            try:
                _, history = train_head(splits["train"], splits["val"], len(class_names), params,
                                        tc.max_epochs, tc.early_stopping_patience, cfg.seed + trial.number,
                                        [PruningCallback(trial, tc.objective)])
            except optuna.TrialPruned:
                mlflow.set_tag("state", "pruned")
                raise
            # Early stopping restored the epoch with the lowest val_loss: report that epoch.
            best_epoch = min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)
            score = float(history[tc.objective][best_epoch])
            mlflow.log_metrics({tc.objective: score, "best_epoch": best_epoch,
                                "val_loss": float(history["val_loss"][best_epoch])})
            mlflow.set_tag("state", "complete")
            return score

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=tc.pruner.n_startup_trials,
                                           n_warmup_steps=tc.pruner.n_warmup_steps))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    with mlflow.start_run(run_name="optuna-study"):
        mlflow.set_tags({"git_commit": git_commit(), "stage": "tune", **data_versions()})
        mlflow.log_params({"n_trials": tc.n_trials, "sampler": "TPE", "pruner": "Median",
                           "objective": tc.objective})
        study.optimize(objective, n_trials=tc.n_trials)

        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        mlflow.log_metrics({f"best_{tc.objective}": study.best_value, "n_pruned": pruned})
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        log_study_plots(study)

    best = {**OmegaConf.to_container(cfg.model, resolve=True), **study.best_params}
    out = Path(tc.output_config)
    out.write_text("# Best hyperparameters found by `python -m flower_classifier.tune` "
                   f"(best {tc.objective} = {study.best_value:.4f} on the validation set).\n"
                   + OmegaConf.to_yaml(OmegaConf.create(best)))
    log.info("Best %s %.4f with %s (%d of %d trials pruned) -> %s", tc.objective, study.best_value,
             study.best_params, pruned, len(study.trials), out)
    return best


def log_study_plots(study: optuna.Study) -> None:
    """Log Optuna's optimisation history and parameter importances as MLflow artifacts."""
    from optuna.visualization import matplotlib as ovm

    plots = {"optimization_history.png": ovm.plot_optimization_history,
             "param_importances.png": ovm.plot_param_importances}
    for filename, plot in plots.items():
        try:
            ax = plot(study)
        except (ValueError, RuntimeError) as e:     # e.g. too few completed trials for importances
            log.warning("Skipping %s: %s", filename, e)
            continue
        fig = ax.figure if hasattr(ax, "figure") else ax[0].figure
        fig.tight_layout()
        mlflow.log_figure(fig, f"plots/{filename}")
        plt.close(fig)


@hydra.main(config_path="../../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra entry point for tuning."""
    run_tuning(cfg)


if __name__ == "__main__":
    main()
