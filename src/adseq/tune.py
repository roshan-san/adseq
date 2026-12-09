import os
import platform
import subprocess

import mlflow
import optuna
from optuna.trial import FrozenTrial, Trial, TrialState

from .config import UNTUNED, Config, ModelName
from .data import Dataset
from .models import fit, space

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRIAL_SEED = 0


def git_commit() -> str:
    try:
        cmd = ["git", "describe", "--always", "--dirty"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def run_tags(stage: str, model: ModelName) -> dict[str, str]:
    return {
        "stage": stage,
        "model": model,
        "host": os.environ.get("ADSEQ_HOST") or platform.node(),
        "git_commit": git_commit(),
    }


def open_study(cfg: Config, name: ModelName) -> optuna.Study:
    path = cfg.run_dir / f"optuna-{name}.db"
    study = optuna.create_study(
        study_name=name,
        storage=f"sqlite:///{path.as_posix()}",
        direction="minimize",
        load_if_exists=True,
    )
    study.sampler = optuna.samplers.TPESampler(seed=len(study.trials))
    return study


def n_done(study: optuna.Study) -> int:
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))


def run_trial(trial: Trial, name: ModelName, ds: Dataset, max_epochs: int) -> float:
    hp = space(trial, name)
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.log_params(hp)
        _, info = fit(name, hp, ds, TRIAL_SEED, max_epochs)
        mlflow.log_metrics(info)
    return info["val_rmse_scaled"]


def tune(cfg: Config, ds: Dataset, name: ModelName) -> dict:
    if name in UNTUNED:
        print(f"[tune] {name}: nothing to tune")
        return {}
    study = open_study(cfg, name)
    todo = cfg.n_trials - n_done(study)

    def progress(study: optuna.Study, trial: FrozenTrial) -> None:
        if trial.state == TrialState.COMPLETE and trial.value is not None:
            minutes = trial.duration.total_seconds() / 60 if trial.duration else float("nan")
            print(
                f"[tune] {name} trial {n_done(study)}/{cfg.n_trials}: "
                f"val RMSE {trial.value * ds.y_scale:.2f}, "
                f"best {study.best_value * ds.y_scale:.2f} ft^3/min ({minutes:.1f} min)"
            )

    with mlflow.start_run(run_name=f"tune/{name}", tags=run_tags("tune", name)):
        if todo > 0:
            print(f"[tune] {name}: running {todo} of {cfg.n_trials} trials")
            study.optimize(
                lambda trial: run_trial(trial, name, ds, cfg.max_epochs),
                n_trials=todo,
                callbacks=[progress],
            )
        else:
            print(f"[tune] {name}: already tuned ({cfg.n_trials} trials)")
        best, val = study.best_params, study.best_value
        mlflow.log_params(best)
        mlflow.log_metrics({"best_val_rmse_scaled": val, "best_val_rmse": val * ds.y_scale})
    print(f"[tune] {name}: done, best val RMSE {val * ds.y_scale:.2f} ft^3/min  {best}")
    return best
