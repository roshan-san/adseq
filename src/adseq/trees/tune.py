import mlflow
import optuna
from optuna.trial import FrozenTrial, Trial, TrialState

from ..config import TUNE_STRIDE, Config, ModelName
from ..tracking import run_tags
from .data import WINDOWS, Hourly, load
from .models import RESIDUAL, fit_lgbm

TRIAL_SEED = 0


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


def space(trial: Trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 5e-3, 0.2, log=True),
        "num_leaves": trial.suggest_categorical("num_leaves", [7, 15, 31, 63, 127]),
        "min_data_in_leaf": trial.suggest_categorical("min_data_in_leaf", [5, 10, 20, 50, 100]),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.1, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "window": trial.suggest_categorical("window", list(WINDOWS)),
    }


def tune(cfg: Config, data: Hourly, name: ModelName) -> None:
    residual = RESIDUAL[name]
    y_scale = data.rows.y_scale
    study = open_study(cfg, name)
    todo = cfg.n_trials - n_done(study)

    def objective(trial: Trial) -> float:
        hp = space(trial)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(hp)
            _, info = fit_lgbm(residual, hp, data, TRIAL_SEED)
            mlflow.log_metrics(info)
        return info["val_rmse_scaled"]

    def progress(study: optuna.Study, trial: FrozenTrial) -> None:
        if trial.state == TrialState.COMPLETE and trial.value is not None:
            minutes = trial.duration.total_seconds() / 60 if trial.duration else float("nan")
            print(
                f"[tune] {name} trial {n_done(study)}/{cfg.n_trials}: "
                f"val RMSE {trial.value * y_scale:.2f}, "
                f"best {study.best_value * y_scale:.2f} ft^3/min ({minutes:.1f} min)"
            )

    with mlflow.start_run(run_name=f"tune/{name}", tags=run_tags("tune", name)):
        if todo > 0:
            print(f"[tune] {name}: running {todo} of {cfg.n_trials} trials")
            study.optimize(objective, n_trials=todo, callbacks=[progress])
        else:
            print(f"[tune] {name}: already tuned ({cfg.n_trials} trials)")
        best, val = study.best_params, study.best_value
        mlflow.log_params(best)
        mlflow.log_dict(best, "best_params.json")
        mlflow.log_metrics(
            {
                "n_trials": n_done(study),
                "best_val_rmse_scaled": val,
                "best_val_rmse": val * y_scale,
            }
        )
    print(f"[tune] {name}: done, best val RMSE {val * y_scale:.2f} ft^3/min  {best}")


def tune_models(cfg: Config, names: list[ModelName]) -> None:
    data = load(TUNE_STRIDE)
    for name in names:
        tune(cfg, data, name)
