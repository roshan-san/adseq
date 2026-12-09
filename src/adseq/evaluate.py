"""Fit each model with its tuned params over several seeds and score every split.

Per seed: fit on train (val for early stopping) -> train and val scores; refit the same params
on train+val for the epochs/rounds the first fit chose -> test scores. The five-seed average
forecast is scored too (metrics ending in `_ens`).
"""

import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.artifacts import load_dict
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from .config import EVAL_STRIDE, Config, ModelName
from .data import Data, Rows, load
from .models import UNTUNED, fit
from .tracking import latest, run_tags

SPLITS = ("train", "val", "test")


def regression_metrics(y: np.ndarray, p: np.ndarray, n_inputs: int) -> dict[str, float]:
    n = len(y)
    rmse = float(root_mean_squared_error(y, p))
    mape = float(mean_absolute_percentage_error(y, p))
    r2 = float(r2_score(y, p, force_finite=False))
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_inputs - 1) if n > n_inputs + 1 else float("nan")
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y, p)),
        "mape": 100 * mape,
        "r2": r2,
        "adj_r2": adj_r2,
        "teei": mape**2 * rmse / adj_r2 if adj_r2 > 0 else float("nan"),
    }


def best_params(cfg: Config, model: ModelName) -> dict:
    seeds = " ".join(map(str, cfg.seeds))
    if model in UNTUNED:
        print(f"[eval] {model}: nothing to tune; seeds {seeds}")
        return {}
    tuned = latest(cfg, "tune")
    done = tuned.at[model, "metrics.n_trials"] if model in tuned.index else 0
    if not done >= cfg.n_trials:
        raise LookupError(
            f"{model}: no finished tuning run with {cfg.n_trials} trials in {cfg.name}: run "
            f"`adseq tune --name {cfg.name} --models {model} --n-trials {cfg.n_trials}` first"
        )
    run = tuned.loc[model]
    print(
        f"[eval] {model}: best of {int(done)} trials "
        f"(val RMSE {run['metrics.best_val_rmse']:.2f} ft^3/min); seeds {seeds}"
    )
    return load_dict(f"runs:/{run['run_id']}/best_params.json")


def log_summary(split: str, per_seed: list[dict[str, float]]) -> None:
    df = pd.DataFrame(per_seed)
    mean = {f"{split}_{m}_mean": float(v) for m, v in df.mean().items()}
    std = {f"{split}_{m}_std": float(v) for m, v in df.std().items()}
    mlflow.log_metrics(mean | std)


def log_preds(rows: Rows, preds: np.ndarray) -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "preds.npz")
        np.savez_compressed(
            path,
            dates=rows.dates.strftime("%Y-%m-%d %H:%M").to_numpy(str),
            split=rows.split,
            y_true=rows.y_true,
            preds=preds,
        )
        mlflow.log_artifact(str(path))


def mean_std(scores: list[dict[str, float]]) -> str:
    rmse = pd.Series([s["rmse"] for s in scores])
    return f"{rmse.mean():.2f}" + (f" ± {rmse.std():.2f}" if len(rmse) > 1 else "")


def score(rows: Rows, pred: np.ndarray, n_inputs: int) -> dict[str, dict[str, float]]:
    out = {}
    for split in SPLITS:
        idx = rows.part(split)
        out[split] = regression_metrics(rows.y_true[idx], pred[idx], n_inputs)
    return out


def flat(scores: dict[str, dict[str, float]], suffix: str = "") -> dict[str, float]:
    return {f"{s}_{k}{suffix}": v for s, m in scores.items() for k, v in m.items()}


def evaluate(cfg: Config, data: Data, name: ModelName) -> None:
    hp = best_params(cfg, name)
    n_inputs = 1 if name == "persistence" else data.n_features
    rows = data.rows
    is_test = rows.split == "test"
    preds = []
    scores: dict[str, list[dict[str, float]]] = {split: [] for split in SPLITS}

    with mlflow.start_run(run_name=f"eval/{name}", tags=run_tags("eval", name)):
        mlflow.log_param("y_scale", rows.y_scale)
        for seed in cfg.seeds:
            with mlflow.start_run(run_name=f"seed-{seed}", nested=True, tags={"seed": str(seed)}):
                predict, info = fit(name, hp, data, seed, cfg.max_epochs)
                steps = int(info.get("best_epoch", info.get("best_round", 0)))
                with mlflow.start_run(run_name="refit", nested=True):
                    refit_predict, refit_info = fit(name, hp, data, seed, cfg.max_epochs, steps)
                    mlflow.log_metrics(refit_info)
                pred = np.where(is_test, refit_predict(), predict())
                seed_scores = score(rows, pred, n_inputs)
                for split in SPLITS:
                    scores[split].append(seed_scores[split])
                mlflow.log_params({"seed": seed, **hp})
                mlflow.log_metrics(info)
                mlflow.log_metrics(flat(seed_scores))
            preds.append(pred)
            val, test = seed_scores["val"], seed_scores["test"]
            print(
                f"[eval] {name} seed {seed}: val RMSE {val['rmse']:.2f}; "
                f"test RMSE {test['rmse']:.2f} (after refit on train+val), R2 {test['r2']:.3f}"
            )

        for split, per_seed in scores.items():
            log_summary(split, per_seed)
        ens = score(rows, np.mean(preds, axis=0), n_inputs)
        mlflow.log_metrics(flat(ens, "_ens"))
        mlflow.log_metric("n_seeds", float(len(cfg.seeds)))
        log_preds(rows, np.array(preds))
    print(
        f"[eval] {name}: done, val RMSE {mean_std(scores['val'])}, "
        f"test RMSE {mean_std(scores['test'])}, "
        f"five-seed average test RMSE {ens['test']['rmse']:.2f} ft^3/min"
    )


def evaluate_models(cfg: Config) -> None:
    data = load(EVAL_STRIDE)
    for name in cfg.models:
        evaluate(cfg, data, name)
