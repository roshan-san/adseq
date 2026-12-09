import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from ..config import Config, ModelName
from ..tracking import run_tags
from .data import Flat, Rows, load
from .models import FITS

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


def evaluate(cfg: Config, data: Flat, name: ModelName) -> None:
    print(f"[eval] {name}: nothing to tune; seeds {' '.join(map(str, cfg.seeds))}")
    n_inputs = 1 if name == "persistence" else data.X.shape[1]
    rows = data.rows
    preds = []
    scores: dict[str, list[dict[str, float]]] = {split: [] for split in SPLITS}

    with mlflow.start_run(run_name=f"eval/{name}", tags=run_tags("eval", name)):
        for seed in cfg.seeds:
            with mlflow.start_run(run_name=f"seed-{seed}", nested=True, tags={"seed": str(seed)}):
                pred, info = FITS[name](data, seed)
                seed_scores = {}
                for split in SPLITS:
                    idx = rows.part(split)
                    seed_scores[split] = regression_metrics(rows.y_true[idx], pred[idx], n_inputs)
                    scores[split].append(seed_scores[split])
                mlflow.log_param("seed", seed)
                mlflow.log_metrics(info)
                mlflow.log_metrics(
                    {f"{s}_{k}": v for s, m in seed_scores.items() for k, v in m.items()}
                )
            preds.append(pred)
            val, test = seed_scores["val"], seed_scores["test"]
            print(
                f"[eval] {name} seed {seed}: val RMSE {val['rmse']:.2f}; "
                f"test RMSE {test['rmse']:.2f}, R2 {test['r2']:.3f}"
            )

        for split, per_seed in scores.items():
            log_summary(split, per_seed)
        mlflow.log_metric("n_seeds", float(len(cfg.seeds)))
        log_preds(rows, np.array(preds))
    print(
        f"[eval] {name}: done, val RMSE {mean_std(scores['val'])}, "
        f"test RMSE {mean_std(scores['test'])} ft^3/min"
    )


def evaluate_models(cfg: Config, names: list[ModelName]) -> None:
    data = load()
    for name in names:
        evaluate(cfg, data, name)


def tune_models(cfg: Config, names: list[ModelName]) -> None:
    for name in names:
        print(f"[tune] {name}: nothing to tune")
