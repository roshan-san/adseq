import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.artifacts import load_dict
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

from .config import UNTUNED, Config, ModelName
from .data import TARGET, Dataset, load_processed
from .models import fit, predict, sj_mlp_pipeline
from .tracking import latest, run_tags

SPLITS = ("train", "val", "test")


def regression_metrics(y: np.ndarray, p: np.ndarray, k: int = 1) -> dict[str, float]:
    n = len(y)
    rmse = float(root_mean_squared_error(y, p))
    mape = float(mean_absolute_percentage_error(y, p))
    r2 = float(r2_score(y, p, force_finite=False))
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n > k + 1 else float("nan")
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


def log_preds(ds: Dataset, preds: np.ndarray) -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "preds.npz")
        np.savez_compressed(
            path,
            dates=ds.dates.strftime("%Y-%m-%d %H:%M").to_numpy(str),
            split=ds.split,
            y_true=ds.y_true,
            preds=preds,
        )
        mlflow.log_artifact(str(path))


def mean_std(scores: list[dict[str, float]]) -> str:
    rmse = pd.Series([s["rmse"] for s in scores])
    return f"{rmse.mean():.2f}" + (f" ± {rmse.std():.2f}" if len(rmse) > 1 else "")


def evaluate(cfg: Config, ds: Dataset, name: ModelName) -> None:
    hp = best_params(cfg, name)
    n_inputs = 1 if name == "persistence" else ds.n_features
    preds = []
    scores: dict[str, list[dict[str, float]]] = {split: [] for split in SPLITS}

    with mlflow.start_run(run_name=f"eval/{name}", tags=run_tags("eval", name)):
        mlflow.log_param("y_scale", ds.y_scale)
        for seed in cfg.seeds:
            with mlflow.start_run(run_name=f"seed-{seed}", nested=True, tags={"seed": str(seed)}):
                fitted, info = fit(name, hp, ds, seed, cfg.max_epochs)
                pred = predict(fitted, name, hp, ds)
                seed_scores = {}
                for split in SPLITS:
                    rows = ds.part(split)
                    seed_scores[split] = regression_metrics(ds.y_true[rows], pred[rows], n_inputs)
                    scores[split].append(seed_scores[split])
                mlflow.log_params({"seed": seed, **hp})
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
        log_preds(ds, np.array(preds))
    print(
        f"[eval] {name}: done, val RMSE {mean_std(scores['val'])}, "
        f"test RMSE {mean_std(scores['test'])} ft^3/min"
    )


SJ_NOTEBOOK = {
    "train_mse": 265.418,
    "rmse": 20.294,
    "mape": 0.134,
    "r2": 0.776,
    "adj_r2": 0.776,
    "teei": 0.469,
}


def reproduce() -> None:
    df = load_processed()
    X, y = df.drop(columns=TARGET).to_numpy(float), df[TARGET].to_numpy(float)
    X_train, X_test, y_train, y_test = map(
        np.asarray, train_test_split(X, y, test_size=0.2, shuffle=False)
    )
    print(f"[reproduce] their split: {len(y_train)} train, {len(y_test)} test rows; seed 1")
    model = sj_mlp_pipeline(seed=1).fit(X_train, y_train)
    m = regression_metrics(y_test, np.asarray(model.predict(X_test)), X.shape[1])
    ours = {
        "train_mse": float(mean_squared_error(y_train, model.predict(X_train))),
        **{k: m[k] for k in ("rmse", "r2", "adj_r2", "teei")},
        "mape": m["mape"] / 100,
    }
    for k, published in SJ_NOTEBOOK.items():
        verdict = "match" if round(ours[k], 3) == published else "DIFFERS"
        print(f"[reproduce] {k:9s} theirs {published:8.3f}  ours {ours[k]:8.3f}  {verdict}")
