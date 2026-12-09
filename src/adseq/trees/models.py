import lightgbm as lgb
import numpy as np

from ..config import ModelName
from .data import Hourly, chunks, tree_input

LGBM_MAX_ROUNDS = 5000
LGBM_PATIENCE = 100
RESIDUAL: dict[ModelName, bool] = {"lgbm": False, "lgbm_res": True}


def fit_lgbm(residual: bool, hp: dict, data: Hourly, seed: int) -> tuple[lgb.Booster, dict]:
    rows = data.rows
    target = rows.target(residual)
    train, val = rows.part("train"), rows.part("val")
    params = {k: v for k, v in hp.items() if k != "window"} | {
        "objective": "l2",
        "metric": "rmse",
        "bagging_freq": 1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    d_train = lgb.Dataset(tree_input(data, train, hp["window"]), target[train])
    d_val = d_train.create_valid(tree_input(data, val, hp["window"]), target[val])
    booster = lgb.train(
        params,
        d_train,
        num_boost_round=LGBM_MAX_ROUNDS,
        valid_sets=[d_val],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(LGBM_PATIENCE, verbose=False)],
    )
    best = booster.best_iteration
    trees = booster.dump_model(num_iteration=best)["tree_info"]
    return booster, {
        "best_round": best,
        "val_rmse_scaled": booster.best_score["val"]["rmse"],
        "n_params": sum(t["num_leaves"] for t in trees),
    }


def predict_lgbm(booster: lgb.Booster, residual: bool, hp: dict, data: Hourly) -> np.ndarray:
    def predict_chunk(c: np.ndarray) -> np.ndarray:
        x = tree_input(data, c, hp["window"])
        return np.asarray(booster.predict(x, num_iteration=booster.best_iteration))

    rows = data.rows
    out = np.concatenate([predict_chunk(c) for c in chunks(np.arange(len(rows.dates)))])
    return rows.unscale(out + rows.base_level(residual))
