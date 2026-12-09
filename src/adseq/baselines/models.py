from collections.abc import Callable

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import ModelName
from .data import HORIZON, Flat


def fit_ridge(data: Flat) -> tuple[Pipeline, dict]:
    rows = data.rows.part("train")
    model = make_pipeline(StandardScaler(), RidgeCV(cv=TimeSeriesSplit(gap=HORIZON)))
    model.fit(data.X[rows], data.rows.y_true[rows])
    ridge = model.named_steps["ridgecv"]
    return model, {"alpha": float(ridge.alpha_), "n_params": ridge.coef_.size + 1}


def fit_sj_mlp(data: Flat, seed: int) -> tuple[Pipeline, dict]:
    mlp = MLPRegressor(
        hidden_layer_sizes=(20,),
        solver="sgd",
        learning_rate="invscaling",
        alpha=155,
        max_iter=200,
        early_stopping=True,
        random_state=seed,
    )
    rows = data.rows.part("train")
    model = make_pipeline(StandardScaler(), mlp)
    model.fit(data.X[rows], data.rows.y_true[rows])
    mlp = model.named_steps["mlpregressor"]
    n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    return model, {"epochs_run": mlp.n_iter_, "n_params": n_params}


def persistence(data: Flat, seed: int) -> tuple[np.ndarray, dict]:
    return data.rows.y_prev, {"n_params": 0}


def ridge(data: Flat, seed: int) -> tuple[np.ndarray, dict]:
    model, info = fit_ridge(data)
    return np.asarray(model.predict(data.X)), info


def sj_mlp(data: Flat, seed: int) -> tuple[np.ndarray, dict]:
    model, info = fit_sj_mlp(data, seed)
    return np.asarray(model.predict(data.X)), info


FITS: dict[ModelName, Callable[[Flat, int], tuple[np.ndarray, dict]]] = {
    "persistence": persistence,
    "ridge": ridge,
    "sj_mlp": sj_mlp,
}
