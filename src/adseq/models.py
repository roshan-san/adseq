import copy

import lightgbm as lgb
import mlflow
import numpy as np
import torch
from optuna.trial import Trial
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import ModelName
from .data import WINDOWS, Dataset, chunks

RIDGE_CV_GAP = 300
RNN_PATIENCE = 20
RNN_EPOCH_WINDOWS = 30_000
LGBM_MAX_ROUNDS = 5000
LGBM_PATIENCE = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


def fit_ridge(ds: Dataset) -> tuple[Pipeline, dict]:
    rows = ds.part("train")
    model = make_pipeline(StandardScaler(), RidgeCV(cv=TimeSeriesSplit(gap=RIDGE_CV_GAP)))
    model.fit(ds.X[rows].astype(float), ds.y_true[rows])
    ridge = model.named_steps["ridgecv"]
    return model, {"alpha": float(ridge.alpha_), "n_params": ridge.coef_.size + 1}


def sj_mlp_pipeline(seed: int) -> Pipeline:
    mlp = MLPRegressor(
        hidden_layer_sizes=(20,),
        solver="sgd",
        learning_rate="invscaling",
        alpha=155,
        max_iter=200,
        early_stopping=True,
        random_state=seed,
    )
    return make_pipeline(StandardScaler(), mlp)


def fit_sj_mlp(ds: Dataset, seed: int) -> tuple[Pipeline, dict]:
    rows = ds.part("train")
    model = sj_mlp_pipeline(seed)
    model.fit(ds.X[rows].astype(float), ds.y_true[rows].astype(float))
    mlp = model.named_steps["mlpregressor"]
    n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    return model, {"epochs_run": mlp.n_iter_, "n_params": n_params}


def space_lgbm(trial: Trial) -> dict:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 5e-3, 0.2, log=True),
        "num_leaves": trial.suggest_categorical("num_leaves", [7, 15, 31, 63, 127]),
        "min_data_in_leaf": trial.suggest_categorical("min_data_in_leaf", [5, 10, 20, 50, 100]),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.1, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "window": trial.suggest_categorical("window", list(WINDOWS)),
    }


def tree_input(ds: Dataset, idx: np.ndarray, window: int) -> np.ndarray:
    return np.hstack([ds.windows(idx, window).reshape(len(idx), -1), ds.static[idx]])


def fit_lgbm(residual: bool, hp: dict, ds: Dataset, seed: int) -> tuple[lgb.Booster, dict]:
    target = ds.y - ds.base_level(residual)
    train, val = ds.part("train"), ds.part("val")
    params = {k: v for k, v in hp.items() if k != "window"} | {
        "objective": "l2",
        "metric": "rmse",
        "bagging_freq": 1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    d_train = lgb.Dataset(tree_input(ds, train, hp["window"]), target[train], free_raw_data=True)
    d_val = d_train.create_valid(tree_input(ds, val, hp["window"]), target[val])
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


def predict_lgbm(booster: lgb.Booster, residual: bool, hp: dict, ds: Dataset) -> np.ndarray:
    def predict_chunk(c: np.ndarray) -> np.ndarray:
        x = tree_input(ds, c, hp["window"])
        return np.asarray(booster.predict(x, num_iteration=booster.best_iteration))

    out = np.concatenate([predict_chunk(c) for c in chunks(np.arange(len(ds.y)))])
    return ds.unscale(out + ds.base_level(residual))


class RecurrentNet(nn.Module):
    def __init__(self, cell: str, residual: bool, hp: dict, n_seq: int, n_static: int):
        super().__init__()
        self.rnn = CELLS[cell](
            n_seq,
            hp["hidden_size"],
            hp["num_layers"],
            batch_first=True,
            dropout=hp["dropout"] if hp["num_layers"] > 1 else 0.0,
        )
        self.dropout = nn.Dropout(hp["dropout"])
        self.head = nn.Linear(hp["hidden_size"] + n_static, 1)
        if residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, seq: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(seq)
        return self.head(torch.cat([self.dropout(out[:, -1]), static], dim=-1)).squeeze(-1)


def space_recurrent(trial: Trial) -> dict:
    return {
        "lr": trial.suggest_float("lr", 1e-4, 3e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "hidden_size": trial.suggest_categorical("hidden_size", [16, 32, 64, 128, 256]),
        "num_layers": trial.suggest_int("num_layers", 1, 2),
        "window": trial.suggest_categorical("window", list(WINDOWS)),
    }


def net_input(ds: Dataset, idx: np.ndarray, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(ds.windows(idx, window)).to(DEVICE),
        torch.from_numpy(ds.static[idx]).to(DEVICE),
    )


def fit_recurrent(
    cell: str, residual: bool, hp: dict, ds: Dataset, seed: int, max_epochs: int
) -> tuple[RecurrentNet, dict]:
    train, val = ds.part("train"), ds.part("val")
    target = torch.from_numpy((ds.y - ds.base_level(residual)).astype(np.float32))

    torch.manual_seed(seed)
    model = RecurrentNet(cell, residual, hp, ds.n_seq, ds.n_static).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = nn.MSELoss()

    def train_epoch() -> float:
        model.train()
        order = train[torch.randperm(len(train))[:RNN_EPOCH_WINDOWS].numpy()]
        loss_sum = 0.0
        for i in range(0, len(order), hp["batch_size"]):
            batch = order[i : i + hp["batch_size"]]
            loss = loss_fn(model(*net_input(ds, batch, hp["window"])), target[batch].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * len(batch)
        return loss_sum / len(order)

    def val_rmse() -> float:
        model.eval()
        sq_sum = 0.0
        with torch.no_grad():
            for c in chunks(val):
                pred = model(*net_input(ds, c, hp["window"]))
                sq_sum += (pred - target[c].to(DEVICE)).pow(2).sum().item()
        return (sq_sum / len(val)) ** 0.5

    best_rmse, best_epoch, best_state = val_rmse(), 0, copy.deepcopy(model.state_dict())
    mlflow.log_metric("epoch_val_rmse_scaled", best_rmse, step=0)
    for epoch in range(1, max_epochs + 1):
        train_mse, rmse = train_epoch(), val_rmse()
        mlflow.log_metrics(
            {"epoch_train_mse_scaled": train_mse, "epoch_val_rmse_scaled": rmse}, step=epoch
        )
        if rmse < best_rmse:
            best_rmse, best_epoch, best_state = rmse, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= RNN_PATIENCE:
            break

    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"best_epoch": best_epoch, "val_rmse_scaled": best_rmse, "n_params": n_params}


def predict_recurrent(net: RecurrentNet, residual: bool, hp: dict, ds: Dataset) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        out = np.concatenate(
            [
                net(*net_input(ds, c, hp["window"])).cpu().numpy().astype(float)
                for c in chunks(np.arange(len(ds.y)))
            ]
        )
    return ds.unscale(out + ds.base_level(residual))


Fitted = RecurrentNet | lgb.Booster | Pipeline | None


def fit(name: ModelName, hp: dict, ds: Dataset, seed: int, max_epochs: int) -> tuple[Fitted, dict]:
    residual = name.endswith("_res")
    if name == "persistence":
        return None, {"n_params": 0}
    if name == "ridge":
        return fit_ridge(ds)
    if name == "sj_mlp":
        return fit_sj_mlp(ds, seed)
    if name.startswith("lgbm"):
        return fit_lgbm(residual, hp, ds, seed)
    return fit_recurrent(name.removesuffix("_res"), residual, hp, ds, seed, max_epochs)


def predict(fitted: Fitted, name: ModelName, hp: dict, ds: Dataset) -> np.ndarray:
    residual = name.endswith("_res")
    if fitted is None:
        return ds.y_prev
    if isinstance(fitted, Pipeline):
        return np.asarray(fitted.predict(ds.X.astype(float)))
    if isinstance(fitted, lgb.Booster):
        return predict_lgbm(fitted, residual, hp, ds)
    return predict_recurrent(fitted, residual, hp, ds)


def space(trial: Trial, name: ModelName) -> dict:
    return space_lgbm(trial) if name.startswith("lgbm") else space_recurrent(trial)
