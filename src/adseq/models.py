"""Every model. `fit` trains one and returns a function that predicts every row, plus info.

With `refit=n`, a model trains on train+val ("pretest") instead of train: networks for n epochs
and LightGBM for n rounds, without early stopping; ridge and the S&J MLP redo their own
selection on the larger set and ignore n.
"""

import copy
from collections.abc import Callable

import lightgbm as lgb
import mlflow
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import ModelName
from .data import HORIZON, Data, chunks

UNTUNED: tuple[ModelName, ...] = ("persistence", "ridge", "sj_mlp")
LGBM_MAX_ROUNDS = 5000
LGBM_PATIENCE = 100
PATIENCE = 20
EPOCH_WINDOWS = 30_000
CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Predict = Callable[[], np.ndarray]


def fit(
    name: ModelName, hp: dict, data: Data, seed: int, max_epochs: int, refit: int | None = None
) -> tuple[Predict, dict]:
    if name == "persistence":
        return lambda: data.rows.y_prev, {"n_params": 0}
    if name == "ridge":
        return fit_ridge(data, refit)
    if name == "sj_mlp":
        return fit_sj_mlp(data, seed, refit)
    if name.startswith("lgbm"):
        return fit_lgbm(name, hp, data, seed, refit)
    if name.removesuffix("_res") in CELLS:
        return fit_recurrent(name, hp, data, seed, max_epochs, refit)
    raise ValueError(f"no fit for model {name}: add it to models.fit")


def fit_rows(data: Data, refit: int | None) -> np.ndarray:
    return data.rows.part("train" if refit is None else "pretest")


# --- baselines: S&J's features at each row, fit on every train row (no stride) ---


def fit_ridge(data: Data, refit: int | None) -> tuple[Predict, dict]:
    train = fit_rows(data, refit)
    model = make_pipeline(StandardScaler(), RidgeCV(cv=TimeSeriesSplit(gap=HORIZON)))
    model.fit(data.flat[train], data.rows.y_true[train])
    ridge = model.named_steps["ridgecv"]
    info = {"alpha": float(ridge.alpha_), "n_params": ridge.coef_.size + 1}
    return lambda: np.asarray(model.predict(data.flat)), info


def fit_sj_mlp(data: Data, seed: int, refit: int | None) -> tuple[Predict, dict]:
    mlp = MLPRegressor(
        hidden_layer_sizes=(20,),
        solver="sgd",
        learning_rate="invscaling",
        alpha=155,
        max_iter=200,
        early_stopping=True,
        random_state=seed,
    )
    train = fit_rows(data, refit)
    model = make_pipeline(StandardScaler(), mlp)
    model.fit(data.flat[train], data.rows.y_true[train])
    mlp = model.named_steps["mlpregressor"]
    n_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    info = {"epochs_run": mlp.n_iter_, "n_params": n_params}
    return lambda: np.asarray(model.predict(data.flat)), info


# --- LightGBM: the hourly window flattened, plus the clock ---


def tree_input(data: Data, idx: np.ndarray, window: int) -> np.ndarray:
    n_seq = window * data.hourly.shape[1]
    out = np.empty((len(idx), n_seq + data.clock.shape[1]), np.float32)
    for c in chunks(np.arange(len(idx))):
        out[c, :n_seq] = data.windows(idx[c], window).reshape(len(c), -1)
        out[c, n_seq:] = data.clock[idx[c]]
    return out


def fit_lgbm(
    name: ModelName, hp: dict, data: Data, seed: int, refit: int | None
) -> tuple[Predict, dict]:
    rows = data.rows
    residual = name.endswith("_res")
    target = rows.target(residual)
    train, val = fit_rows(data, refit), rows.part("val")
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
    info: dict[str, float] = {}
    if refit is None:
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
        info["val_rmse_scaled"] = booster.best_score["val"]["rmse"]
    else:
        booster = lgb.train(params, d_train, num_boost_round=refit)
        best = refit
    trees = booster.dump_model(num_iteration=best)["tree_info"]
    info |= {"best_round": best, "n_params": sum(t["num_leaves"] for t in trees)}

    def predict() -> np.ndarray:
        out = [
            np.asarray(booster.predict(tree_input(data, c, hp["window"]), num_iteration=best))
            for c in chunks(np.arange(len(rows.dates)))
        ]
        return rows.unscale(np.concatenate(out) + rows.base_level(residual))

    return predict, info


# --- recurrent nets: the hourly window as a sequence, the clock into the head ---


class RecurrentNet(nn.Module):
    def __init__(self, name: ModelName, hp: dict, n_seq: int, n_clock: int):
        super().__init__()
        self.residual = name.endswith("_res")
        self.window = hp["window"]
        self.rnn = CELLS[name.removesuffix("_res")](
            n_seq,
            hp["hidden_size"],
            hp["num_layers"],
            batch_first=True,
            dropout=hp["dropout"] if hp["num_layers"] > 1 else 0.0,
        )
        self.dropout = nn.Dropout(hp["dropout"])
        self.head = nn.Linear(hp["hidden_size"] + n_clock, 1)
        if self.residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, seq: torch.Tensor, clock: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(seq)
        return self.head(torch.cat([self.dropout(out[:, -1]), clock], dim=-1)).squeeze(-1)

    def on_rows(self, data: Data, idx: np.ndarray) -> torch.Tensor:
        seq = torch.from_numpy(data.windows(idx, self.window)).to(DEVICE)
        clock = torch.from_numpy(data.clock[idx]).to(DEVICE)
        return self(seq, clock)


def fit_recurrent(
    name: ModelName, hp: dict, data: Data, seed: int, max_epochs: int, refit: int | None
) -> tuple[Predict, dict]:
    rows = data.rows
    train, val = fit_rows(data, refit), rows.part("val")

    torch.manual_seed(seed)
    model = RecurrentNet(name, hp, data.hourly.shape[1], data.clock.shape[1]).to(DEVICE)
    target = torch.from_numpy(rows.target(model.residual)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = nn.MSELoss()

    def train_epoch() -> float:
        model.train()
        order = train[torch.randperm(len(train))[:EPOCH_WINDOWS].numpy()]
        loss_sum = 0.0
        for i in range(0, len(order), hp["batch_size"]):
            batch = order[i : i + hp["batch_size"]]
            loss = loss_fn(model.on_rows(data, batch), target[batch])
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
                sq_sum += (model.on_rows(data, c) - target[c]).pow(2).sum().item()
        return (sq_sum / len(val)) ** 0.5

    n_params = sum(p.numel() for p in model.parameters())
    if refit is None:
        best_rmse, best_epoch, best_state = val_rmse(), 0, copy.deepcopy(model.state_dict())
        mlflow.log_metric("epoch_val_rmse_scaled", best_rmse, step=0)
        for epoch in range(1, max_epochs + 1):
            train_mse, rmse = train_epoch(), val_rmse()
            mlflow.log_metrics(
                {"epoch_train_mse_scaled": train_mse, "epoch_val_rmse_scaled": rmse}, step=epoch
            )
            if rmse < best_rmse:
                best_rmse, best_epoch, best_state = rmse, epoch, copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= PATIENCE:
                break
        model.load_state_dict(best_state)
        info = {"best_epoch": best_epoch, "val_rmse_scaled": best_rmse, "n_params": n_params}
    else:
        for epoch in range(1, refit + 1):
            mlflow.log_metric("epoch_train_mse_scaled", train_epoch(), step=epoch)
        info = {"best_epoch": refit, "n_params": n_params}

    def predict() -> np.ndarray:
        model.eval()
        with torch.no_grad():
            out = [
                model.on_rows(data, c).cpu().numpy().astype(float)
                for c in chunks(np.arange(len(rows.dates)))
            ]
        return rows.unscale(np.concatenate(out) + rows.base_level(model.residual))

    return predict, info
