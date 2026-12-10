"""Every model. `fit` trains one and returns a function that predicts every row, plus info.

With `refit=n`, a model trains on train+val ("pretest") instead of train: networks for n epochs
without early stopping; ridge and the S&J MLP redo their own selection on the larger set and
ignore n.

Residual models learn a correction to a base forecast: `_res` to persistence, `_ridge` to ridge.
"""

import copy
from collections.abc import Callable
from functools import cache

import mlflow
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from .config import ModelName
from .data import HORIZON, Data, chunks

UNTUNED: tuple[ModelName, ...] = ("persistence", "ridge", "sj_mlp")
PATIENCE = 20
EPOCH_WINDOWS = 30_000
RIDGE_FOLDS = 5
CELLS = {"rnn": nn.RNN, "lstm": nn.LSTM}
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
    if cell(name) in CELLS:
        return fit_recurrent(name, hp, data, seed, max_epochs, refit)
    raise ValueError(f"no fit for model {name}: add it to models.fit")


def fit_rows(data: Data, refit: int | None) -> np.ndarray:
    return data.rows.part("train" if refit is None else "pretest")


def cell(name: ModelName) -> str:
    return name.split("_")[0]


def base_level(name: ModelName, data: Data, refit: int | None) -> np.ndarray:
    """Scaled forecast a residual model corrects; zero for the plain models."""
    rows = data.rows
    if name.endswith("_res"):
        return rows.scale(rows.y_prev)
    if name.endswith("_ridge"):
        return rows.scale(ridge_base(data, pretest=refit is not None))
    return np.zeros_like(rows.y_true)


def residual_target(data: Data, level: np.ndarray) -> np.ndarray:
    return (data.rows.scale(data.rows.y_true) - level).astype(np.float32)


# --- baselines: S&J's features at each row, fit on every train row (no stride) ---


def ridge() -> Pipeline:
    return make_pipeline(StandardScaler(), RidgeCV(cv=TimeSeriesSplit(gap=HORIZON)))


def fit_ridge(data: Data, refit: int | None) -> tuple[Predict, dict]:
    train = fit_rows(data, refit)
    model = ridge()
    model.fit(data.flat[train], data.rows.y_true[train])
    reg = model.named_steps["ridgecv"]
    info = {"alpha": float(reg.alpha_), "n_params": reg.coef_.size + 1}
    return lambda: np.asarray(model.predict(data.flat)), info


@cache
def ridge_base(data: Data, pretest: bool) -> np.ndarray:
    """Ridge forecast of every row, the base of the `_ridge` models.

    Fit on every train row (train+val for the refit), no stride, so tuning and evaluation share
    one base. The fit rows themselves get out-of-fold forecasts: they are cut into RIDGE_FOLDS
    blocks in time, and each block is predicted by a ridge fit on the rows more than 24 h away
    from it, so the residuals learned on train look like the ones met on val and test.
    """
    rows = data.rows
    fit_idx = np.flatnonzero(np.isin(rows.split, ("train", "val") if pretest else ("train",)))
    out = np.asarray(ridge().fit(data.flat[fit_idx], rows.y_true[fit_idx]).predict(data.flat))
    t = rows.pos[fit_idx]
    for block in np.array_split(np.arange(len(fit_idx)), RIDGE_FOLDS):
        far = (t < t[block[0]] - HORIZON) | (t > t[block[-1]] + HORIZON)
        model = ridge().fit(data.flat[fit_idx[far]], rows.y_true[fit_idx[far]])
        out[fit_idx[block]] = model.predict(data.flat[fit_idx[block]])
    print(
        f"[base] ridge on {'train+val' if pretest else 'train'}: {len(fit_idx)} rows, "
        f"out-of-fold over {RIDGE_FOLDS} blocks"
    )
    return out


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


# --- recurrent nets: the hourly window as a sequence, the clock into the head ---


class RecurrentNet(nn.Module):
    def __init__(self, name: ModelName, hp: dict, n_seq: int, n_clock: int):
        super().__init__()
        self.residual = name != cell(name)
        self.window = hp["window"]
        self.rnn = CELLS[cell(name)](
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
    level = base_level(name, data, refit)
    target = torch.from_numpy(residual_target(data, level)).to(DEVICE)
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
        return rows.unscale(np.concatenate(out) + level)

    return predict, info
