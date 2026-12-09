import copy

import mlflow
import numpy as np
import torch
from torch import nn

from ..config import ModelName
from .data import Hourly, chunks

PATIENCE = 20
EPOCH_WINDOWS = 30_000
CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
MODELS: tuple[ModelName, ...] = ("rnn", "gru", "lstm", "rnn_res", "gru_res", "lstm_res")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

    def on_rows(self, data: Hourly, idx: np.ndarray) -> torch.Tensor:
        seq = torch.from_numpy(data.windows(idx, self.window)).to(DEVICE)
        clock = torch.from_numpy(data.clock[idx]).to(DEVICE)
        return self(seq, clock)


def fit_recurrent(
    name: ModelName, hp: dict, data: Hourly, seed: int, max_epochs: int
) -> tuple[RecurrentNet, dict]:
    rows = data.rows
    train, val = rows.part("train"), rows.part("val")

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
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"best_epoch": best_epoch, "val_rmse_scaled": best_rmse, "n_params": n_params}


def predict_recurrent(net: RecurrentNet, data: Hourly) -> np.ndarray:
    rows = data.rows
    net.eval()
    with torch.no_grad():
        out = np.concatenate(
            [
                net.on_rows(data, c).cpu().numpy().astype(float)
                for c in chunks(np.arange(len(rows.dates)))
            ]
        )
    return rows.unscale(out + rows.base_level(net.residual))
