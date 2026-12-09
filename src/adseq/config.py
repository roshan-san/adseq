from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

RUNS = Path("runs")

TUNE_STRIDE = 10
EVAL_STRIDE = 1


ModelName = Literal[
    "sj_mlp",
    "persistence",
    "ridge",
    "lgbm",
    "lgbm_res",
    "rnn",
    "gru",
    "lstm",
    "rnn_res",
    "gru_res",
    "lstm_res",
]

UNTUNED: tuple[ModelName, ...] = ("persistence", "ridge", "sj_mlp")


@dataclass
class Config:
    name: str = "main"
    models: tuple[ModelName, ...] = get_args(ModelName)
    n_trials: int = 30
    seeds: tuple[int, ...] = tuple(range(1, 6))
    max_epochs: int = 200

    @property
    def experiment(self) -> str:
        return f"/Shared/adseq-{self.name}"

    @property
    def run_dir(self) -> Path:
        d = RUNS / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d
