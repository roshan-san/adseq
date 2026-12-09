import io
import sys
from typing import Annotated

import mlflow
import tyro
from dotenv import load_dotenv
from mlflow.lightgbm import autolog as autolog_lightgbm

from .config import EVAL_STRIDE, TUNE_STRIDE, Config
from .data import Dataset, build_dataset, load_processed
from .evaluate import evaluate, reproduce
from .report import make_report
from .tune import tune

Cfg = Annotated[Config, tyro.conf.arg(name="")]


def start_tracking(cfg: Config) -> None:
    mlflow.set_experiment(cfg.experiment)
    autolog_lightgbm(log_models=False, log_datasets=False, silent=True)


def load(stride: int) -> Dataset:
    print(f"[data] loading the data, a window every {stride} minute(s)")
    return build_dataset(load_processed(), stride)


def tune_cmd(cfg: Cfg) -> None:
    print(f"[tune] experiment '{cfg.name}': {' '.join(cfg.models)}, {cfg.n_trials} trials each")
    start_tracking(cfg)
    ds = load(TUNE_STRIDE)
    for name in cfg.models:
        tune(cfg, ds, name)


def evaluate_cmd(cfg: Cfg) -> None:
    print(f"[eval] experiment '{cfg.name}': {' '.join(cfg.models)}")
    start_tracking(cfg)
    ds = load(EVAL_STRIDE)
    for name in cfg.models:
        evaluate(cfg, ds, name)


def report_cmd(cfg: Cfg) -> None:
    start_tracking(cfg)
    make_report(cfg)


def reproduce_cmd() -> None:
    reproduce()


def main() -> None:
    load_dotenv(".env")
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    tyro.extras.subcommand_cli_from_dict(
        {
            "tune": tune_cmd,
            "evaluate": evaluate_cmd,
            "report": report_cmd,
            "reproduce": reproduce_cmd,
        }
    )
