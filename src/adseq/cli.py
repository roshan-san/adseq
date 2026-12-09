import io
import sys
from typing import Annotated

import mlflow
import tyro
from dotenv import load_dotenv
from mlflow.lightgbm import autolog as autolog_lightgbm

from .config import Config
from .evaluate import evaluate_models
from .report import make_report
from .tune import tune_models

Cfg = Annotated[Config, tyro.conf.arg(name="")]


def start_tracking(cfg: Config) -> None:
    mlflow.set_experiment(cfg.experiment)
    autolog_lightgbm(log_models=False, log_datasets=False, silent=True)


def tune_cmd(cfg: Cfg) -> None:
    print(f"[tune] experiment '{cfg.name}': {' '.join(cfg.models)}, {cfg.n_trials} trials each")
    start_tracking(cfg)
    tune_models(cfg)


def evaluate_cmd(cfg: Cfg) -> None:
    print(f"[eval] experiment '{cfg.name}': {' '.join(cfg.models)}")
    start_tracking(cfg)
    evaluate_models(cfg)


def report_cmd(cfg: Cfg) -> None:
    make_report(cfg)


def main() -> None:
    load_dotenv(".env")
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
    tyro.extras.subcommand_cli_from_dict(
        {
            "tune": tune_cmd,
            "evaluate": evaluate_cmd,
            "report": report_cmd,
        }
    )
