import io
import sys
from typing import Annotated, get_args

import mlflow
import tyro
from dotenv import load_dotenv
from mlflow.lightgbm import autolog as autolog_lightgbm

from . import baselines, recurrent, trees
from .config import Config, ModelName
from .report import make_report

Cfg = Annotated[Config, tyro.conf.arg(name="")]


def start_tracking(cfg: Config) -> None:
    mlflow.set_experiment(cfg.experiment)
    autolog_lightgbm(log_models=False, log_datasets=False, silent=True)


FOLDERS = (baselines, trees, recurrent)
if sorted(m for f in FOLDERS for m in f.MODELS) != sorted(get_args(ModelName)):
    raise RuntimeError("every model name must belong to exactly one folder")


def picked(cfg: Config, models: tuple[ModelName, ...]) -> list[ModelName]:
    return [name for name in cfg.models if name in models]


def tune_cmd(cfg: Cfg) -> None:
    print(f"[tune] experiment '{cfg.name}': {' '.join(cfg.models)}, {cfg.n_trials} trials each")
    start_tracking(cfg)
    for folder in FOLDERS:
        if names := picked(cfg, folder.MODELS):
            folder.tune_models(cfg, names)


def evaluate_cmd(cfg: Cfg) -> None:
    print(f"[eval] experiment '{cfg.name}': {' '.join(cfg.models)}")
    start_tracking(cfg)
    for folder in FOLDERS:
        if names := picked(cfg, folder.MODELS):
            folder.evaluate_models(cfg, names)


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
