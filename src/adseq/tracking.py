import os
import platform
import subprocess

import mlflow
import pandas as pd

from .config import Config, ModelName


def git_commit() -> str:
    try:
        cmd = ["git", "describe", "--always", "--dirty"]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def run_tags(stage: str, model: ModelName) -> dict[str, str]:
    return {
        "stage": stage,
        "model": model,
        "host": os.environ.get("ADSEQ_HOST") or platform.node(),
        "git_commit": git_commit(),
    }


def latest(cfg: Config, stage: str) -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_names=[cfg.experiment],
        filter_string=f"tags.stage = '{stage}' AND attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    if runs.empty:
        return runs
    runs["model"] = runs["tags.model"]
    return runs.drop_duplicates("model").set_index("model")
