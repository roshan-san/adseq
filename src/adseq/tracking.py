import os
import platform

import mlflow
import pandas as pd

from .config import Config, ModelName


def run_tags(stage: str, model: ModelName) -> dict[str, str]:
    return {
        "stage": stage,
        "model": model,
        "host": os.environ.get("ADSEQ_HOST") or platform.node(),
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
