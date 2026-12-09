from ..config import ModelName
from .evaluate import evaluate_models
from .models import RESIDUAL
from .tune import tune_models

MODELS: tuple[ModelName, ...] = tuple(RESIDUAL)

__all__ = ["MODELS", "evaluate_models", "tune_models"]
