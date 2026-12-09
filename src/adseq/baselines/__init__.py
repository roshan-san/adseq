from ..config import ModelName
from .evaluate import evaluate_models, tune_models
from .models import FITS

MODELS: tuple[ModelName, ...] = tuple(FITS)

__all__ = ["MODELS", "evaluate_models", "tune_models"]
