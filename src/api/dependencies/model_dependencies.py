
"""Dependencies for machine learning model access."""

from functools import lru_cache
from pathlib import Path

from src.inference.model_router import ModelRouter


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODELS_DIRECTORY = PROJECT_ROOT / "models"

PREPROCESSOR_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "preprocessors"
    / "preprocessing_pipeline.joblib"
)


@lru_cache(maxsize=1)
def get_model_router() -> ModelRouter:
    """Return a shared model router instance."""

    return ModelRouter(
        models_directory=MODELS_DIRECTORY,
        preprocessor_path=PREPROCESSOR_PATH,
    )
