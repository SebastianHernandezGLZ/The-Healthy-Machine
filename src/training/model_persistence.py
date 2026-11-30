
"""Persistence utilities for trained models and preprocessing pipelines."""

from pathlib import Path

import joblib

from sklearn.compose import ColumnTransformer
from sklearn.utils.validation import check_is_fitted

from src.models.base.base_model import BaseModel


class ModelPersistenceError(ValueError):
    """Raised when saving or loading an artifact fails."""


class ModelPersistence:
    """Save and load trained models and preprocessing pipelines."""

    @staticmethod
    def save_model(
        model: BaseModel,
        file_path: str | Path,
    ) -> Path:
        """Save a trained model to disk."""

        if not isinstance(model, BaseModel):
            raise ModelPersistenceError(
                "model must be an instance of BaseModel."
            )

        if not model.is_trained:
            raise ModelPersistenceError(
                "Cannot save an untrained model."
            )

        if not isinstance(file_path, (str, Path)) or not str(file_path).strip():
            raise ModelPersistenceError(
                "file_path must be a valid path."
            )

        path = Path(file_path)

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, path)
            return path

        except Exception as exc:
            raise ModelPersistenceError(
                f"Failed to save model to '{path}'."
            ) from exc

    @staticmethod
    def load_model(file_path: str | Path) -> BaseModel:
        """Load a trained model from disk."""

        if not isinstance(file_path, (str, Path)) or not str(file_path).strip():
            raise ModelPersistenceError(
                "file_path must be a valid path."
            )

        path = Path(file_path)

        if not path.is_file():
            raise ModelPersistenceError(
                f"Model file does not exist: '{path}'."
            )

        try:
            model = joblib.load(path)

            if not isinstance(model, BaseModel):
                raise ModelPersistenceError(
                    "The loaded artifact is not a valid BaseModel."
                )

            if not model.is_trained:
                raise ModelPersistenceError(
                    "The loaded model is not trained."
                )

            return model

        except ModelPersistenceError:
            raise

        except Exception as exc:
            raise ModelPersistenceError(
                f"Failed to load model from '{path}'."
            ) from exc

    @staticmethod
    def save_preprocessor(
        pipeline: ColumnTransformer,
        file_path: str | Path,
    ) -> Path:
        """Save a fitted preprocessing pipeline to disk."""

        if not isinstance(pipeline, ColumnTransformer):
            raise ModelPersistenceError(
                "pipeline must be a ColumnTransformer."
            )

        if not isinstance(file_path, (str, Path)) or not str(file_path).strip():
            raise ModelPersistenceError(
                "file_path must be a valid path."
            )

        try:
            check_is_fitted(pipeline)
        except Exception as exc:
            raise ModelPersistenceError(
                "Cannot save an unfitted preprocessing pipeline."
            ) from exc

        path = Path(file_path)

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, path)
            return path

        except Exception as exc:
            raise ModelPersistenceError(
                f"Failed to save preprocessing pipeline to '{path}'."
            ) from exc

    @staticmethod
    def load_preprocessor(
        file_path: str | Path,
    ) -> ColumnTransformer:
        """Load a fitted preprocessing pipeline from disk."""

        if not isinstance(file_path, (str, Path)) or not str(file_path).strip():
            raise ModelPersistenceError(
                "file_path must be a valid path."
            )

        path = Path(file_path)

        if not path.is_file():
            raise ModelPersistenceError(
                f"Preprocessing pipeline file does not exist: '{path}'."
            )

        try:
            pipeline = joblib.load(path)

            if not isinstance(pipeline, ColumnTransformer):
                raise ModelPersistenceError(
                    "The loaded artifact is not a valid ColumnTransformer."
                )

            check_is_fitted(pipeline)

            return pipeline

        except ModelPersistenceError:
            raise

        except Exception as exc:
            raise ModelPersistenceError(
                f"Failed to load preprocessing pipeline from '{path}'."
            ) from exc
