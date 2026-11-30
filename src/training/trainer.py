
"""Model training component."""

import pandas as pd

from src.models.base.base_model import BaseModel
from src.models.manager.model_manager import (
    ModelManager,
    ModelManagerError,
)


class TrainingError(ValueError):
    """Raised when model training fails."""


class ModelTrainer:
    """Coordinate the training process of a machine learning model."""

    @staticmethod
    def train_model(
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> BaseModel:
        """Train a model and return the trained model instance."""

        if not isinstance(model_name, str) or not model_name.strip():
            raise TrainingError(
                "model_name must be a non-empty string."
            )

        if not isinstance(X_train, pd.DataFrame):
            raise TrainingError(
                "X_train must be a pandas DataFrame."
            )

        if not isinstance(y_train, pd.Series):
            raise TrainingError(
                "y_train must be a pandas Series."
            )

        if X_train.empty or y_train.empty:
            raise TrainingError(
                "Training data cannot be empty."
            )

        if len(X_train) != len(y_train):
            raise TrainingError(
                "X_train and y_train must have the same number of rows."
            )

        if not X_train.index.equals(y_train.index):
            raise TrainingError(
                "X_train and y_train must have matching indices."
            )

        try:
            manager = ModelManager(model_name)
            manager.train(X_train, y_train)

            if not manager.is_model_trained():
                raise TrainingError(
                    f"Model '{model_name}' was not trained successfully."
                )

            trained_model = manager.active_model

            if not isinstance(trained_model, BaseModel):
                raise TrainingError(
                    "The training process did not return a valid model."
                )

            return trained_model

        except TrainingError:
            raise

        except ModelManagerError as exc:
            raise TrainingError(
                f"Failed to train model '{model_name}'."
            ) from exc
