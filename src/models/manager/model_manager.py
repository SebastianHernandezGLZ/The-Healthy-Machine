
"""Manager for coordinating machine learning model operations."""

import pandas as pd

from src.models.base.base_model import BaseModel
from src.models.factory.model_factory import (
    ModelFactory,
    ModelCreationError,
)


class ModelManagerError(RuntimeError):
    """Raised when a model management operation fails."""


class ModelManager:
    """Coordinate model creation, training, prediction, and switching."""

    def __init__(
        self,
        model_type: str,
        **model_kwargs,
    ) -> None:
        """Initialize the manager with an active model."""

        try:
            self._active_model = ModelFactory.create_model(
                model_type,
                **model_kwargs,
            )

        except ModelCreationError as exc:
            raise ModelManagerError(
                "Failed to initialize the active model."
            ) from exc

    @property   # Es un decorador que permite acceder a un método de una clase como si fuera un atributo normal (sin escribir paréntesis ()), ejecutando código por debajo cada vez que lees ese valor.
    def active_model(self) -> BaseModel:
        """Return the currently active model."""
        return self._active_model

    def get_active_model_name(self) -> str:
        """Return the name of the active model."""
        return self._active_model.get_model_name()

    def is_model_trained(self) -> bool:
        """Check whether the active model has been trained."""
        return self._active_model.get_training_status()

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        """Train the active model."""

        try:
            self._active_model.train(X_train, y_train)

        except Exception as exc:
            raise ModelManagerError(
                f"Failed to train the active model: "
                f"{self.get_active_model_name()}."
            ) from exc

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate predictions using the active model."""

        if not self.is_model_trained():
            raise ModelManagerError(
                "The active model must be trained before prediction."
            )

        try:
            return self._active_model.predict(X)

        except Exception as exc:
            raise ModelManagerError(
                "Failed to generate predictions with the active model."
            ) from exc

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate class probabilities using the active model."""

        if not self.is_model_trained():
            raise ModelManagerError(
                "The active model must be trained before prediction."
            )

        try:
            return self._active_model.predict_proba(X)

        except Exception as exc:
            raise ModelManagerError(
                "Failed to generate probabilities with the active model."
            ) from exc

    def switch_model(
        self,
        model_type: str,
        **model_kwargs,
    ) -> None:
        """Replace the active model with a new model instance."""

        try:
            new_model = ModelFactory.create_model(
                model_type,
                **model_kwargs,
            )

        except ModelCreationError as exc:
            raise ModelManagerError(
                f"Failed to switch to model type: '{model_type}'."
            ) from exc

        self._active_model = new_model
