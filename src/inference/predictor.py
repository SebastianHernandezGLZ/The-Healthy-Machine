
"""Prediction utilities for trained predictive maintenance models."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base.base_model import BaseModel
from src.training.model_persistence import ModelPersistence
from src.preprocessing.preprocessing_pipeline import transform_with_pipeline


class PredictionError(ValueError):
    """Raised when prediction operations fail."""


class Predictor:
    """Load trained models and generate predictions."""

    def __init__(
        self,
        model_path: str | Path,
        preprocessor_path: str | Path,
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)

        self.model: BaseModel | None = None
        self.preprocessor = None

    def load(self) -> None:
        """Load the trained model and fitted preprocessor."""

        try:
            self.model = ModelPersistence.load_model(self.model_path)
            self.preprocessor = ModelPersistence.load_preprocessor(
                self.preprocessor_path
            )
        except Exception as error:
            raise PredictionError(
                f"Failed to load prediction components: {error}"
            ) from error

    def _validate_input(self, X: pd.DataFrame) -> None:
        """Validate prediction input."""

        if not isinstance(X, pd.DataFrame):
            raise PredictionError("Input must be a pandas DataFrame.")

        if X.empty:
            raise PredictionError("Input dataset cannot be empty.")

        if self.model is None or self.preprocessor is None:
            raise PredictionError(
                "Model and preprocessor must be loaded before prediction."
            )

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate binary predictions."""

        self._validate_input(X)

        try:
            X_processed = transform_with_pipeline(
                X,
                self.preprocessor,
            )

            predictions = self.model.predict(X_processed)

            return pd.Series(
                predictions,
                index=X.index,
                name="Machine failure prediction",
            )

        except Exception as error:
            raise PredictionError(
                f"Prediction failed: {error}"
            ) from error

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        """Generate failure probabilities."""

        self._validate_input(X)

        try:
            X_processed = transform_with_pipeline(
                X,
                self.preprocessor,
            )

            probabilities = self.model.predict_proba(X_processed)
            probabilities = np.asarray(probabilities)

            if probabilities.ndim != 2:
                raise PredictionError(
                    "Model probabilities must be a two-dimensional array."
                )

            classes = np.asarray(self.model.model.classes_)
            positive_class_indices = np.where(classes == 1)[0]

            if len(positive_class_indices) == 0:
                raise PredictionError(
                    "The model does not contain the positive class (1)."
                )

            positive_class_index = positive_class_indices[0]

            if probabilities.shape[1] != len(classes):
                raise PredictionError(
                    "Probability output does not match the model classes."
                )

            failure_probabilities = probabilities[:, positive_class_index]

            return pd.Series(
                failure_probabilities,
                index=X.index,
                name="Machine failure probability",
            )

        except PredictionError:
            raise

        except Exception as error:
            raise PredictionError(
                f"Probability prediction failed: {error}"
            ) from error
