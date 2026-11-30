
"""Random Forest implementation for predictive maintenance."""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

from src.models.base.base_model import BaseModel


class ModelTrainingError(ValueError):
    """Raised when model training cannot be completed."""


class ModelPredictionError(ValueError):
    """Raised when model predictions cannot be generated."""


class RandomForestModel(BaseModel):
    """Implement Random Forest using the BaseModel interface."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42,
        class_weight: str | None = "balanced",
        criterion: str = "gini",
    ) -> None:
        """Initialize the Random Forest model."""

        super().__init__("Random Forest")

        if not isinstance(n_estimators, int) or n_estimators <= 0:
            raise ValueError("n_estimators must be a positive integer.")

        if max_depth is not None and (
            not isinstance(max_depth, int) or max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer or None.")

        if not isinstance(min_samples_split, int) or min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer >= 2.")

        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer.")

        if criterion not in {"gini", "entropy", "log_loss"}:
            raise ValueError("Invalid Random Forest criterion.")

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            class_weight=class_weight,
            criterion=criterion,
            n_jobs=-1,
        )

    @staticmethod
    def _validate_features(X: pd.DataFrame) -> None:
        """Validate feature data before training or prediction."""

        if not isinstance(X, pd.DataFrame):
            raise ValueError("Features must be a pandas DataFrame.")

        if X.empty:
            raise ValueError("Features must not be empty.")

        if X.isnull().any().any():
            raise ValueError("Features must not contain missing values.")

        if not all(
            pd.api.types.is_numeric_dtype(X[column])
            for column in X.columns
        ):
            raise ValueError("All features must be numerical.")

        try:
            values = X.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Features must contain valid numbers.") from exc

        if not np.isfinite(values).all():
            raise ValueError("Features must not contain infinite values.")

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        """Train Random Forest using the provided training data."""

        try:
            self._validate_features(X_train)

            if not isinstance(y_train, pd.Series):
                raise ValueError("Target must be a pandas Series.")

            if y_train.empty:
                raise ValueError("Target must not be empty.")

            if len(X_train) != len(y_train):
                raise ValueError(
                    "Features and target must have the same number of rows."
                )

            if not X_train.index.equals(y_train.index):
                raise ValueError(
                    "Features and target must have matching indices."
                )

            if y_train.isnull().any():
                raise ValueError("Target must not contain missing values.")

            if y_train.nunique() < 2:
                raise ValueError(
                    "Target must contain at least two different classes."
                )

            self.model.fit(X_train, y_train)
            self.is_trained = True

        except (ValueError, TypeError) as exc:
            self.is_trained = False
            raise ModelTrainingError(
                f"Failed to train {self.model_name}."
            ) from exc

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate class predictions."""

        if not self.is_trained:
            raise ModelPredictionError(
                "Model must be trained before making predictions."
            )

        try:
            self._validate_features(X)

            predictions = self.model.predict(X)

            return pd.Series(
                predictions,
                index=X.index,
                name="prediction",
            )

        except (ValueError, TypeError, NotFittedError) as exc:
            raise ModelPredictionError(
                f"Failed to generate predictions with {self.model_name}."
            ) from exc

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate class probabilities."""

        if not self.is_trained:
            raise ModelPredictionError(
                "Model must be trained before predicting probabilities."
            )

        try:
            self._validate_features(X)

            probabilities = self.model.predict_proba(X)

            return pd.DataFrame(
                probabilities,
                columns=self.model.classes_,
                index=X.index,
            )

        except (ValueError, TypeError, NotFittedError) as exc:
            raise ModelPredictionError(
                f"Failed to generate probabilities with {self.model_name}."
            ) from exc
