
"""Model routing utilities for predictive maintenance inference."""

from pathlib import Path

import pandas as pd

from src.inference.predictor import Predictor, PredictionError


class ModelRouterError(ValueError):
    """Raised when model routing operations fail."""


class ModelRouter:
    """Select and execute predictions using registered trained models."""

    AVAILABLE_MODELS = (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    )

    def __init__(
        self,
        models_directory: str | Path,
        preprocessor_path: str | Path,
    ) -> None:
        self.models_directory = Path(models_directory)
        self.preprocessor_path = Path(preprocessor_path)

        self._predictors: dict[str, Predictor] = {}

    def get_available_models(self) -> list[str]:
        """Return model identifiers with saved model files."""

        return [
            model_name
            for model_name in self.AVAILABLE_MODELS
            if (
                self.models_directory
                / model_name
                / "model.joblib"
            ).is_file()
        ]

    def _validate_model_name(self, model_name: str) -> None:
        """Validate the requested model identifier."""

        if not isinstance(model_name, str):
            raise ModelRouterError(
                "Model name must be a string."
            )

        if model_name not in self.AVAILABLE_MODELS:
            raise ModelRouterError(
                f"Unknown model: '{model_name}'. "
                f"Available models: {list(self.AVAILABLE_MODELS)}"
            )

    def load_model(self, model_name: str) -> Predictor:
        """Load a saved model and its preprocessing pipeline."""

        self._validate_model_name(model_name)

        if model_name in self._predictors:
            return self._predictors[model_name]

        model_path = (
            self.models_directory
            / model_name
            / "model.joblib"
        )

        if not model_path.is_file():
            raise ModelRouterError(
                f"Saved model not found: {model_path}"
            )

        if not self.preprocessor_path.is_file():
            raise ModelRouterError(
                f"Preprocessor not found: {self.preprocessor_path}"
            )

        predictor = Predictor(
            model_path=model_path,
            preprocessor_path=self.preprocessor_path,
        )

        try:
            predictor.load()
        except PredictionError as error:
            raise ModelRouterError(
                f"Failed to load model '{model_name}': {error}"
            ) from error

        self._predictors[model_name] = predictor

        return predictor

    def predict(
        self,
        X: pd.DataFrame,
        model_name: str,
    ) -> pd.Series:
        """Generate predictions using the selected model."""

        predictor = self.load_model(model_name)

        try:
            return predictor.predict(X)
        except PredictionError as error:
            raise ModelRouterError(
                f"Prediction failed with '{model_name}': {error}"
            ) from error

    def predict_proba(
        self,
        X: pd.DataFrame,
        model_name: str,
    ) -> pd.Series:
        """Generate failure probabilities using the selected model."""

        predictor = self.load_model(model_name)

        try:
            return predictor.predict_proba(X)
        except PredictionError as error:
            raise ModelRouterError(
                f"Probability prediction failed with "
                f"'{model_name}': {error}"
            ) from error
