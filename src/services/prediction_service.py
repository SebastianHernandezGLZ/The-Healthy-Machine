
"""Prediction service for the predictive maintenance application."""

import pandas as pd

from src.inference.model_router import ModelRouter, ModelRouterError


class PredictionServiceError(ValueError):
    """Raised when a prediction service operation fails."""


class PredictionService:
    """Coordinate prediction requests using the model router."""

    def __init__(self, model_router: ModelRouter) -> None:
        self.model_router = model_router

    def get_available_models(self) -> list[str]:
        """Return the models available for inference."""

        try:
            return self.model_router.get_available_models()

        except ModelRouterError as error:
            raise PredictionServiceError(
                f"Could not retrieve available models: {error}"
            ) from error

    def predict(
        self,
        X: pd.DataFrame,
        model_name: str,
    ) -> dict:
        """Generate a machine failure prediction."""

        if not isinstance(X, pd.DataFrame):
            raise PredictionServiceError(
                "Input must be a pandas DataFrame."
            )

        if len(X) != 1:
            raise PredictionServiceError(
                "Prediction service expects exactly one machine."
            )

        try:
            predictions = self.model_router.predict(
                X=X,
                model_name=model_name,
            )

            probabilities = self.model_router.predict_proba(
                X=X,
                model_name=model_name,
            )

            prediction = int(predictions.iloc[0])
            failure_probability = float(probabilities.iloc[0])

            if prediction not in (0, 1):
                raise PredictionServiceError(
                    "The model returned an invalid prediction."
                )

            if not 0.0 <= failure_probability <= 1.0:
                raise PredictionServiceError(
                    "The model returned an invalid probability."
                )

            return {
                "model_name": model_name,
                "prediction": prediction,
                "failure_probability": failure_probability,
                "status": (
                    "failure_detected"
                    if prediction == 1
                    else "no_failure_detected"
                ),
            }

        except PredictionServiceError:
            raise

        except ModelRouterError as error:
            raise PredictionServiceError(
                f"Prediction service failed: {error}"
            ) from error
