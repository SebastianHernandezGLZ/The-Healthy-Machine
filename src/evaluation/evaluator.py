
"""Model evaluation component."""

import pandas as pd

from src.models.base.base_model import BaseModel
from src.evaluation.metrics import (
    ClassificationMetrics,
    EvaluationError,
)


class ModelEvaluator:
    """Evaluate trained machine learning models."""

    @staticmethod
    def evaluate_model(
        model: BaseModel,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict:
        """Evaluate a trained model using classification metrics."""

        if not isinstance(model, BaseModel):
            raise EvaluationError(
                "model must be an instance of BaseModel."
            )

        if not model.get_training_status():
            raise EvaluationError(
                "The model must be trained before evaluation."
            )

        if not isinstance(X_test, pd.DataFrame):
            raise EvaluationError(
                "X_test must be a pandas DataFrame."
            )

        if not isinstance(y_test, pd.Series):
            raise EvaluationError(
                "y_test must be a pandas Series."
            )

        if X_test.empty or y_test.empty:
            raise EvaluationError(
                "Test data cannot be empty."
            )

        if len(X_test) != len(y_test):
            raise EvaluationError(
                "X_test and y_test must have the same number of rows."
            )

        if not X_test.index.equals(y_test.index):
            raise EvaluationError(
                "X_test and y_test must have matching indices."
            )

        try:
            predictions = model.predict(X_test)

            probabilities = model.predict_proba(X_test)

            if not isinstance(probabilities, pd.DataFrame):
                raise EvaluationError(
                    "Model probabilities must be returned as a DataFrame."
                )

            if 1 not in probabilities.columns:
                raise EvaluationError(
                    "Model probabilities must contain the positive class (1)."
                )

            positive_probabilities = probabilities[1]

            metrics = ClassificationMetrics.calculate_metrics(
                y_true=y_test,
                y_pred=predictions,
                y_prob=positive_probabilities,
            )

            return {
                "model_name": model.get_model_name(),
                **metrics,
            }

        except EvaluationError:
            raise

        except Exception as exc:
            raise EvaluationError(
                f"Failed to evaluate model: {model.get_model_name()}."
            ) from exc
