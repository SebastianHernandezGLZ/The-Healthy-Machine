
"""Classification metrics for machine learning model evaluation."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


class EvaluationError(ValueError):
    """Raised when model evaluation fails."""


class ClassificationMetrics:
    """Calculate classification metrics for binary classification models."""

    @staticmethod
    def _validate_inputs(
        y_true: pd.Series,
        y_pred: pd.Series,
        y_prob: pd.Series,
    ) -> None:
        """Validate the inputs required for classification evaluation."""

        inputs = {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

        for name, values in inputs.items():
            if not isinstance(values, pd.Series):
                raise EvaluationError(
                    f"{name} must be a pandas Series."
                )

            if values.empty:
                raise EvaluationError(
                    f"{name} cannot be empty."
                )

            if values.isnull().any():
                raise EvaluationError(
                    f"{name} cannot contain missing values."
                )

        if not (
            len(y_true) == len(y_pred) == len(y_prob)
        ):
            raise EvaluationError(
                "All inputs must have the same number of elements."
            )

        if not (
            y_true.index.equals(y_pred.index)
            and y_true.index.equals(y_prob.index)
        ):
            raise EvaluationError(
                "All inputs must have matching indices."
            )

        if set(y_true.unique()) != {0, 1}:
            raise EvaluationError(
                "y_true must contain both binary classes: 0 and 1."
            )

        if not set(y_pred.unique()).issubset({0, 1}):
            raise EvaluationError(
                "y_pred must contain only binary values: 0 and 1."
            )

        try:
            probabilities = y_prob.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise EvaluationError(
                "y_prob must contain numeric values."
            ) from exc

        if not np.isfinite(probabilities).all():
            raise EvaluationError(
                "y_prob must contain only finite values."
            )

        if ((probabilities < 0) | (probabilities > 1)).any():
            raise EvaluationError(
                "y_prob must contain values between 0 and 1."
            )

    @classmethod
    def calculate_metrics(
        cls,
        y_true: pd.Series,
        y_pred: pd.Series,
        y_prob: pd.Series,
    ) -> dict:
        """Calculate binary classification metrics."""

        cls._validate_inputs(y_true, y_pred, y_prob)

        try:
            metrics = {
                "accuracy": accuracy_score(
                    y_true,
                    y_pred,
                ),
                "precision": precision_score(
                    y_true,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_true,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                ),
                "f1_score": f1_score(
                    y_true,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                ),
                "roc_auc": roc_auc_score(
                    y_true,
                    y_prob,
                ),
                "confusion_matrix": confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                ),
                "classification_report": classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                    target_names=[
                        "No Failure",
                        "Failure",
                    ],
                    output_dict=True,
                    zero_division=0,
                ),
            }

            return metrics

        except Exception as exc:
            raise EvaluationError(
                "Failed to calculate classification metrics."
            ) from exc
