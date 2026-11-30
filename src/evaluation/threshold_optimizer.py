
"""Classification threshold optimization component."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

from src.evaluation.metrics import EvaluationError


class ThresholdOptimizer:
    """Find an optimal classification threshold."""

    SUPPORTED_METRICS = {
        "f1_score": f1_score,
        "precision": precision_score,
        "recall": recall_score,
    }

    @staticmethod
    def optimize_threshold(
        y_true: pd.Series,
        y_prob: pd.Series,
        metric: str = "f1_score",
        thresholds: np.ndarray | None = None,
    ) -> dict:
        """Find the threshold that maximizes the selected metric."""

        if not isinstance(y_true, pd.Series):
            raise EvaluationError(
                "y_true must be a pandas Series."
            )

        if not isinstance(y_prob, pd.Series):
            raise EvaluationError(
                "y_prob must be a pandas Series."
            )

        if y_true.empty or y_prob.empty:
            raise EvaluationError(
                "Input data cannot be empty."
            )

        if len(y_true) != len(y_prob):
            raise EvaluationError(
                "y_true and y_prob must have the same length."
            )

        if not y_true.index.equals(y_prob.index):
            raise EvaluationError(
                "y_true and y_prob must have matching indices."
            )

        if y_true.isnull().any() or y_prob.isnull().any():
            raise EvaluationError(
                "Input data cannot contain null values."
            )

        if not set(y_true.unique()).issubset({0, 1}):
            raise EvaluationError(
                "y_true must contain binary values (0 and 1)."
            )

        if set(y_true.unique()) != {0, 1}:
            raise EvaluationError(
                "y_true must contain both classes."
            )

        try:
            probabilities = y_prob.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise EvaluationError(
                "y_prob must contain numeric values."
            ) from exc

        if not np.isfinite(probabilities).all():
            raise EvaluationError(
                "y_prob must contain finite values."
            )

        if np.any((probabilities < 0) | (probabilities > 1)):
            raise EvaluationError(
                "y_prob values must be between 0 and 1."
            )

        if not isinstance(metric, str) or metric not in (
            ThresholdOptimizer.SUPPORTED_METRICS
        ):
            raise EvaluationError(
                "Unsupported metric. Use f1_score, precision, or recall."
            )

        if thresholds is None:
            thresholds = np.linspace(0.05, 0.95, 91)

        if not isinstance(thresholds, np.ndarray):
            raise EvaluationError(
                "thresholds must be a NumPy array."
            )

        if thresholds.ndim != 1 or thresholds.size == 0:
            raise EvaluationError(
                "thresholds must be a non-empty one-dimensional array."
            )

        if not np.issubdtype(thresholds.dtype, np.number):
            raise EvaluationError(
                "thresholds must contain numeric values."
            )

        if not np.isfinite(thresholds).all():
            raise EvaluationError(
                "thresholds must contain finite values."
            )

        if np.any((thresholds < 0) | (thresholds > 1)):
            raise EvaluationError(
                "thresholds must be between 0 and 1."
            )

        if len(np.unique(thresholds)) != len(thresholds):
            raise EvaluationError(
                "thresholds cannot contain duplicate values."
            )

        metric_function = ThresholdOptimizer.SUPPORTED_METRICS[metric]

        best_threshold = None
        best_score = -1.0

        results = []

        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(int)

            score = metric_function(
                y_true,
                predictions,
                zero_division=0,
            )

            results.append({
                "threshold": float(threshold),
                "score": float(score),
            })

            if score > best_score:
                best_score = score
                best_threshold = float(threshold)

        return {
            "metric": metric,
            "best_threshold": best_threshold,
            "best_score": float(best_score),
            "results": pd.DataFrame(results),
        }
