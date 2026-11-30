
"""Model comparison component."""

import pandas as pd

from src.models.base.base_model import BaseModel
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import EvaluationError


class ModelComparator:
    """Compare multiple trained classification models."""

    @staticmethod
    def compare_models(
        models: list[BaseModel],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        sort_by: str = "f1_score",
        ascending: bool = False,
    ) -> pd.DataFrame:
        """Evaluate and compare multiple trained models."""

        if not isinstance(models, list) or not models:
            raise EvaluationError(
                "models must be a non-empty list."
            )

        if not all(isinstance(model, BaseModel) for model in models):
            raise EvaluationError(
                "All models must be instances of BaseModel."
            )

        if not isinstance(sort_by, str) or not sort_by.strip():
            raise EvaluationError(
                "sort_by must be a non-empty string."
            )

        if not isinstance(ascending, bool):
            raise EvaluationError(
                "ascending must be a boolean."
            )

        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]

        if sort_by not in metric_columns:
            raise EvaluationError(
                f"Invalid sorting metric: {sort_by}."
            )

        model_names = [
            model.get_model_name()
            for model in models
        ]

        if len(model_names) != len(set(model_names)):
            raise EvaluationError(
                "Model names must be unique."
            )

        results = []

        for model in models:
            evaluation = ModelEvaluator.evaluate_model(
                model=model,
                X_test=X_test,
                y_test=y_test,
            )

            results.append({
                "model_name": evaluation["model_name"],
                "accuracy": evaluation["accuracy"],
                "precision": evaluation["precision"],
                "recall": evaluation["recall"],
                "f1_score": evaluation["f1_score"],
                "roc_auc": evaluation["roc_auc"],
            })

        comparison = pd.DataFrame(results)

        comparison = comparison.sort_values(
            by=sort_by,
            ascending=ascending,
        ).reset_index(drop=True)

        return comparison
