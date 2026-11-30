
"""Train and compare all registered machine learning models."""

import pandas as pd

from src.training.trainer import ModelTrainer, TrainingError
from src.evaluation.model_comparator import ModelComparator


DEFAULT_MODELS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]


class TrainAllError(ValueError):
    """Raised when the multi-model training process fails."""


class ModelTrainingPipeline:
    """Coordinate training and evaluation of multiple models."""

    @staticmethod
    def train_all_models(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_names: list[str] | None = None,
        sort_by: str = "f1_score",
    ) -> dict:
        """Train, evaluate, and compare multiple models."""

        # Validate input types.
        if not isinstance(X_train, pd.DataFrame):
            raise TrainAllError(
                "X_train must be a pandas DataFrame."
            )

        if not isinstance(y_train, pd.Series):
            raise TrainAllError(
                "y_train must be a pandas Series."
            )

        if not isinstance(X_test, pd.DataFrame):
            raise TrainAllError(
                "X_test must be a pandas DataFrame."
            )

        if not isinstance(y_test, pd.Series):
            raise TrainAllError(
                "y_test must be a pandas Series."
            )

        # Validate that datasets are not empty.
        if any(
            data.empty
            for data in (X_train, y_train, X_test, y_test)
        ):
            raise TrainAllError(
                "Training and testing data cannot be empty."
            )

        # Validate training dimensions and indices.
        if len(X_train) != len(y_train):
            raise TrainAllError(
                "X_train and y_train must have the same number of rows."
            )

        if not X_train.index.equals(y_train.index):
            raise TrainAllError(
                "X_train and y_train must have matching indices."
            )

        # Validate testing dimensions and indices.
        if len(X_test) != len(y_test):
            raise TrainAllError(
                "X_test and y_test must have the same number of rows."
            )

        if not X_test.index.equals(y_test.index):
            raise TrainAllError(
                "X_test and y_test must have matching indices."
            )

        # Use all registered models by default.
        if model_names is None:
            model_names = DEFAULT_MODELS.copy()

        if not isinstance(model_names, list) or not model_names:
            raise TrainAllError(
                "model_names must be a non-empty list."
            )

        if not all(
            isinstance(name, str) and name.strip()
            for name in model_names
        ):
            raise TrainAllError(
                "All model names must be non-empty strings."
            )

        if len(model_names) != len(set(model_names)):
            raise TrainAllError(
                "Model names must be unique."
            )

        trained_models = []

        try:
            # Train every requested model.
            for model_name in model_names:
                trained_model = ModelTrainer.train_model(
                    model_name=model_name,
                    X_train=X_train,
                    y_train=y_train,
                )

                trained_models.append(trained_model)

            # Evaluate and compare all trained models.
            comparison = ModelComparator.compare_models(
                models=trained_models,
                X_test=X_test,
                y_test=y_test,
                sort_by=sort_by,
            )

            # Retrieve the actual model with the highest ranking.
            best_model_name = comparison.iloc[0]["model_name"]

            best_model = next(
                model
                for model in trained_models
                if model.get_model_name() == best_model_name
            )

            return {
                "models": trained_models,
                "comparison": comparison,
                "best_model": best_model,
            }

        except TrainingError as exc:
            raise TrainAllError(
                "The multi-model training process failed."
            ) from exc
