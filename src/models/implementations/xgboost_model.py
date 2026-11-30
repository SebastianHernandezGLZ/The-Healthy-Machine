
"""XGBoost model implementation."""

import re

import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from src.models.base.base_model import BaseModel


class ModelTrainingError(ValueError):
    """Raised when model training fails."""


class ModelPredictionError(ValueError):
    """Raised when model prediction fails."""


class XGBoostModel(BaseModel):
    """Implement an XGBoost classifier."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        scale_pos_weight: float = 1.0,
    ) -> None:
        super().__init__("XGBoost")

        if (
            not isinstance(n_estimators, int)
            or isinstance(n_estimators, bool)
            or n_estimators <= 0
        ):
            raise ValueError("n_estimators must be a positive integer.")

        if (
            not isinstance(max_depth, int)
            or isinstance(max_depth, bool)
            or max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer.")

        if (
            not isinstance(learning_rate, (int, float))
            or isinstance(learning_rate, bool)
            or not np.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a positive number.")

        if (
            not isinstance(subsample, (int, float))
            or isinstance(subsample, bool)
            or not np.isfinite(subsample)
            or not 0 < subsample <= 1
        ):
            raise ValueError("subsample must be between 0 and 1.")

        if (
            not isinstance(colsample_bytree, (int, float))
            or isinstance(colsample_bytree, bool)
            or not np.isfinite(colsample_bytree)
            or not 0 < colsample_bytree <= 1
        ):
            raise ValueError(
                "colsample_bytree must be between 0 and 1."
            )

        if (
            not isinstance(reg_lambda, (int, float))
            or isinstance(reg_lambda, bool)
            or not np.isfinite(reg_lambda)
            or reg_lambda < 0
        ):
            raise ValueError("reg_lambda must be a non-negative number.")

        if (
            not isinstance(scale_pos_weight, (int, float))
            or isinstance(scale_pos_weight, bool)
            or not np.isfinite(scale_pos_weight)
            or scale_pos_weight <= 0
        ):
            raise ValueError(
                "scale_pos_weight must be a positive number."
            )

        if (
            random_state is not None
            and (
                not isinstance(random_state, int)
                or isinstance(random_state, bool)
            )
        ):
            raise ValueError("random_state must be an integer or None.")

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.scale_pos_weight = scale_pos_weight

        self._original_feature_names = None
        self._xgboost_feature_names = None

        self.model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            scale_pos_weight=self.scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
        )

    @staticmethod
    def _validate_features(X: pd.DataFrame) -> None:
        """Validate feature data before training or prediction."""

        if not isinstance(X, pd.DataFrame):
            raise ValueError("X must be a pandas DataFrame.")

        if X.empty:
            raise ValueError("X cannot be empty.")

        if X.isnull().any().any():
            raise ValueError("X cannot contain missing values.")

        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in X.dtypes
        ):
            raise ValueError("All features must be numeric.")

        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("X must contain only finite values.")

        if not all(isinstance(column, str) for column in X.columns):
            raise ValueError("All feature names must be strings.")

        if not X.columns.is_unique:
            raise ValueError("Feature names must be unique.")

    @staticmethod
    def _sanitize_feature_names(
        feature_names: list[str],
    ) -> list[str]:
        """Generate XGBoost-compatible feature names."""

        sanitized_names = []

        for index, name in enumerate(feature_names):
            sanitized = re.sub(r"[^a-zA-Z0-9_]", "_", name)

            if not sanitized or sanitized[0].isdigit():
                sanitized = f"feature_{sanitized}"

            sanitized_names.append(f"{sanitized}_{index}")

        return sanitized_names

    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Prepare features using the names established during training."""

        if self._original_feature_names is None:
            raise ValueError("Feature names have not been initialized.")

        if list(X.columns) != self._original_feature_names:
            raise ValueError(
                "Input features must have the same columns and order "
                "used during training."
            )

        return pd.DataFrame(
            X.to_numpy(),
            columns=self._xgboost_feature_names,
            index=X.index,
        )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        """Train the XGBoost classifier."""

        self.is_trained = False
        self._original_feature_names = None
        self._xgboost_feature_names = None

        try:
            self._validate_features(X_train)

            if not isinstance(y_train, pd.Series):
                raise ValueError("y_train must be a pandas Series.")

            if y_train.empty:
                raise ValueError("y_train cannot be empty.")

            if len(X_train) != len(y_train):
                raise ValueError(
                    "X_train and y_train must have the same number of rows."
                )

            if not X_train.index.equals(y_train.index):
                raise ValueError(
                    "X_train and y_train must have matching indices."
                )

            if y_train.isnull().any():
                raise ValueError("y_train cannot contain missing values.")

            if y_train.nunique() < 2:
                raise ValueError(
                    "y_train must contain at least two classes."
                )

            if set(y_train.unique()) != {0, 1}:
                raise ValueError(
                    "y_train must contain binary values 0 and 1."
                )

            self._original_feature_names = list(X_train.columns)

            self._xgboost_feature_names = (
                self._sanitize_feature_names(
                    self._original_feature_names
                )
            )

            X_train_prepared = pd.DataFrame(
                X_train.to_numpy(),
                columns=self._xgboost_feature_names,
                index=X_train.index,
            )

            self.model.fit(X_train_prepared, y_train)

            self.is_trained = True

        except (ValueError, TypeError) as exc:
            raise ModelTrainingError(
                f"Failed to train {self.model_name}: {exc}"
            ) from exc

        except Exception as exc:
            raise ModelTrainingError(
                f"Unexpected error while training {self.model_name}."
            ) from exc

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Generate class predictions."""

        if not self.is_trained:
            raise ModelPredictionError(
                f"{self.model_name} has not been trained."
            )

        try:
            self._validate_features(X)
            X_prepared = self._prepare_features(X)

            predictions = self.model.predict(X_prepared)

            return pd.Series(
                predictions,
                index=X.index,
                name="prediction",
            )

        except Exception as exc:
            raise ModelPredictionError(
                f"Failed to generate predictions with {self.model_name}."
            ) from exc

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate class probability predictions."""

        if not self.is_trained:
            raise ModelPredictionError(
                f"{self.model_name} has not been trained."
            )

        try:
            self._validate_features(X)
            X_prepared = self._prepare_features(X)

            probabilities = self.model.predict_proba(X_prepared)

            return pd.DataFrame(
                probabilities,
                index=X.index,
                columns=self.model.classes_,
            )

        except Exception as exc:
            raise ModelPredictionError(
                f"Failed to generate probabilities with {self.model_name}."
            ) from exc
