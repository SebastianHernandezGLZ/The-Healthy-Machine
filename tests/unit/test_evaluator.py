
"""Unit tests for the model evaluator."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import EvaluationError
from src.models.base.base_model import BaseModel


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

class DummyModel(BaseModel):
    """Dummy model for evaluator testing."""

    def __init__(self):
        super().__init__("Dummy Model")

    def train(self, X_train, y_train):
        self.is_trained = True

    def predict(self, X):
        return pd.Series(
            [0, 0, 1, 1, 1, 0],
            index=X.index,
            name="prediction",
        )

    def predict_proba(self, X):
        return pd.DataFrame(
            {
                0: [0.9, 0.8, 0.3, 0.1, 0.2, 0.6],
                1: [0.1, 0.2, 0.7, 0.9, 0.8, 0.4],
            },
            index=X.index,
        )


@pytest.fixture
def sample_features():
    """Create sample evaluation features."""
    return pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feature_2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
        index=[0, 1, 2, 3, 4, 5],
    )


@pytest.fixture
def sample_target():
    """Create sample actual target values."""
    return pd.Series(
        [0, 0, 0, 1, 1, 1],
        index=[0, 1, 2, 3, 4, 5],
        name="target",
    )


@pytest.fixture
def trained_model():
    """Create a trained dummy model."""
    model = DummyModel()
    model.is_trained = True
    return model


@pytest.fixture
def untrained_model():
    """Create an untrained dummy model."""
    return DummyModel()


# --------------------------------------------------
# Successful evaluation tests
# --------------------------------------------------

def test_evaluate_model_returns_dictionary(
    trained_model,
    sample_features,
    sample_target,
):
    """Verify that evaluation returns a dictionary."""
    result = ModelEvaluator.evaluate_model(
        trained_model,
        sample_features,
        sample_target,
    )

    assert isinstance(result, dict)


def test_evaluate_model_returns_model_name(
    trained_model,
    sample_features,
    sample_target,
):
    """Verify that the evaluated model name is included."""
    result = ModelEvaluator.evaluate_model(
        trained_model,
        sample_features,
        sample_target,
    )

    assert result["model_name"] == "Dummy Model"


def test_evaluate_model_returns_all_metrics(
    trained_model,
    sample_features,
    sample_target,
):
    """Verify that all classification metrics are returned."""
    result = ModelEvaluator.evaluate_model(
        trained_model,
        sample_features,
        sample_target,
    )

    expected_keys = {
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "confusion_matrix",
        "classification_report",
    }

    assert set(result.keys()) == expected_keys


def test_evaluate_model_calculates_correct_metrics(
    trained_model,
    sample_features,
    sample_target,
):
    """Verify that evaluation calculates the expected metrics."""
    result = ModelEvaluator.evaluate_model(
        trained_model,
        sample_features,
        sample_target,
    )

    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1_score"] == pytest.approx(2 / 3)


def test_evaluate_model_returns_confusion_matrix(
    trained_model,
    sample_features,
    sample_target,
):
    """Verify that evaluation returns a confusion matrix."""
    result = ModelEvaluator.evaluate_model(
        trained_model,
        sample_features,
        sample_target,
    )

    expected = np.array(
        [
            [2, 1],
            [1, 2],
        ]
    )

    np.testing.assert_array_equal(
        result["confusion_matrix"],
        expected,
    )


def test_evaluate_model_returns_classification_report(
    trained_model,
    sample_features,
    sample_target,
):
    """Verify that evaluation returns a classification report."""
    result = ModelEvaluator.evaluate_model(
        trained_model,
        sample_features,
        sample_target,
    )

    report = result["classification_report"]

    assert isinstance(report, dict)
    assert "No Failure" in report
    assert "Failure" in report


# --------------------------------------------------
# Model validation tests
# --------------------------------------------------

def test_evaluate_model_rejects_non_base_model(
    sample_features,
    sample_target,
):
    """Verify that the evaluator requires a BaseModel instance."""
    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            object(),
            sample_features,
            sample_target,
        )


def test_evaluate_model_rejects_untrained_model(
    untrained_model,
    sample_features,
    sample_target,
):
    """Verify that untrained models cannot be evaluated."""
    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            untrained_model,
            sample_features,
            sample_target,
        )


# --------------------------------------------------
# Feature validation tests
# --------------------------------------------------

def test_evaluate_model_rejects_non_dataframe_features(
    trained_model,
    sample_target,
):
    """Verify that X_test must be a DataFrame."""
    X_test = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0],
            [6.0, 60.0],
        ]
    )

    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            trained_model,
            X_test,
            sample_target,
        )


def test_evaluate_model_rejects_non_series_target(
    trained_model,
    sample_features,
):
    """Verify that y_test must be a Series."""
    y_test = np.array([0, 0, 0, 1, 1, 1])

    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            trained_model,
            sample_features,
            y_test,
        )


def test_evaluate_model_rejects_empty_features(
    trained_model,
    sample_target,
):
    """Verify that empty features are rejected."""
    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            trained_model,
            pd.DataFrame(),
            sample_target,
        )


def test_evaluate_model_rejects_empty_target(
    trained_model,
    sample_features,
):
    """Verify that an empty target is rejected."""
    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            trained_model,
            sample_features,
            pd.Series(dtype=int),
        )


def test_evaluate_model_rejects_different_lengths(
    trained_model,
    sample_features,
):
    """Verify that feature and target lengths must match."""
    y_test = pd.Series([0, 0, 0])

    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            trained_model,
            sample_features,
            y_test,
        )


def test_evaluate_model_rejects_mismatched_indices(
    trained_model,
    sample_features,
):
    """Verify that feature and target indices must match."""
    y_test = pd.Series(
        [0, 0, 0, 1, 1, 1],
        index=[10, 11, 12, 13, 14, 15],
    )

    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            trained_model,
            sample_features,
            y_test,
        )


# --------------------------------------------------
# Prediction output validation tests
# --------------------------------------------------

class InvalidProbabilityModel(DummyModel):
    """Model that returns invalid probability output."""

    def predict_proba(self, X):
        return pd.DataFrame(
            {
                0: [0.5] * len(X),
            },
            index=X.index,
        )


class InvalidProbabilityTypeModel(DummyModel):
    """Model that returns probabilities in an invalid format."""

    def predict_proba(self, X):
        return np.array(
            [[0.5, 0.5]] * len(X)
        )


def test_evaluate_model_rejects_missing_positive_class(
    sample_features,
    sample_target,
):
    """Verify that positive-class probabilities are required."""
    model = InvalidProbabilityModel()
    model.is_trained = True

    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            model,
            sample_features,
            sample_target,
        )


def test_evaluate_model_rejects_invalid_probability_type(
    sample_features,
    sample_target,
):
    """Verify that probabilities must be returned as a DataFrame."""
    model = InvalidProbabilityTypeModel()
    model.is_trained = True

    with pytest.raises(EvaluationError):
        ModelEvaluator.evaluate_model(
            model,
            sample_features,
            sample_target,
        )
