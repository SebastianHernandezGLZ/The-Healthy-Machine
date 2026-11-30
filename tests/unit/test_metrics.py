
"""Unit tests for classification metrics."""

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.evaluation.metrics import (
    ClassificationMetrics,
    EvaluationError,
)


@pytest.fixture
def y_true():
    """Create sample actual labels."""
    return pd.Series(
        [0, 0, 0, 1, 1, 1],
        index=[0, 1, 2, 3, 4, 5],
    )


@pytest.fixture
def y_pred():
    """Create sample predicted labels."""
    return pd.Series(
        [0, 0, 1, 1, 1, 0],
        index=[0, 1, 2, 3, 4, 5],
    )


@pytest.fixture
def y_prob():
    """Create sample positive-class probabilities."""
    return pd.Series(
        [0.1, 0.2, 0.7, 0.9, 0.8, 0.4],
        index=[0, 1, 2, 3, 4, 5],
    )


# --------------------------------------------------
# Basic calculation tests
# --------------------------------------------------

def test_calculate_metrics_returns_dictionary(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that metrics are returned as a dictionary."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    assert isinstance(result, dict)


def test_calculate_metrics_contains_expected_keys(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that all expected metrics are returned."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    expected_keys = {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "confusion_matrix",
        "classification_report",
    }

    assert set(result.keys()) == expected_keys


def test_accuracy_is_calculated_correctly(
    y_true,
    y_pred,
    y_prob,
):
    """Verify the accuracy calculation."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    expected = accuracy_score(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(expected)


def test_precision_is_calculated_correctly(
    y_true,
    y_pred,
    y_prob,
):
    """Verify the positive-class precision calculation."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    expected = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    assert result["precision"] == pytest.approx(expected)


def test_recall_is_calculated_correctly(
    y_true,
    y_pred,
    y_prob,
):
    """Verify the positive-class recall calculation."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    expected = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    assert result["recall"] == pytest.approx(expected)


def test_f1_score_is_calculated_correctly(
    y_true,
    y_pred,
    y_prob,
):
    """Verify the F1-score calculation."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    expected = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0,
    )

    assert result["f1_score"] == pytest.approx(expected)


def test_roc_auc_is_calculated_correctly(
    y_true,
    y_pred,
    y_prob,
):
    """Verify the ROC-AUC calculation."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    expected = roc_auc_score(y_true, y_prob)

    assert result["roc_auc"] == pytest.approx(expected)


# --------------------------------------------------
# Confusion matrix tests
# --------------------------------------------------

def test_confusion_matrix_shape(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that the confusion matrix has the expected shape."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    assert result["confusion_matrix"].shape == (2, 2)


def test_confusion_matrix_values(
    y_true,
    y_pred,
    y_prob,
):
    """Verify the confusion matrix values."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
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


def test_confusion_matrix_is_numpy_array(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that the confusion matrix is a NumPy array."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    assert isinstance(result["confusion_matrix"], np.ndarray)


# --------------------------------------------------
# Classification report tests
# --------------------------------------------------

def test_classification_report_is_dictionary(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that the classification report is a dictionary."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    assert isinstance(result["classification_report"], dict)


def test_classification_report_contains_both_classes(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that the report includes both target classes."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    report = result["classification_report"]

    assert "No Failure" in report
    assert "Failure" in report
    assert "accuracy" in report
    assert "macro avg" in report
    assert "weighted avg" in report


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_input",
    [
        [0, 0, 0, 1, 1, 1],
        np.array([0, 0, 0, 1, 1, 1]),
        None,
        "invalid",
    ],
)
def test_rejects_non_series_inputs(
    invalid_input,
    y_true,
    y_pred,
    y_prob,
):
    """Verify that all inputs must be pandas Series."""
    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            invalid_input,
            y_pred,
            y_prob,
        )


def test_rejects_empty_y_true(y_pred, y_prob):
    """Verify that an empty actual target is rejected."""
    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            pd.Series(dtype=int),
            y_pred,
            y_prob,
        )


def test_rejects_empty_y_pred(y_true, y_prob):
    """Verify that an empty prediction series is rejected."""
    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            pd.Series(dtype=int),
            y_prob,
        )


def test_rejects_empty_y_prob(y_true, y_pred):
    """Verify that an empty probability series is rejected."""
    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            y_pred,
            pd.Series(dtype=float),
        )


def test_rejects_different_lengths(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that input lengths must match."""
    invalid_prob = y_prob.iloc[:-1]

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            y_pred,
            invalid_prob,
        )


def test_rejects_mismatched_indices(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that all input indices must match."""
    invalid_pred = y_pred.copy()
    invalid_pred.index = [10, 11, 12, 13, 14, 15]

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            invalid_pred,
            y_prob,
        )


@pytest.mark.parametrize(
    "invalid_values",
    [
        [0, 0, 0, 1, 1, np.nan],
        [0, 0, 0, 1, 1, None],
    ],
)
def test_rejects_missing_values(
    invalid_values,
    y_pred,
    y_prob,
):
    """Verify that missing values are rejected."""
    invalid_true = pd.Series(
        invalid_values,
        index=y_pred.index,
    )

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            invalid_true,
            y_pred,
            y_prob,
        )


def test_rejects_single_class_in_actual_target(
    y_pred,
    y_prob,
):
    """Verify that the actual target must contain both classes."""
    invalid_true = pd.Series(
        [0, 0, 0, 0, 0, 0],
        index=y_pred.index,
    )

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            invalid_true,
            y_pred,
            y_prob,
        )


def test_rejects_invalid_predicted_classes(
    y_true,
    y_prob,
):
    """Verify that predictions must contain only binary values."""
    invalid_pred = pd.Series(
        [0, 0, 2, 1, 1, 0],
        index=y_true.index,
    )

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            invalid_pred,
            y_prob,
        )


# --------------------------------------------------
# Probability validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [-0.1, 0.2, 0.3, 0.8, 0.9, 0.4],
        [0.1, 0.2, 1.2, 0.8, 0.9, 0.4],
        [0.1, 0.2, np.nan, 0.8, 0.9, 0.4],
        [0.1, 0.2, np.inf, 0.8, 0.9, 0.4],
    ],
)
def test_rejects_invalid_probabilities(
    invalid_probabilities,
    y_true,
    y_pred,
):
    """Verify that invalid probability values are rejected."""
    invalid_prob = pd.Series(
        invalid_probabilities,
        index=y_true.index,
    )

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            y_pred,
            invalid_prob,
        )


def test_rejects_non_numeric_probabilities(
    y_true,
    y_pred,
):
    """Verify that non-numeric probabilities are rejected."""
    invalid_prob = pd.Series(
        ["low", "medium", "high", "high", "medium", "low"],
        index=y_true.index,
    )

    with pytest.raises(EvaluationError):
        ClassificationMetrics.calculate_metrics(
            y_true,
            y_pred,
            invalid_prob,
        )


# --------------------------------------------------
# Metric range tests
# --------------------------------------------------

def test_metrics_are_between_zero_and_one(
    y_true,
    y_pred,
    y_prob,
):
    """Verify that classification metrics are within valid ranges."""
    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    for metric_name in metric_names:
        assert 0 <= result[metric_name] <= 1


# --------------------------------------------------
# Perfect prediction tests
# --------------------------------------------------

def test_metrics_with_perfect_predictions():
    """Verify metrics when all predictions are correct."""
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = pd.Series([0, 0, 1, 1])
    y_prob = pd.Series([0.1, 0.2, 0.8, 0.9])

    result = ClassificationMetrics.calculate_metrics(
        y_true,
        y_pred,
        y_prob,
    )

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["roc_auc"] == 1.0
