
"""Unit tests for ThresholdOptimizer."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.threshold_optimizer import ThresholdOptimizer
from src.evaluation.metrics import EvaluationError


@pytest.fixture
def classification_data():
    y_true = pd.Series(
        [0, 0, 0, 0, 1, 1, 1, 1]
    )

    y_prob = pd.Series(
        [0.10, 0.20, 0.40, 0.60, 0.45, 0.65, 0.80, 0.90]
    )

    return y_true, y_prob


def test_optimize_threshold_returns_expected_keys(
    classification_data,
):
    y_true, y_prob = classification_data

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
    )

    assert set(result.keys()) == {
        "metric",
        "best_threshold",
        "best_score",
        "results",
    }


def test_optimize_threshold_returns_valid_threshold(
    classification_data,
):
    y_true, y_prob = classification_data

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
    )

    assert 0 <= result["best_threshold"] <= 1


def test_optimize_threshold_returns_valid_score(
    classification_data,
):
    y_true, y_prob = classification_data

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
    )

    assert 0 <= result["best_score"] <= 1


def test_optimize_threshold_returns_results_dataframe(
    classification_data,
):
    y_true, y_prob = classification_data

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
    )

    assert isinstance(result["results"], pd.DataFrame)
    assert list(result["results"].columns) == [
        "threshold",
        "score",
    ]


def test_optimize_threshold_uses_default_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
    )

    assert len(result["results"]) == 91
    assert result["results"]["threshold"].iloc[0] == pytest.approx(0.05)
    assert result["results"]["threshold"].iloc[-1] == pytest.approx(0.95)


@pytest.mark.parametrize(
    "metric",
    ["f1_score", "precision", "recall"],
)
def test_optimize_threshold_supports_metrics(
    classification_data,
    metric,
):
    y_true, y_prob = classification_data

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
        metric=metric,
    )

    assert result["metric"] == metric


def test_optimize_threshold_uses_custom_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    thresholds = np.array([0.3, 0.5, 0.7])

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
        thresholds=thresholds,
    )

    assert result["results"]["threshold"].tolist() == [
        0.3,
        0.5,
        0.7,
    ]


def test_optimize_threshold_selects_best_f1_score():
    y_true = pd.Series([0, 0, 1, 1])

    y_prob = pd.Series([0.1, 0.4, 0.6, 0.9])

    thresholds = np.array([0.3, 0.5, 0.7])

    result = ThresholdOptimizer.optimize_threshold(
        y_true,
        y_prob,
        metric="f1_score",
        thresholds=thresholds,
    )

    assert result["best_threshold"] == 0.5
    assert result["best_score"] == pytest.approx(1.0)


def test_optimize_threshold_rejects_invalid_y_true_type():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            [0, 1],
            pd.Series([0.2, 0.8]),
        )


def test_optimize_threshold_rejects_invalid_y_prob_type():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1]),
            [0.2, 0.8],
        )


def test_optimize_threshold_rejects_empty_data():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series(dtype=int),
            pd.Series(dtype=float),
        )


def test_optimize_threshold_rejects_different_lengths():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1]),
            pd.Series([0.2]),
        )


def test_optimize_threshold_rejects_mismatched_indices():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1], index=[0, 1]),
            pd.Series([0.2, 0.8], index=[1, 2]),
        )


def test_optimize_threshold_rejects_null_values():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1]),
            pd.Series([0.2, np.nan]),
        )


def test_optimize_threshold_rejects_invalid_target_values():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 2]),
            pd.Series([0.2, 0.8]),
        )


def test_optimize_threshold_rejects_single_target_class():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 0, 0]),
            pd.Series([0.1, 0.2, 0.3]),
        )


def test_optimize_threshold_rejects_non_numeric_probabilities():
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1]),
            pd.Series(["low", "high"]),
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.2, np.inf],
        [0.2, -np.inf],
    ],
)
def test_optimize_threshold_rejects_infinite_probabilities(
    probabilities,
):
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1]),
            pd.Series(probabilities),
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        [-0.1, 0.8],
        [0.2, 1.1],
    ],
)
def test_optimize_threshold_rejects_probabilities_out_of_range(
    probabilities,
):
    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            pd.Series([0, 1]),
            pd.Series(probabilities),
        )


def test_optimize_threshold_rejects_invalid_metric(
    classification_data,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            metric="accuracy",
        )


def test_optimize_threshold_rejects_non_array_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            thresholds=[0.3, 0.5],
        )


def test_optimize_threshold_rejects_empty_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            thresholds=np.array([]),
        )


def test_optimize_threshold_rejects_multidimensional_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            thresholds=np.array([[0.3, 0.5]]),
        )


@pytest.mark.parametrize(
    "thresholds",
    [
        np.array([-0.1, 0.5]),
        np.array([0.5, 1.1]),
    ],
)
def test_optimize_threshold_rejects_thresholds_out_of_range(
    classification_data,
    thresholds,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            thresholds=thresholds,
        )


def test_optimize_threshold_rejects_non_finite_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            thresholds=np.array([0.3, np.nan]),
        )


def test_optimize_threshold_rejects_duplicate_thresholds(
    classification_data,
):
    y_true, y_prob = classification_data

    with pytest.raises(EvaluationError):
        ThresholdOptimizer.optimize_threshold(
            y_true,
            y_prob,
            thresholds=np.array([0.3, 0.3]),
        )
