
"""Unit tests for DecisionTreeModel."""

import numpy as np
import pandas as pd
import pytest

from src.models.base.base_model import BaseModel
from src.models.implementations.decision_tree_model import (
    DecisionTreeModel,
    ModelTrainingError,
    ModelPredictionError,
)


@pytest.fixture
def sample_data():
    """Provide sample data for Decision Tree tests."""

    X = pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feature_2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        }
    )

    y = pd.Series([0, 0, 0, 1, 1, 1], index=X.index)

    return X, y


def test_decision_tree_inherits_from_base_model():
    model = DecisionTreeModel()

    assert isinstance(model, BaseModel)


def test_decision_tree_initializes_untrained():
    model = DecisionTreeModel()

    assert model.is_trained is False
    assert model.get_model_name() == "Decision Tree"


def test_decision_tree_uses_default_parameters():
    model = DecisionTreeModel()

    assert model.model.max_depth == 5
    assert model.model.min_samples_split == 2
    assert model.model.min_samples_leaf == 1
    assert model.model.criterion == "gini"
    assert model.model.class_weight == "balanced"


def test_decision_tree_accepts_custom_parameters():
    model = DecisionTreeModel(
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        criterion="entropy",
    )

    assert model.model.max_depth == 8
    assert model.model.min_samples_split == 4
    assert model.model.min_samples_leaf == 2
    assert model.model.criterion == "entropy"


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_depth": 0},
        {"max_depth": -1},
        {"min_samples_split": 1},
        {"min_samples_leaf": 0},
        {"criterion": "invalid"},
    ],
)
def test_decision_tree_rejects_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        DecisionTreeModel(**parameters)


def test_decision_tree_trains_successfully(sample_data):
    X, y = sample_data
    model = DecisionTreeModel()

    model.train(X, y)

    assert model.is_trained is True


def test_decision_tree_generates_predictions(sample_data):
    X, y = sample_data
    model = DecisionTreeModel()

    model.train(X, y)
    predictions = model.predict(X)

    assert isinstance(predictions, pd.Series)
    assert len(predictions) == len(X)
    assert predictions.index.equals(X.index)
    assert set(predictions.unique()).issubset({0, 1})


def test_decision_tree_generates_probabilities(sample_data):
    X, y = sample_data
    model = DecisionTreeModel()

    model.train(X, y)
    probabilities = model.predict_proba(X)

    assert isinstance(probabilities, pd.DataFrame)
    assert probabilities.shape == (len(X), 2)
    assert probabilities.index.equals(X.index)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_decision_tree_rejects_prediction_before_training(sample_data):
    X, _ = sample_data
    model = DecisionTreeModel()

    with pytest.raises(ModelPredictionError):
        model.predict(X)


def test_decision_tree_rejects_probabilities_before_training(sample_data):
    X, _ = sample_data
    model = DecisionTreeModel()

    with pytest.raises(ModelPredictionError):
        model.predict_proba(X)


def test_decision_tree_rejects_non_dataframe_features():
    model = DecisionTreeModel()

    with pytest.raises(ModelTrainingError):
        model.train([[1, 2], [3, 4]], pd.Series([0, 1]))


def test_decision_tree_rejects_missing_values(sample_data):
    X, y = sample_data
    X.loc[0, "feature_1"] = np.nan

    model = DecisionTreeModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_decision_tree_rejects_non_numeric_features():
    X = pd.DataFrame({"feature_1": ["low", "high"]})
    y = pd.Series([0, 1])

    model = DecisionTreeModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_decision_tree_rejects_mismatched_indices(sample_data):
    X, y = sample_data
    y.index = range(10, 16)

    model = DecisionTreeModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_decision_tree_rejects_single_class_target(sample_data):
    X, _ = sample_data
    y = pd.Series([0, 0, 0, 0, 0, 0], index=X.index)

    model = DecisionTreeModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_decision_tree_rejects_infinite_values(sample_data):
    X, y = sample_data
    X.loc[0, "feature_1"] = np.inf

    model = DecisionTreeModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)
