
"""Unit tests for RandomForestModel."""

import numpy as np
import pandas as pd
import pytest

from src.models.base.base_model import BaseModel
from src.models.implementations.random_forest_model import (
    RandomForestModel,
    ModelTrainingError,
    ModelPredictionError,
)


@pytest.fixture
def sample_data():
    """Provide sample data for Random Forest tests."""

    X = pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feature_2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        }
    )

    y = pd.Series([0, 0, 0, 1, 1, 1], index=X.index)

    return X, y


def test_random_forest_inherits_from_base_model():
    model = RandomForestModel()

    assert isinstance(model, BaseModel)


def test_random_forest_initializes_untrained():
    model = RandomForestModel()

    assert model.is_trained is False
    assert model.get_model_name() == "Random Forest"


def test_random_forest_uses_default_parameters():
    model = RandomForestModel()

    assert model.model.n_estimators == 100
    assert model.model.max_depth == 10
    assert model.model.min_samples_split == 2
    assert model.model.min_samples_leaf == 1
    assert model.model.criterion == "gini"
    assert model.model.class_weight == "balanced"


def test_random_forest_accepts_custom_parameters():
    model = RandomForestModel(
        n_estimators=50,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        criterion="entropy",
    )

    assert model.model.n_estimators == 50
    assert model.model.max_depth == 8
    assert model.model.min_samples_split == 4
    assert model.model.min_samples_leaf == 2
    assert model.model.criterion == "entropy"


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_estimators": 0},
        {"n_estimators": -1},
        {"max_depth": 0},
        {"max_depth": -1},
        {"min_samples_split": 1},
        {"min_samples_leaf": 0},
        {"criterion": "invalid"},
    ],
)
def test_random_forest_rejects_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        RandomForestModel(**parameters)


def test_random_forest_trains_successfully(sample_data):
    X, y = sample_data
    model = RandomForestModel()

    model.train(X, y)

    assert model.is_trained is True


def test_random_forest_generates_predictions(sample_data):
    X, y = sample_data
    model = RandomForestModel()

    model.train(X, y)
    predictions = model.predict(X)

    assert isinstance(predictions, pd.Series)
    assert len(predictions) == len(X)
    assert predictions.index.equals(X.index)
    assert set(predictions.unique()).issubset({0, 1})


def test_random_forest_generates_probabilities(sample_data):
    X, y = sample_data
    model = RandomForestModel()

    model.train(X, y)
    probabilities = model.predict_proba(X)

    assert isinstance(probabilities, pd.DataFrame)
    assert probabilities.shape == (len(X), 2)
    assert probabilities.index.equals(X.index)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_random_forest_rejects_prediction_before_training(sample_data):
    X, _ = sample_data
    model = RandomForestModel()

    with pytest.raises(ModelPredictionError):
        model.predict(X)


def test_random_forest_rejects_probabilities_before_training(sample_data):
    X, _ = sample_data
    model = RandomForestModel()

    with pytest.raises(ModelPredictionError):
        model.predict_proba(X)


def test_random_forest_rejects_non_dataframe_features():
    model = RandomForestModel()

    with pytest.raises(ModelTrainingError):
        model.train([[1, 2], [3, 4]], pd.Series([0, 1]))


def test_random_forest_rejects_missing_values(sample_data):
    X, y = sample_data
    X.loc[0, "feature_1"] = np.nan

    model = RandomForestModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_random_forest_rejects_non_numeric_features():
    X = pd.DataFrame({"feature_1": ["low", "high"]})
    y = pd.Series([0, 1])

    model = RandomForestModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_random_forest_rejects_mismatched_indices(sample_data):
    X, y = sample_data
    y.index = range(10, 16)

    model = RandomForestModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_random_forest_rejects_single_class_target(sample_data):
    X, _ = sample_data
    y = pd.Series([0, 0, 0, 0, 0, 0], index=X.index)

    model = RandomForestModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_random_forest_rejects_infinite_values(sample_data):
    X, y = sample_data
    X.loc[0, "feature_1"] = np.inf

    model = RandomForestModel()

    with pytest.raises(ModelTrainingError):
        model.train(X, y)
