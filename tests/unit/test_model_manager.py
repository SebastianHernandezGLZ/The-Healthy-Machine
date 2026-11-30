
"""Unit tests for ModelManager."""

import numpy as np
import pandas as pd
import pytest

from src.models.manager.model_manager import (
    ModelManager,
    ModelManagerError,
)
from src.models.implementations.xgboost_model import XGBoostModel

@pytest.fixture
def sample_data():
    """Provide sample data for model tests."""

    X = pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feature_2": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        }
    )

    y = pd.Series([0, 0, 0, 1, 1, 1], index=X.index)

    return X, y


def test_manager_initializes_model():
    manager = ModelManager("logistic_regression")

    assert manager.get_active_model_name() == "Logistic Regression"


def test_manager_initializes_untrained_model():
    manager = ModelManager("logistic_regression")

    assert manager.is_model_trained() is False


def test_manager_trains_active_model(sample_data):
    X, y = sample_data
    manager = ModelManager("logistic_regression")

    manager.train(X, y)

    assert manager.is_model_trained() is True


def test_manager_generates_predictions(sample_data):
    X, y = sample_data
    manager = ModelManager("logistic_regression")

    manager.train(X, y)
    predictions = manager.predict(X)

    assert isinstance(predictions, pd.Series)
    assert len(predictions) == len(X)
    assert set(predictions.unique()).issubset({0, 1})


def test_manager_generates_probabilities(sample_data):
    X, y = sample_data
    manager = ModelManager("logistic_regression")

    manager.train(X, y)
    probabilities = manager.predict_proba(X)

    assert isinstance(probabilities, pd.DataFrame)
    assert probabilities.shape == (len(X), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_manager_rejects_prediction_before_training(sample_data):
    X, _ = sample_data
    manager = ModelManager("logistic_regression")

    with pytest.raises(ModelManagerError):
        manager.predict(X)


def test_manager_rejects_probabilities_before_training(sample_data):
    X, _ = sample_data
    manager = ModelManager("logistic_regression")

    with pytest.raises(ModelManagerError):
        manager.predict_proba(X)


def test_manager_switches_model():
    manager = ModelManager("logistic_regression")

    manager.switch_model("logistic_regression", max_iter=500)

    assert manager.get_active_model_name() == "Logistic Regression"
    assert manager.active_model.model.max_iter == 500
    assert manager.is_model_trained() is False


def test_manager_rejects_unknown_model():
    with pytest.raises(ModelManagerError):
        ModelManager("unknown_model")


def test_manager_rejects_switch_to_unknown_model():
    manager = ModelManager("logistic_regression")

    with pytest.raises(ModelManagerError):
        manager.switch_model("unknown_model")

    assert manager.get_active_model_name() == "Logistic Regression"


def test_manager_wraps_training_errors():
    manager = ModelManager("logistic_regression")

    X = pd.DataFrame({"feature_1": [1.0, 2.0]})
    y = pd.Series([0, 1], index=[5, 6])

    with pytest.raises(ModelManagerError):
        manager.train(X, y)

    assert manager.is_model_trained() is False


def test_manager_initializes_decision_tree():
    manager = ModelManager("decision_tree")

    assert manager.get_active_model_name() == "Decision Tree"
    assert manager.is_model_trained() is False


def test_manager_switches_to_decision_tree():
    manager = ModelManager("logistic_regression")

    manager.switch_model("decision_tree")

    assert manager.get_active_model_name() == "Decision Tree"
    assert manager.is_model_trained() is False


def test_manager_initializes_random_forest():
    manager = ModelManager("random_forest")

    assert manager.get_active_model_name() == "Random Forest"
    assert manager.is_model_trained() is False


def test_manager_switches_to_random_forest():
    manager = ModelManager("logistic_regression")

    manager.switch_model("random_forest")

    assert manager.get_active_model_name() == "Random Forest"
    assert manager.is_model_trained() is False



def test_manager_can_switch_to_xgboost():
    """Verify that the manager can switch to XGBoost."""
    manager = ModelManager("logistic_regression")
    
    manager.switch_model("xgboost")

    assert isinstance(manager.active_model, XGBoostModel)
    assert manager.get_active_model_name() == "XGBoost"
    assert manager.is_model_trained() is False


def test_manager_can_initialize_with_xgboost():
    """Verify that the manager can initialize with XGBoost."""
    manager = ModelManager("xgboost")

    assert isinstance(manager.active_model, XGBoostModel)
    assert manager.get_active_model_name() == "XGBoost"
