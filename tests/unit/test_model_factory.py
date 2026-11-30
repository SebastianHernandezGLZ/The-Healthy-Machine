
"""Unit tests for ModelFactory."""

import pytest

from src.models.base.base_model import BaseModel
from src.models.factory.model_factory import (
    ModelFactory,
    ModelCreationError,
)
from src.models.implementations.logistic_regression_model import LogisticRegressionModel
from src.models.registry.model_registry import ModelRegistry
from src.models.implementations.xgboost_model import XGBoostModel


def test_factory_creates_logistic_regression():
    model = ModelFactory.create_model("logistic_regression")

    assert isinstance(model, LogisticRegressionModel)
    assert isinstance(model, BaseModel)


def test_factory_returns_untrained_model():
    model = ModelFactory.create_model("logistic_regression")

    assert model.is_trained is False


def test_factory_normalizes_model_type():
    model = ModelFactory.create_model(" LOGISTIC_REGRESSION ")

    assert isinstance(model, LogisticRegressionModel)


def test_factory_passes_model_parameters():
    model = ModelFactory.create_model(
        "logistic_regression",
        max_iter=500,
        random_state=123,
    )

    assert model.model.max_iter == 500
    assert model.model.random_state == 123


def test_factory_rejects_unknown_model():
    with pytest.raises(ModelCreationError):
        ModelFactory.create_model("unknown_model")


def test_factory_rejects_empty_model_type():
    with pytest.raises(ModelCreationError):
        ModelFactory.create_model("")


def test_factory_rejects_none_model_type():
    with pytest.raises(ModelCreationError):
        ModelFactory.create_model(None)


def test_factory_rejects_invalid_model_parameters():
    with pytest.raises(ModelCreationError):
        ModelFactory.create_model(
            "logistic_regression",
            max_iter=0,
        )



class DummyModel(BaseModel):
    """Dummy model for factory integration testing."""

    def __init__(self):
        super().__init__("Dummy Model")

    def train(self, X_train, y_train):
        pass

    def predict(self, X):
        pass

    def predict_proba(self, X):
        pass


def test_factory_creates_registered_model(monkeypatch):
    monkeypatch.setitem(
        ModelRegistry._models,
        "dummy_model",
        DummyModel,
    )

    model = ModelFactory.create_model("dummy_model")

    assert isinstance(model, DummyModel)
    assert isinstance(model, BaseModel)


def test_factory_creates_decision_tree():
    model = ModelFactory.create_model("decision_tree")

    from src.models.implementations.decision_tree_model import (
        DecisionTreeModel,
    )

    assert isinstance(model, DecisionTreeModel)
    assert model.is_trained is False


def test_factory_creates_random_forest():
    from src.models.implementations.random_forest_model import (
        RandomForestModel,
    )

    model = ModelFactory.create_model("random_forest")

    assert isinstance(model, RandomForestModel)
    assert model.is_trained is False



def test_factory_creates_xgboost():
    """Verify that the factory creates an XGBoost model."""
    model = ModelFactory.create_model("xgboost")

    assert isinstance(model, XGBoostModel)
    assert model.get_model_name() == "XGBoost"


def test_factory_creates_xgboost_with_custom_parameters():
    """Verify that the factory passes custom parameters."""
    model = ModelFactory.create_model(
        "xgboost",
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
    )

    assert isinstance(model, XGBoostModel)
    assert model.n_estimators == 200
    assert model.max_depth == 4
    assert model.learning_rate == 0.05
