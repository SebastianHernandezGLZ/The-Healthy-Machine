
"""Unit tests for ModelRegistry."""

import pytest

from src.models.base.base_model import BaseModel
from src.models.registry.model_registry import (
    ModelRegistry,
    ModelRegistrationError,
)
from src.models.implementations.logistic_regression_model import LogisticRegressionModel
from src.models.implementations.xgboost_model import XGBoostModel


class DummyModel(BaseModel):
    """Dummy implementation for registry tests."""

    def train(self, X_train, y_train):
        pass

    def predict(self, X):
        pass

    def predict_proba(self, X):
        pass


@pytest.fixture(autouse=True)
def reset_registry():
    """Restore the registry before and after each test."""

    original_models = ModelRegistry._models.copy()

    yield

    ModelRegistry._models = original_models


def test_registry_contains_logistic_regression():
    assert ModelRegistry.is_registered("logistic_regression")


def test_registry_returns_available_models():
    models = ModelRegistry.get_available_models()

    assert models == [
        "decision_tree",
        "logistic_regression",
        "random_forest",
        "xgboost",
    ]


def test_registry_gets_model_class():
    model_class = ModelRegistry.get_model_class(
        "logistic_regression"
    )

    assert model_class is LogisticRegressionModel


def test_registry_registers_new_model():
    ModelRegistry.register_model("dummy_model", DummyModel)

    assert ModelRegistry.is_registered("dummy_model")


def test_registry_returns_registered_model_class():
    ModelRegistry.register_model("dummy_model", DummyModel)

    model_class = ModelRegistry.get_model_class("dummy_model")

    assert model_class is DummyModel


def test_registry_normalizes_model_type():
    assert ModelRegistry.is_registered(" LOGISTIC_REGRESSION ")

    model_class = ModelRegistry.get_model_class(
        " LOGISTIC_REGRESSION "
    )

    assert model_class is LogisticRegressionModel


def test_registry_rejects_duplicate_registration():
    with pytest.raises(ModelRegistrationError):
        ModelRegistry.register_model(
            "logistic_regression",
            LogisticRegressionModel,
        )


def test_registry_rejects_invalid_model_class():
    with pytest.raises(ModelRegistrationError):
        ModelRegistry.register_model(
            "invalid_model",
            str,
        )


def test_registry_rejects_empty_model_type():
    with pytest.raises(ModelRegistrationError):
        ModelRegistry.register_model("", DummyModel)


def test_registry_rejects_unknown_model():
    with pytest.raises(ModelRegistrationError):
        ModelRegistry.get_model_class("unknown_model")


def test_registry_rejects_invalid_lookup():
    with pytest.raises(ModelRegistrationError):
        ModelRegistry.get_model_class(None)


def test_registry_returns_false_for_invalid_type():
    assert ModelRegistry.is_registered(None) is False


def test_registry_contains_decision_tree():
    assert ModelRegistry.is_registered("decision_tree")


def test_registry_contains_random_forest():
    assert ModelRegistry.is_registered("random_forest")



def test_registry_contains_xgboost():
    """Verify that XGBoost is registered."""
    assert ModelRegistry.get_model_class("xgboost") is XGBoostModel


def test_xgboost_is_available():
    """Verify that XGBoost appears in available models."""
    assert "xgboost" in ModelRegistry.get_available_models()
