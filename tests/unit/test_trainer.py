
"""Unit tests for ModelTrainer."""

import pandas as pd
import pytest

from src.training.trainer import (
    ModelTrainer,
    TrainingError,
)
from src.models.base.base_model import BaseModel
from src.models.manager.model_manager import ModelManagerError
import src.training.trainer as trainer_module


class DummyModel(BaseModel):
    """Dummy model for testing."""

    def __init__(self):
        super().__init__("dummy")
        self.is_trained = False

    def train(self, X_train, y_train):
        self.is_trained = True

    def predict(self, X):
        return pd.Series(
            [0] * len(X),
            index=X.index,
        )

    def predict_proba(self, X):
        return pd.DataFrame(
            {
                0: [1.0] * len(X),
                1: [0.0] * len(X),
            },
            index=X.index,
        )


class FakeModelManager:
    """Fake manager for isolating trainer tests."""

    def __init__(self, model_name):
        self.model = DummyModel()
        self.model.model_name = model_name

    def train(self, X_train, y_train):
        self.model.is_trained = True

    def is_model_trained(self):
        return self.model.is_trained

    @property
    def active_model(self):
        return self.model


@pytest.fixture
def training_data():
    X_train = pd.DataFrame(
        {
            "feature_1": [1, 2, 3, 4],
            "feature_2": [5, 6, 7, 8],
        }
    )

    y_train = pd.Series(
        [0, 0, 1, 1],
        index=X_train.index,
    )

    return X_train, y_train


def test_train_model_returns_trained_model(
    monkeypatch,
    training_data,
):
    X_train, y_train = training_data

    monkeypatch.setattr(
        trainer_module,
        "ModelManager",
        FakeModelManager,
    )

    result = ModelTrainer.train_model(
        "dummy",
        X_train,
        y_train,
    )

    assert isinstance(result, BaseModel)
    assert result.get_training_status() is True


def test_train_model_preserves_model_name(
    monkeypatch,
    training_data,
):
    X_train, y_train = training_data

    monkeypatch.setattr(
        trainer_module,
        "ModelManager",
        FakeModelManager,
    )

    result = ModelTrainer.train_model(
        "random_forest",
        X_train,
        y_train,
    )

    assert result.get_model_name() == "random_forest"


@pytest.mark.parametrize(
    "model_name",
    ["", "   ", None, 123],
)
def test_train_model_rejects_invalid_model_name(
    training_data,
    model_name,
):
    X_train, y_train = training_data

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            model_name,
            X_train,
            y_train,
        )


def test_train_model_rejects_invalid_X_train(
    training_data,
):
    _, y_train = training_data

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            [[1, 2], [3, 4]],
            y_train,
        )


def test_train_model_rejects_invalid_y_train(
    training_data,
):
    X_train, _ = training_data

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            [0, 1, 0, 1],
        )


def test_train_model_rejects_empty_data():
    X_train = pd.DataFrame()
    y_train = pd.Series(dtype=int)

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            y_train,
        )


def test_train_model_rejects_different_lengths():
    X_train = pd.DataFrame(
        {"feature": [1, 2, 3]}
    )

    y_train = pd.Series([0, 1])

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            y_train,
        )


def test_train_model_rejects_mismatched_indices():
    X_train = pd.DataFrame(
        {"feature": [1, 2]},
        index=[0, 1],
    )

    y_train = pd.Series(
        [0, 1],
        index=[1, 2],
    )

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            y_train,
        )


def test_train_model_wraps_manager_errors(
    monkeypatch,
    training_data,
):
    X_train, y_train = training_data

    class FailingModelManager:
        def __init__(self, model_name):
            pass

        def train(self, X_train, y_train):
            raise ModelManagerError("Training failed.")

    monkeypatch.setattr(
        trainer_module,
        "ModelManager",
        FailingModelManager,
    )

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            y_train,
        )


def test_train_model_rejects_untrained_result(
    monkeypatch,
    training_data,
):
    X_train, y_train = training_data

    class UntrainedModelManager(FakeModelManager):
        def train(self, X_train, y_train):
            pass

    monkeypatch.setattr(
        trainer_module,
        "ModelManager",
        UntrainedModelManager,
    )

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            y_train,
        )


def test_train_model_rejects_invalid_active_model(
    monkeypatch,
    training_data,
):
    X_train, y_train = training_data

    class InvalidModelManager(FakeModelManager):
        @property
        def active_model(self):
            return object()

    monkeypatch.setattr(
        trainer_module,
        "ModelManager",
        InvalidModelManager,
    )

    with pytest.raises(TrainingError):
        ModelTrainer.train_model(
            "dummy",
            X_train,
            y_train,
        )
