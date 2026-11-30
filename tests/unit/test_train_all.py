
"""Unit tests for ModelTrainingPipeline."""

import pandas as pd
import pytest

import src.training.train_all as train_all_module

from src.training.train_all import (
    ModelTrainingPipeline,
    TrainAllError,
)
from src.training.trainer import TrainingError
from src.models.base.base_model import BaseModel


class DummyModel(BaseModel):
    """Dummy model for testing."""

    def __init__(self, model_name):
        super().__init__(model_name)
        self.is_trained = True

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
                0: [0.8] * len(X),
                1: [0.2] * len(X),
            },
            index=X.index,
        )


@pytest.fixture
def training_data():
    X_train = pd.DataFrame(
        {"feature": [1, 2, 3, 4]}
    )

    y_train = pd.Series(
        [0, 0, 1, 1],
        index=X_train.index,
    )

    X_test = pd.DataFrame(
        {"feature": [5, 6]},
        index=[4, 5],
    )

    y_test = pd.Series(
        [0, 1],
        index=X_test.index,
    )

    return X_train, y_train, X_test, y_test


@pytest.fixture
def mocked_components(monkeypatch):
    trained_models = []

    def fake_train_model(model_name, X_train, y_train):
        model = DummyModel(model_name)
        trained_models.append(model)
        return model

    def fake_compare_models(
        models,
        X_test,
        y_test,
        sort_by,
    ):
        return pd.DataFrame(
            {
                "model_name": [
                    model.get_model_name()
                    for model in models
                ],
                "accuracy": [0.9] * len(models),
                "precision": [0.9] * len(models),
                "recall": [0.9] * len(models),
                "f1_score": [0.9] * len(models),
                "roc_auc": [0.9] * len(models),
            }
        ).sort_values(
            by=sort_by,
            ascending=False,
        ).reset_index(drop=True)

    monkeypatch.setattr(
        train_all_module.ModelTrainer,
        "train_model",
        staticmethod(fake_train_model),
    )

    monkeypatch.setattr(
        train_all_module.ModelComparator,
        "compare_models",
        staticmethod(fake_compare_models),
    )

    return trained_models


def test_train_all_models_returns_expected_keys(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, y_test = training_data

    result = ModelTrainingPipeline.train_all_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=["decision_tree"],
    )

    assert set(result.keys()) == {
        "models",
        "comparison",
        "best_model",
    }


def test_train_all_models_trains_requested_models(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, y_test = training_data

    names = ["logistic_regression", "xgboost"]

    result = ModelTrainingPipeline.train_all_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=names,
    )

    assert [
        model.get_model_name()
        for model in result["models"]
    ] == names


def test_train_all_models_uses_default_models(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, y_test = training_data

    result = ModelTrainingPipeline.train_all_models(
        X_train,
        y_train,
        X_test,
        y_test,
    )

    assert len(result["models"]) == 4
    assert [
        model.get_model_name()
        for model in result["models"]
    ] == train_all_module.DEFAULT_MODELS


def test_train_all_models_returns_comparison_dataframe(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, y_test = training_data

    result = ModelTrainingPipeline.train_all_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=["decision_tree"],
    )

    assert isinstance(result["comparison"], pd.DataFrame)


def test_train_all_models_returns_best_model(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, y_test = training_data

    result = ModelTrainingPipeline.train_all_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=["decision_tree"],
    )

    assert result["best_model"] is result["models"][0]


@pytest.mark.parametrize(
    "position, invalid_value",
    [
        (0, [[1, 2]]),
        (1, [0, 1]),
        (2, [[3, 4]]),
        (3, [0, 1]),
    ],
)
def test_train_all_models_rejects_invalid_data_types(
    training_data,
    mocked_components,
    position,
    invalid_value,
):
    data = list(training_data)
    data[position] = invalid_value

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(*data)


def test_train_all_models_rejects_empty_data(
    training_data,
    mocked_components,
):
    data = list(training_data)
    data[0] = pd.DataFrame()

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(*data)


def test_train_all_models_rejects_different_training_lengths(
    training_data,
    mocked_components,
):
    X_train, _, X_test, y_test = training_data

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(
            X_train,
            pd.Series([0, 1]),
            X_test,
            y_test,
        )


def test_train_all_models_rejects_mismatched_training_indices(
    training_data,
    mocked_components,
):
    X_train, _, X_test, y_test = training_data

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(
            X_train,
            pd.Series([0, 0, 1, 1], index=[1, 2, 3, 4]),
            X_test,
            y_test,
        )


def test_train_all_models_rejects_different_test_lengths(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, _ = training_data

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(
            X_train,
            y_train,
            X_test,
            pd.Series([0]),
        )


def test_train_all_models_rejects_mismatched_test_indices(
    training_data,
    mocked_components,
):
    X_train, y_train, X_test, _ = training_data

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(
            X_train,
            y_train,
            X_test,
            pd.Series([0, 1], index=[6, 7]),
        )


@pytest.mark.parametrize(
    "model_names",
    [
        [],
        "random_forest",
        [""],
        ["decision_tree", "decision_tree"],
        [None],
    ],
)
def test_train_all_models_rejects_invalid_model_names(
    training_data,
    mocked_components,
    model_names,
):
    X_train, y_train, X_test, y_test = training_data

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(
            X_train,
            y_train,
            X_test,
            y_test,
            model_names=model_names,
        )


def test_train_all_models_wraps_training_errors(
    training_data,
    monkeypatch,
):
    X_train, y_train, X_test, y_test = training_data

    def failing_train_model(*args, **kwargs):
        raise TrainingError("Training failed.")

    monkeypatch.setattr(
        train_all_module.ModelTrainer,
        "train_model",
        staticmethod(failing_train_model),
    )

    with pytest.raises(TrainAllError):
        ModelTrainingPipeline.train_all_models(
            X_train,
            y_train,
            X_test,
            y_test,
            model_names=["decision_tree"],
        )
