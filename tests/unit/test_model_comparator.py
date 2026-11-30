
"""Unit tests for ModelComparator."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.model_comparator import ModelComparator
from src.evaluation.metrics import EvaluationError
from src.models.base.base_model import BaseModel


class DummyModel(BaseModel):
    """Dummy model for testing model comparison."""

    def __init__(
        self,
        model_name: str,
        predictions: list,
        probabilities: list,
    ) -> None:
        super().__init__(model_name)
        self.predictions = predictions
        self.probabilities = probabilities
        self.is_trained = True

    def train(self, X_train, y_train):
        self.is_trained = True

    def predict(self, X):
        return pd.Series(
            self.predictions,
            index=X.index,
            dtype=int,
        )

    def predict_proba(self, X):
        positive = np.array(self.probabilities)

        return pd.DataFrame(
            {
                0: 1 - positive,
                1: positive,
            },
            index=X.index,
        )


@pytest.fixture
def test_data():
    X_test = pd.DataFrame(
        {"feature": [1, 2, 3, 4, 5, 6]}
    )

    y_test = pd.Series(
        [0, 0, 0, 1, 1, 1],
        index=X_test.index,
    )

    return X_test, y_test


@pytest.fixture
def models():
    model_1 = DummyModel(
        model_name="model_a",
        predictions=[0, 0, 1, 1, 1, 0],
        probabilities=[0.1, 0.2, 0.7, 0.9, 0.8, 0.4],
    )

    model_2 = DummyModel(
        model_name="model_b",
        predictions=[0, 0, 0, 1, 1, 1],
        probabilities=[0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
    )

    return [model_1, model_2]


def test_compare_models_returns_dataframe(models, test_data):
    X_test, y_test = test_data

    result = ModelComparator.compare_models(
        models,
        X_test,
        y_test,
    )

    assert isinstance(result, pd.DataFrame)


def test_compare_models_returns_all_expected_columns(
    models,
    test_data,
):
    X_test, y_test = test_data

    result = ModelComparator.compare_models(
        models,
        X_test,
        y_test,
    )

    expected_columns = [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    assert list(result.columns) == expected_columns


def test_compare_models_returns_all_models(models, test_data):
    X_test, y_test = test_data

    result = ModelComparator.compare_models(
        models,
        X_test,
        y_test,
    )

    assert len(result) == 2
    assert set(result["model_name"]) == {"model_a", "model_b"}


def test_compare_models_sorts_by_f1_score(models, test_data):
    X_test, y_test = test_data

    result = ModelComparator.compare_models(
        models,
        X_test,
        y_test,
        sort_by="f1_score",
    )

    assert result.iloc[0]["model_name"] == "model_b"
    assert result.iloc[0]["f1_score"] >= result.iloc[1]["f1_score"]


def test_compare_models_supports_ascending_order(
    models,
    test_data,
):
    X_test, y_test = test_data

    result = ModelComparator.compare_models(
        models,
        X_test,
        y_test,
        sort_by="accuracy",
        ascending=True,
    )

    assert result.iloc[0]["accuracy"] <= result.iloc[1]["accuracy"]


def test_compare_models_supports_recall_sorting(
    models,
    test_data,
):
    X_test, y_test = test_data

    result = ModelComparator.compare_models(
        models,
        X_test,
        y_test,
        sort_by="recall",
    )

    assert result.iloc[0]["recall"] >= result.iloc[1]["recall"]


def test_compare_models_rejects_empty_list(test_data):
    X_test, y_test = test_data

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            [],
            X_test,
            y_test,
        )


def test_compare_models_rejects_non_list_models(test_data):
    X_test, y_test = test_data

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            "not a list",
            X_test,
            y_test,
        )


def test_compare_models_rejects_invalid_model_instances(test_data):
    X_test, y_test = test_data

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            [object()],
            X_test,
            y_test,
        )


def test_compare_models_rejects_duplicate_model_names(
    test_data,
):
    X_test, y_test = test_data

    models = [
        DummyModel("duplicate", [0, 0, 1, 1, 1, 0],
                   [0.1, 0.2, 0.7, 0.9, 0.8, 0.4]),
        DummyModel("duplicate", [0, 0, 0, 1, 1, 1],
                   [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]),
    ]

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            models,
            X_test,
            y_test,
        )


@pytest.mark.parametrize(
    "sort_by",
    ["invalid", "", "confusion_matrix", "classification_report"],
)
def test_compare_models_rejects_invalid_sort_metric(
    models,
    test_data,
    sort_by,
):
    X_test, y_test = test_data

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            models,
            X_test,
            y_test,
            sort_by=sort_by,
        )


def test_compare_models_rejects_invalid_ascending_value(
    models,
    test_data,
):
    X_test, y_test = test_data

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            models,
            X_test,
            y_test,
            ascending="yes",
        )


def test_compare_models_rejects_untrained_model(test_data):
    X_test, y_test = test_data

    model = DummyModel(
        "untrained",
        [0, 0, 1, 1, 1, 0],
        [0.1, 0.2, 0.7, 0.9, 0.8, 0.4],
    )

    model.is_trained = False

    with pytest.raises(EvaluationError):
        ModelComparator.compare_models(
            [model],
            X_test,
            y_test,
        )
