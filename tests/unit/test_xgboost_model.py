
"""Unit tests for the XGBoost model implementation."""

import numpy as np
import pandas as pd
import pytest

from src.models.implementations.xgboost_model import (
    XGBoostModel,
    ModelTrainingError,
    ModelPredictionError,
)
from src.models.base.base_model import BaseModel


@pytest.fixture
def model():
    """Create a default XGBoost model."""
    return XGBoostModel()


@pytest.fixture
def sample_features():
    """Create a small feature dataset."""
    return pd.DataFrame(
        {
            "feature_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "feature_2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
        index=[0, 1, 2, 3, 4, 5],
    )


@pytest.fixture
def sample_target(sample_features):
    """Create a binary target with matching indices."""
    return pd.Series(
        [0, 0, 0, 1, 1, 1],
        index=sample_features.index,
        name="target",
    )


@pytest.fixture
def trained_model(model, sample_features, sample_target):
    """Create and train an XGBoost model."""
    model.train(sample_features, sample_target)
    return model


# --------------------------------------------------
# Initialization tests
# --------------------------------------------------

def test_model_inherits_from_base_model(model):
    """Verify that XGBoostModel inherits from BaseModel."""
    assert isinstance(model, BaseModel)


def test_model_initially_not_trained(model):
    """Verify that a new model is not trained."""
    assert model.is_trained is False


def test_model_name(model):
    """Verify the model name."""
    assert model.get_model_name() == "XGBoost"


def test_default_parameters(model):
    """Verify default model parameters."""
    assert model.n_estimators == 100
    assert model.max_depth == 6
    assert model.learning_rate == 0.1
    assert model.subsample == 1.0
    assert model.colsample_bytree == 1.0
    assert model.reg_lambda == 1.0
    assert model.random_state == 42
    assert model.scale_pos_weight == 1.0


def test_custom_parameters():
    """Verify that custom parameters are accepted."""
    custom_model = XGBoostModel(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        random_state=123,
        scale_pos_weight=5.0,
    )

    assert custom_model.n_estimators == 200
    assert custom_model.max_depth == 4
    assert custom_model.learning_rate == 0.05
    assert custom_model.subsample == 0.8
    assert custom_model.colsample_bytree == 0.7
    assert custom_model.reg_lambda == 2.0
    assert custom_model.random_state == 123
    assert custom_model.scale_pos_weight == 5.0


# --------------------------------------------------
# Parameter validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "parameter,value",
    [
        ("n_estimators", 0),
        ("n_estimators", -1),
        ("n_estimators", 1.5),
        ("n_estimators", True),
        ("max_depth", 0),
        ("max_depth", -1),
        ("max_depth", 2.5),
        ("max_depth", True),
        ("learning_rate", 0),
        ("learning_rate", -0.1),
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("subsample", 0),
        ("subsample", 1.1),
        ("subsample", float("nan")),
        ("colsample_bytree", 0),
        ("colsample_bytree", 1.1),
        ("colsample_bytree", float("inf")),
        ("reg_lambda", -1),
        ("reg_lambda", float("nan")),
        ("scale_pos_weight", 0),
        ("scale_pos_weight", -1),
        ("scale_pos_weight", float("inf")),
        ("random_state", "42"),
        ("random_state", 1.5),
        ("random_state", True),
    ],
)
def test_invalid_parameters(parameter, value):
    """Verify that invalid parameters raise ValueError."""
    with pytest.raises(ValueError):
        XGBoostModel(**{parameter: value})


# --------------------------------------------------
# Training tests
# --------------------------------------------------

def test_train_model_successfully(
    model,
    sample_features,
    sample_target,
):
    """Verify that the model trains successfully."""
    model.train(sample_features, sample_target)

    assert model.is_trained is True
    assert model.get_training_status() is True


def test_train_returns_none(
    model,
    sample_features,
    sample_target,
):
    """Verify that train does not return a value."""
    result = model.train(sample_features, sample_target)

    assert result is None


def test_train_rejects_non_series_target(
    model,
    sample_features,
):
    """Verify that y_train must be a pandas Series."""
    with pytest.raises(ModelTrainingError):
        model.train(
            sample_features,
            np.array([0, 0, 0, 1, 1, 1]),
        )


def test_train_rejects_empty_features(model):
    """Verify that empty features are rejected."""
    X = pd.DataFrame()
    y = pd.Series(dtype=int)

    with pytest.raises(ModelTrainingError):
        model.train(X, y)


def test_train_rejects_empty_target(model, sample_features):
    """Verify that an empty target is rejected."""
    y = pd.Series(dtype=int)

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, y)


def test_train_rejects_different_row_counts(
    model,
    sample_features,
):
    """Verify that feature and target row counts must match."""
    y = pd.Series([0, 0, 0])

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, y)


def test_train_rejects_mismatched_indices(
    model,
    sample_features,
):
    """Verify that feature and target indices must match."""
    y = pd.Series(
        [0, 0, 0, 1, 1, 1],
        index=[10, 11, 12, 13, 14, 15],
    )

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, y)


def test_train_rejects_missing_target_values(
    model,
    sample_features,
):
    """Verify that missing target values are rejected."""
    y = pd.Series(
        [0, 0, 0, 1, 1, np.nan],
        index=sample_features.index,
    )

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, y)


def test_train_rejects_single_class(
    model,
    sample_features,
):
    """Verify that the target must contain at least two classes."""
    y = pd.Series(
        [0, 0, 0, 0, 0, 0],
        index=sample_features.index,
    )

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, y)


def test_train_rejects_non_binary_target(
    model,
    sample_features,
):
    """Verify that the target must contain only 0 and 1."""
    y = pd.Series(
        [0, 0, 0, 1, 1, 2],
        index=sample_features.index,
    )

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, y)


# --------------------------------------------------
# Feature validation tests
# --------------------------------------------------

def test_train_rejects_non_dataframe_features(
    model,
    sample_target,
):
    """Verify that features must be a pandas DataFrame."""
    X = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
            [5.0, 50.0],
            [6.0, 60.0],
        ]
    )

    with pytest.raises(ModelTrainingError):
        model.train(X, sample_target)


def test_train_rejects_missing_features(
    model,
    sample_features,
    sample_target,
):
    """Verify that missing feature values are rejected."""
    X = sample_features.copy()
    X.loc[0, "feature_1"] = np.nan

    with pytest.raises(ModelTrainingError):
        model.train(X, sample_target)


def test_train_rejects_non_numeric_features(
    model,
    sample_features,
    sample_target,
):
    """Verify that non-numeric features are rejected."""
    X = sample_features.copy()
    X["feature_3"] = ["a", "b", "c", "d", "e", "f"]

    with pytest.raises(ModelTrainingError):
        model.train(X, sample_target)


def test_train_rejects_infinite_features(
    model,
    sample_features,
    sample_target,
):
    """Verify that infinite feature values are rejected."""
    X = sample_features.copy()
    X.loc[0, "feature_1"] = np.inf

    with pytest.raises(ModelTrainingError):
        model.train(X, sample_target)


# --------------------------------------------------
# Prediction tests
# --------------------------------------------------

def test_predict_successfully(
    trained_model,
    sample_features,
):
    """Verify that predictions are generated successfully."""
    predictions = trained_model.predict(sample_features)

    assert isinstance(predictions, pd.Series)
    assert len(predictions) == len(sample_features)
    assert predictions.index.equals(sample_features.index)
    assert predictions.name == "prediction"
    assert set(predictions.unique()).issubset({0, 1})


def test_predict_rejects_untrained_model(
    model,
    sample_features,
):
    """Verify that an untrained model cannot predict."""
    with pytest.raises(ModelPredictionError):
        model.predict(sample_features)


def test_predict_rejects_empty_features(trained_model):
    """Verify that empty prediction features are rejected."""
    with pytest.raises(ModelPredictionError):
        trained_model.predict(pd.DataFrame())


def test_predict_rejects_missing_features(
    trained_model,
    sample_features,
):
    """Verify that missing prediction values are rejected."""
    X = sample_features.copy()
    X.loc[0, "feature_1"] = np.nan

    with pytest.raises(ModelPredictionError):
        trained_model.predict(X)


def test_predict_rejects_non_numeric_features(
    trained_model,
    sample_features,
):
    """Verify that non-numeric prediction features are rejected."""
    X = sample_features.copy()
    X["feature_3"] = ["a", "b", "c", "d", "e", "f"]

    with pytest.raises(ModelPredictionError):
        trained_model.predict(X)


def test_predict_rejects_infinite_features(
    trained_model,
    sample_features,
):
    """Verify that infinite prediction values are rejected."""
    X = sample_features.copy()
    X.loc[0, "feature_1"] = np.inf

    with pytest.raises(ModelPredictionError):
        trained_model.predict(X)


# --------------------------------------------------
# Probability prediction tests
# --------------------------------------------------

def test_predict_proba_successfully(
    trained_model,
    sample_features,
):
    """Verify that class probabilities are generated."""
    probabilities = trained_model.predict_proba(sample_features)

    assert isinstance(probabilities, pd.DataFrame)
    assert len(probabilities) == len(sample_features)
    assert probabilities.index.equals(sample_features.index)
    assert list(probabilities.columns) == [0, 1]


def test_predict_proba_values_are_valid(
    trained_model,
    sample_features,
):
    """Verify that probabilities are between 0 and 1."""
    probabilities = trained_model.predict_proba(sample_features)

    assert (probabilities >= 0).all().all()
    assert (probabilities <= 1).all().all()


def test_predict_proba_rows_sum_to_one(
    trained_model,
    sample_features,
):
    """Verify that each row of probabilities sums to one."""
    probabilities = trained_model.predict_proba(sample_features)

    np.testing.assert_allclose(
        probabilities.sum(axis=1).to_numpy(),
        np.ones(len(sample_features)),
        atol=1e-6,
    )


def test_predict_proba_rejects_untrained_model(
    model,
    sample_features,
):
    """Verify that an untrained model cannot predict probabilities."""
    with pytest.raises(ModelPredictionError):
        model.predict_proba(sample_features)


def test_predict_proba_rejects_empty_features(
    trained_model,
):
    """Verify that empty probability prediction features are rejected."""
    with pytest.raises(ModelPredictionError):
        trained_model.predict_proba(pd.DataFrame())


def test_predict_proba_rejects_missing_features(
    trained_model,
    sample_features,
):
    """Verify that missing values are rejected."""
    X = sample_features.copy()
    X.loc[0, "feature_1"] = np.nan

    with pytest.raises(ModelPredictionError):
        trained_model.predict_proba(X)


# --------------------------------------------------
# Model status tests
# --------------------------------------------------

def test_training_status_changes_after_training(
    model,
    sample_features,
    sample_target,
):
    """Verify that the training status changes after fitting."""
    assert model.get_training_status() is False

    model.train(sample_features, sample_target)

    assert model.get_training_status() is True


def test_failed_training_keeps_model_untrained(
    model,
    sample_features,
):
    """Verify that failed training does not mark the model as trained."""
    invalid_target = pd.Series(
        [0, 0, 0, 0, 0, 0],
        index=sample_features.index,
    )

    with pytest.raises(ModelTrainingError):
        model.train(sample_features, invalid_target)

    assert model.is_trained is False
