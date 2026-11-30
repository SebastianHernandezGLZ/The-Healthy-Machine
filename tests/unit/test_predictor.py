
"""Unit tests for the prediction module."""

import numpy as np
import pandas as pd
import pytest

from src.inference.predictor import Predictor, PredictionError
from src.models.implementations.logistic_regression_model import (
    LogisticRegressionModel,
)
from src.preprocessing.preprocessing_pipeline import (
    fit_preprocessing_pipeline,
    transform_with_pipeline,
)
from src.training.model_persistence import ModelPersistence


@pytest.fixture
def sample_data():
    """Create sample raw predictive maintenance data."""

    return pd.DataFrame(
        {
            "Type": ["L", "M", "H", "L", "M", "H", "L", "M"],
            "Air temperature [K]": [
                298.1, 298.2, 298.3, 298.4,
                298.5, 298.6, 298.7, 298.8,
            ],
            "Process temperature [K]": [
                308.6, 308.7, 308.8, 308.9,
                309.0, 309.1, 309.2, 309.3,
            ],
            "Rotational speed [rpm]": [
                1500, 1600, 1700, 1800,
                1900, 2000, 2100, 2200,
            ],
            "Torque [Nm]": [
                40.0, 42.0, 44.0, 46.0,
                48.0, 50.0, 52.0, 54.0,
            ],
            "Tool wear [min]": [
                10, 20, 30, 40, 50, 60, 70, 80,
            ],
        }
    )


@pytest.fixture
def sample_targets():
    """Create sample binary targets."""

    return pd.Series([0, 0, 0, 0, 1, 1, 1, 1])


@pytest.fixture
def fitted_preprocessor(sample_data):
    """Fit the project's actual preprocessing pipeline."""

    return fit_preprocessing_pipeline(sample_data)


@pytest.fixture
def trained_model(
    sample_data,
    sample_targets,
    fitted_preprocessor,
):
    """Train a logistic regression model using processed data."""

    processed_data = transform_with_pipeline(
        sample_data,
        fitted_preprocessor,
    )

    model = LogisticRegressionModel()
    model.train(processed_data, sample_targets)

    return model


@pytest.fixture
def saved_components(
    tmp_path,
    trained_model,
    fitted_preprocessor,
):
    """Save model and preprocessor for prediction tests."""

    model_path = tmp_path / "model.joblib"
    preprocessor_path = tmp_path / "preprocessor.joblib"

    ModelPersistence.save_model(trained_model, model_path)
    ModelPersistence.save_preprocessor(
        fitted_preprocessor,
        preprocessor_path,
    )

    return model_path, preprocessor_path


@pytest.fixture
def loaded_predictor(saved_components):
    """Create a predictor with loaded components."""

    model_path, preprocessor_path = saved_components

    predictor = Predictor(
        model_path=model_path,
        preprocessor_path=preprocessor_path,
    )

    predictor.load()

    return predictor


def test_predictor_loads_model_and_preprocessor(saved_components):
    """Test that both prediction components are loaded."""

    model_path, preprocessor_path = saved_components

    predictor = Predictor(model_path, preprocessor_path)
    predictor.load()

    assert predictor.model is not None
    assert predictor.preprocessor is not None
    assert predictor.model.is_trained is True


def test_predictor_generates_predictions(
    loaded_predictor,
    sample_data,
):
    """Test binary predictions."""

    predictions = loaded_predictor.predict(sample_data)

    assert isinstance(predictions, pd.Series)
    assert len(predictions) == len(sample_data)
    assert set(predictions.unique()).issubset({0, 1})
    assert predictions.index.equals(sample_data.index)


def test_predictor_generates_probabilities(
    loaded_predictor,
    sample_data,
):
    """Test failure probability predictions."""

    probabilities = loaded_predictor.predict_proba(sample_data)

    assert isinstance(probabilities, pd.Series)
    assert len(probabilities) == len(sample_data)
    assert probabilities.between(0, 1).all()
    assert probabilities.index.equals(sample_data.index)


def test_predictor_preserves_custom_index(
    loaded_predictor,
    sample_data,
):
    """Test that custom input indexes are preserved."""

    custom_data = sample_data.copy()
    custom_data.index = range(100, 100 + len(custom_data))

    predictions = loaded_predictor.predict(custom_data)
    probabilities = loaded_predictor.predict_proba(custom_data)

    assert predictions.index.equals(custom_data.index)
    assert probabilities.index.equals(custom_data.index)


def test_predictor_rejects_non_dataframe(loaded_predictor):
    """Test that non-DataFrame input is rejected."""

    with pytest.raises(PredictionError, match="pandas DataFrame"):
        loaded_predictor.predict([[298.1, 308.6]])


def test_predictor_rejects_empty_dataframe(loaded_predictor):
    """Test that empty input is rejected."""

    empty_data = pd.DataFrame(
        columns=[
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
    )

    with pytest.raises(PredictionError, match="cannot be empty"):
        loaded_predictor.predict(empty_data)


def test_predictor_rejects_prediction_before_loading(
    saved_components,
    sample_data,
):
    """Test that prediction requires loaded components."""

    model_path, preprocessor_path = saved_components

    predictor = Predictor(model_path, preprocessor_path)

    with pytest.raises(PredictionError, match="must be loaded"):
        predictor.predict(sample_data)


def test_predictor_rejects_missing_model(tmp_path):
    """Test that missing model files raise a prediction error."""

    predictor = Predictor(
        model_path=tmp_path / "missing_model.joblib",
        preprocessor_path=tmp_path / "missing_preprocessor.joblib",
    )

    with pytest.raises(PredictionError, match="Failed to load"):
        predictor.load()


def test_predictor_rejects_incompatible_features(
    loaded_predictor,
):
    """Test that missing input features are rejected."""

    invalid_data = pd.DataFrame(
        {
            "temperature": [25, 30],
            "humidity": [50, 60],
        }
    )

    with pytest.raises(PredictionError):
        loaded_predictor.predict(invalid_data)


def test_predictor_returns_consistent_prediction_types(
    loaded_predictor,
    sample_data,
):
    """Test that predictions and probabilities have valid types."""

    predictions = loaded_predictor.predict(sample_data)
    probabilities = loaded_predictor.predict_proba(sample_data)

    assert np.issubdtype(predictions.dtype, np.integer)
    assert np.issubdtype(probabilities.dtype, np.number)
