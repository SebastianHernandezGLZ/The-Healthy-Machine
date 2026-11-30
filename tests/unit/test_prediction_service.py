
"""Unit tests for the prediction service."""

import pandas as pd
import pytest

from unittest.mock import MagicMock

from src.services.prediction_service import (
    PredictionService,
    PredictionServiceError,
)
from src.inference.model_router import ModelRouterError


@pytest.fixture
def model_router():
    """Create a mocked model router."""

    return MagicMock()


@pytest.fixture
def prediction_service(model_router):
    """Create a prediction service with a mocked router."""

    return PredictionService(model_router)


@pytest.fixture
def machine_data():
    """Create valid machine input data."""

    return pd.DataFrame(
        {
            "Type": ["M"],
            "Air temperature [K]": [300.0],
            "Process temperature [K]": [310.0],
            "Rotational speed [rpm]": [1500],
            "Torque [Nm]": [40.0],
            "Tool wear [min]": [100],
        }
    )


def test_get_available_models(
    prediction_service,
    model_router,
):
    model_router.get_available_models.return_value = [
        "logistic_regression",
        "random_forest",
    ]

    result = prediction_service.get_available_models()

    assert result == [
        "logistic_regression",
        "random_forest",
    ]

    model_router.get_available_models.assert_called_once()


def test_get_available_models_raises_error(
    prediction_service,
    model_router,
):
    model_router.get_available_models.side_effect = (
        ModelRouterError("Model directory unavailable.")
    )

    with pytest.raises(PredictionServiceError):
        prediction_service.get_available_models()


def test_predict_returns_failure_detected(
    prediction_service,
    model_router,
    machine_data,
):
    model_router.predict.return_value = pd.Series([1])
    model_router.predict_proba.return_value = pd.Series([0.85])

    result = prediction_service.predict(
        machine_data,
        "random_forest",
    )

    assert result["model_name"] == "random_forest"
    assert result["prediction"] == 1
    assert result["failure_probability"] == 0.85
    assert result["status"] == "failure_detected"


def test_predict_returns_no_failure_detected(
    prediction_service,
    model_router,
    machine_data,
):
    model_router.predict.return_value = pd.Series([0])
    model_router.predict_proba.return_value = pd.Series([0.05])

    result = prediction_service.predict(
        machine_data,
        "xgboost",
    )

    assert result["prediction"] == 0
    assert result["failure_probability"] == 0.05
    assert result["status"] == "no_failure_detected"


def test_predict_rejects_non_dataframe(
    prediction_service,
):
    with pytest.raises(PredictionServiceError):
        prediction_service.predict(
            {"Type": "M"},
            "random_forest",
        )


def test_predict_rejects_empty_dataframe(
    prediction_service,
):
    with pytest.raises(PredictionServiceError):
        prediction_service.predict(
            pd.DataFrame(),
            "random_forest",
        )


def test_predict_rejects_multiple_machines(
    prediction_service,
):
    data = pd.DataFrame(
        {
            "Type": ["M", "L"],
            "Air temperature [K]": [300.0, 301.0],
        }
    )

    with pytest.raises(PredictionServiceError):
        prediction_service.predict(data, "random_forest")


def test_predict_raises_error_when_router_fails(
    prediction_service,
    model_router,
    machine_data,
):
    model_router.predict.side_effect = ModelRouterError(
        "Prediction failed."
    )

    with pytest.raises(PredictionServiceError):
        prediction_service.predict(
            machine_data,
            "random_forest",
        )


def test_predict_rejects_invalid_prediction(
    prediction_service,
    model_router,
    machine_data,
):
    model_router.predict.return_value = pd.Series([2])
    model_router.predict_proba.return_value = pd.Series([0.5])

    with pytest.raises(PredictionServiceError):
        prediction_service.predict(
            machine_data,
            "random_forest",
        )


@pytest.mark.parametrize(
    "probability",
    [-0.1, 1.1],
)
def test_predict_rejects_invalid_probability(
    prediction_service,
    model_router,
    machine_data,
    probability,
):
    model_router.predict.return_value = pd.Series([0])
    model_router.predict_proba.return_value = pd.Series(
        [probability]
    )

    with pytest.raises(PredictionServiceError):
        prediction_service.predict(
            machine_data,
            "random_forest",
        )
