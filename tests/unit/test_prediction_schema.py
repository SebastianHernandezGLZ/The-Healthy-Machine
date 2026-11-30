
"""Unit tests for prediction API schemas."""

import pytest

from pydantic import ValidationError

from src.api.schemas.prediction_schema import (
    PredictionRequest,
    PredictionResponse,
)


@pytest.fixture
def valid_request_data():
    return {
        "machine_type": "M",
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": 1500.0,
        "torque": 40.0,
        "tool_wear": 100.0,
        "model_name": "xgboost",
    }


def test_prediction_request_accepts_valid_data(valid_request_data):
    request = PredictionRequest(**valid_request_data)

    assert request.machine_type == "M"
    assert request.model_name == "xgboost"


def test_prediction_request_uses_default_model(valid_request_data):
    valid_request_data.pop("model_name")

    request = PredictionRequest(**valid_request_data)

    assert request.model_name == "xgboost"


@pytest.mark.parametrize("machine_type", ["L", "M", "H"])
def test_prediction_request_accepts_valid_machine_types(
    valid_request_data,
    machine_type,
):
    valid_request_data["machine_type"] = machine_type

    request = PredictionRequest(**valid_request_data)

    assert request.machine_type == machine_type


def test_prediction_request_rejects_invalid_machine_type(
    valid_request_data,
):
    valid_request_data["machine_type"] = "X"

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request_data)


@pytest.mark.parametrize(
    "field",
    [
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
    ],
)
def test_prediction_request_rejects_non_positive_values(
    valid_request_data,
    field,
):
    valid_request_data[field] = 0

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request_data)


def test_prediction_request_rejects_negative_tool_wear(
    valid_request_data,
):
    valid_request_data["tool_wear"] = -1

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request_data)


def test_prediction_request_rejects_invalid_model(
    valid_request_data,
):
    valid_request_data["model_name"] = "unknown_model"

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request_data)


def test_prediction_request_rejects_extra_fields(
    valid_request_data,
):
    valid_request_data["unexpected_field"] = 123

    with pytest.raises(ValidationError):
        PredictionRequest(**valid_request_data)


def test_prediction_response_accepts_valid_data():
    response = PredictionResponse(
        model_name="xgboost",
        prediction=0,
        failure_probability=0.05,
        status="no_failure_detected",
    )

    assert response.prediction == 0
    assert response.failure_probability == 0.05


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_prediction_response_rejects_invalid_probability(probability):
    with pytest.raises(ValidationError):
        PredictionResponse(
            model_name="xgboost",
            prediction=0,
            failure_probability=probability,
            status="no_failure_detected",
        )


def test_prediction_response_rejects_invalid_status():
    with pytest.raises(ValidationError):
        PredictionResponse(
            model_name="xgboost",
            prediction=0,
            failure_probability=0.05,
            status="unknown",
        )
