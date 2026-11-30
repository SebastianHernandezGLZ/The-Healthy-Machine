
"""Integration tests for the prediction API."""

import pytest

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.dependencies.model_dependencies import get_model_router


@pytest.fixture
def client():
    """Create a test client for the API."""

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_prediction_payload():
    """Return valid machine data for prediction."""

    return {
        "machine_type": "M",
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": 1500.0,
        "torque": 40.0,
        "tool_wear": 100.0,
        "model_name": "xgboost",
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint_with_real_models(
    client,
    valid_prediction_payload,
):
    response = client.post(
        "/predict",
        json=valid_prediction_payload,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == "xgboost"
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["failure_probability"] <= 1.0
    assert result["status"] in (
        "failure_detected",
        "no_failure_detected",
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    ],
)
def test_prediction_endpoint_supports_all_models(
    client,
    valid_prediction_payload,
    model_name,
):
    valid_prediction_payload["model_name"] = model_name

    response = client.post(
        "/predict",
        json=valid_prediction_payload,
    )

    assert response.status_code == 200
    assert response.json()["model_name"] == model_name


def test_prediction_endpoint_rejects_invalid_machine_type(
    client,
    valid_prediction_payload,
):
    valid_prediction_payload["machine_type"] = "X"

    response = client.post(
        "/predict",
        json=valid_prediction_payload,
    )

    assert response.status_code == 422


def test_prediction_endpoint_rejects_missing_fields(client):
    response = client.post(
        "/predict",
        json={
            "machine_type": "M",
            "air_temperature": 300.0,
        },
    )

    assert response.status_code == 422


def test_prediction_endpoint_rejects_invalid_model(
    client,
    valid_prediction_payload,
):
    valid_prediction_payload["model_name"] = "unknown_model"

    response = client.post(
        "/predict",
        json=valid_prediction_payload,
    )

    assert response.status_code == 422


def test_prediction_endpoint_rejects_extra_fields(
    client,
    valid_prediction_payload,
):
    valid_prediction_payload["unexpected_field"] = 123

    response = client.post(
        "/predict",
        json=valid_prediction_payload,
    )

    assert response.status_code == 422
