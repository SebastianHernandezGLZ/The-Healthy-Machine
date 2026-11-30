
"""Unit tests for the interactive prediction script."""

import pandas as pd
import pytest

from scripts import predict


class FakeModelRouter:
    """Simulate the model router for unit testing."""

    def __init__(
        self,
        models_directory,
        preprocessor_path,
    ):
        self.models_directory = models_directory
        self.preprocessor_path = preprocessor_path
        self.prediction_calls = []
        self.probability_calls = []

    def get_available_models(self):
        return [
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "xgboost",
        ]

    def predict(self, X, model_name):
        self.prediction_calls.append((X.copy(), model_name))
        return pd.Series([1], index=X.index)

    def predict_proba(self, X, model_name):
        self.probability_calls.append((X.copy(), model_name))
        return pd.Series([0.85], index=X.index)


def provide_machine_inputs(monkeypatch, values):
    """Replace interactive input with predefined values."""
    inputs = iter(values)
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))


def test_select_model_with_requested_model():
    """The requested model should be selected when available."""
    result = predict.select_model(
        ["logistic_regression", "xgboost"],
        "XGBOOST",
    )

    assert result == "xgboost"


def test_select_model_rejects_unavailable_model():
    """An unavailable model should raise an error."""
    with pytest.raises(ValueError, match="not available"):
        predict.select_model(
            ["logistic_regression", "xgboost"],
            "random_forest",
        )


def test_select_model_rejects_empty_model_list():
    """An empty model list should raise an error."""
    with pytest.raises(ValueError, match="No trained models"):
        predict.select_model([])


def test_select_model_interactively(monkeypatch):
    """The user should be able to select a model by menu number."""
    provide_machine_inputs(monkeypatch, ["2"])

    result = predict.select_model(
        ["logistic_regression", "xgboost"]
    )

    assert result == "xgboost"


def test_collect_machine_data_returns_expected_dataframe(monkeypatch):
    """Machine input should preserve the expected feature structure."""
    provide_machine_inputs(
        monkeypatch,
        ["M", "300.0", "310.0", "1500", "40.0", "120"],
    )

    result = predict.collect_machine_data()

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (1, 6)
    assert result.columns.tolist() == predict.INPUT_COLUMNS

    assert result.iloc[0]["Type"] == "M"
    assert result.iloc[0]["Air temperature [K]"] == 300.0
    assert result.iloc[0]["Process temperature [K]"] == 310.0
    assert result.iloc[0]["Rotational speed [rpm]"] == 1500.0
    assert result.iloc[0]["Torque [Nm]"] == 40.0
    assert result.iloc[0]["Tool wear [min]"] == 120.0


def test_collect_machine_data_normalizes_machine_type(monkeypatch):
    """Machine type should be converted to uppercase."""
    provide_machine_inputs(
        monkeypatch,
        ["h", "300", "310", "1500", "40", "120"],
    )

    result = predict.collect_machine_data()

    assert result.iloc[0]["Type"] == "H"


def test_collect_machine_data_rejects_invalid_machine_type(
    monkeypatch,
):
    """Invalid machine categories should raise an error."""
    provide_machine_inputs(
        monkeypatch,
        ["X"],
    )

    with pytest.raises(ValueError, match="Machine type"):
        predict.collect_machine_data()


def test_collect_machine_data_rejects_invalid_numeric_value(
    monkeypatch,
):
    """Non-numeric feature values should raise an error."""
    provide_machine_inputs(
        monkeypatch,
        ["L", "invalid"],
    )

    with pytest.raises(ValueError, match="valid number"):
        predict.collect_machine_data()


@pytest.mark.parametrize(
    "invalid_value",
    ["nan", "inf", "-inf"],
)
def test_collect_machine_data_rejects_non_finite_values(
    monkeypatch,
    invalid_value,
):
    """Non-finite numerical values should be rejected."""
    provide_machine_inputs(
        monkeypatch,
        ["L", invalid_value],
    )

    with pytest.raises(ValueError, match="finite number"):
        predict.collect_machine_data()


def test_run_prediction_returns_prediction_and_probability():
    """The prediction workflow should return both results."""
    router = FakeModelRouter("models", "preprocessor.joblib")

    machine_data = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500.0,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 120.0,
            }
        ]
    )

    result = predict.run_prediction(
        router,
        machine_data,
        "xgboost",
    )

    assert result == (1, 0.85)
    assert len(router.prediction_calls) == 1
    assert len(router.probability_calls) == 1

    assert router.prediction_calls[0][1] == "xgboost"
    assert router.probability_calls[0][1] == "xgboost"


def test_main_executes_prediction_workflow(monkeypatch):
    """The main function should complete the prediction workflow."""
    monkeypatch.setattr(
        predict,
        "ModelRouter",
        FakeModelRouter,
    )

    provide_machine_inputs(
        monkeypatch,
        ["1", "M", "300", "310", "1500", "40", "120"],
    )

    result = predict.main([])

    assert result == 0


def test_main_uses_requested_model(monkeypatch):
    """The command-line model argument should be respected."""
    monkeypatch.setattr(
        predict,
        "ModelRouter",
        FakeModelRouter,
    )

    provide_machine_inputs(
        monkeypatch,
        ["M", "300", "310", "1500", "40", "120"],
    )

    result = predict.main(["--model", "xgboost"])

    assert result == 0


def test_main_handles_unavailable_model(monkeypatch):
    """An unavailable model should produce a controlled error."""
    monkeypatch.setattr(
        predict,
        "ModelRouter",
        FakeModelRouter,
    )

    result = predict.main(["--model", "unknown_model"])

    assert result == 1


def test_main_handles_no_available_models(monkeypatch):
    """The workflow should stop if no trained models are available."""

    class EmptyModelRouter(FakeModelRouter):
        def get_available_models(self):
            return []

    monkeypatch.setattr(
        predict,
        "ModelRouter",
        EmptyModelRouter,
    )

    result = predict.main([])

    assert result == 1
