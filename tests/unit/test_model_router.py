
"""Unit tests for the model routing module."""

import pandas as pd
import pytest

from src.inference.model_router import (
    ModelRouter,
    ModelRouterError,
)
from src.inference.predictor import Predictor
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
    """Create sample predictive maintenance data."""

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
def router_setup(
    tmp_path,
    sample_data,
    sample_targets,
):
    """Create saved model components and a model router."""

    models_directory = tmp_path / "models"
    model_directory = models_directory / "logistic_regression"
    model_directory.mkdir(parents=True)

    artifacts_directory = tmp_path / "artifacts" / "preprocessors"
    artifacts_directory.mkdir(parents=True)

    model_path = model_directory / "model.joblib"
    preprocessor_path = (
        artifacts_directory / "preprocessing_pipeline.joblib"
    )

    preprocessor = fit_preprocessing_pipeline(sample_data)

    processed_data = transform_with_pipeline(
        sample_data,
        preprocessor,
    )

    model = LogisticRegressionModel()
    model.train(processed_data, sample_targets)

    ModelPersistence.save_model(model, model_path)
    ModelPersistence.save_preprocessor(
        preprocessor,
        preprocessor_path,
    )

    router = ModelRouter(
        models_directory=models_directory,
        preprocessor_path=preprocessor_path,
    )

    return router, sample_data


def test_router_initializes(router_setup):
    """Test router initialization."""

    router, _ = router_setup

    assert isinstance(router, ModelRouter)
    assert router._predictors == {}


def test_router_lists_available_models(router_setup):
    """Test available model discovery."""

    router, _ = router_setup

    assert router.get_available_models() == [
        "logistic_regression"
    ]


def test_router_loads_model(router_setup):
    """Test that a saved model can be loaded."""

    router, _ = router_setup

    predictor = router.load_model("logistic_regression")

    assert isinstance(predictor, Predictor)
    assert predictor.model is not None
    assert predictor.model.is_trained is True


def test_router_reuses_loaded_model(router_setup):
    """Test that previously loaded predictors are reused."""

    router, _ = router_setup

    first_predictor = router.load_model("logistic_regression")
    second_predictor = router.load_model("logistic_regression")

    assert first_predictor is second_predictor


def test_router_generates_predictions(router_setup):
    """Test predictions through the router."""

    router, sample_data = router_setup

    predictions = router.predict(
        sample_data,
        "logistic_regression",
    )

    assert isinstance(predictions, pd.Series)
    assert len(predictions) == len(sample_data)
    assert set(predictions.unique()).issubset({0, 1})


def test_router_generates_probabilities(router_setup):
    """Test probability predictions through the router."""

    router, sample_data = router_setup

    probabilities = router.predict_proba(
        sample_data,
        "logistic_regression",
    )

    assert isinstance(probabilities, pd.Series)
    assert len(probabilities) == len(sample_data)
    assert probabilities.between(0, 1).all()


def test_router_rejects_unknown_model(router_setup):
    """Test rejection of unknown model identifiers."""

    router, _ = router_setup

    with pytest.raises(ModelRouterError, match="Unknown model"):
        router.load_model("unknown_model")


def test_router_rejects_non_string_model_name(router_setup):
    """Test rejection of invalid model name types."""

    router, _ = router_setup

    with pytest.raises(ModelRouterError, match="must be a string"):
        router.load_model(123)


def test_router_rejects_missing_model_file(tmp_path):
    """Test missing model file handling."""

    models_directory = tmp_path / "models"
    models_directory.mkdir()

    preprocessor_path = tmp_path / "preprocessor.joblib"

    router = ModelRouter(
        models_directory=models_directory,
        preprocessor_path=preprocessor_path,
    )

    with pytest.raises(ModelRouterError, match="Saved model not found"):
        router.load_model("logistic_regression")


def test_router_rejects_missing_preprocessor(router_setup):
    """Test missing preprocessor handling."""

    router, _ = router_setup
    router.preprocessor_path = (
        router.preprocessor_path.parent / "missing.joblib"
    )

    with pytest.raises(ModelRouterError, match="Preprocessor not found"):
        router.load_model("logistic_regression")
