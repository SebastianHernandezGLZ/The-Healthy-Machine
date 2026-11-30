
"""Unit tests for model persistence."""

import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.models.implementations.logistic_regression_model import (
    LogisticRegressionModel,
)

from src.training.model_persistence import (
    ModelPersistence,
    ModelPersistenceError,
)


@pytest.fixture
def trained_model():
    """Create a trained Logistic Regression model."""

    X = pd.DataFrame({
        "feature_1": [1, 2, 3, 4, 5, 6],
        "feature_2": [6, 5, 4, 3, 2, 1],
    })

    y = pd.Series([0, 0, 0, 1, 1, 1])

    model = LogisticRegressionModel()
    model.train(X, y)

    return model


@pytest.fixture
def fitted_pipeline():
    """Create a fitted preprocessing pipeline."""

    X = pd.DataFrame({
        "feature_1": [1, 2, 3, 4, 5],
    })

    pipeline = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), ["feature_1"]),
        ]
    )

    pipeline.fit(X)

    return pipeline


def test_save_model(trained_model, tmp_path):
    """Test saving a trained model."""

    file_path = tmp_path / "models" / "model.joblib"

    result = ModelPersistence.save_model(
        trained_model,
        file_path,
    )

    assert result == file_path
    assert file_path.is_file()


def test_load_model(trained_model, tmp_path):
    """Test loading a previously saved model."""

    file_path = tmp_path / "model.joblib"

    ModelPersistence.save_model(
        trained_model,
        file_path,
    )

    loaded_model = ModelPersistence.load_model(file_path)

    assert isinstance(loaded_model, LogisticRegressionModel)
    assert loaded_model.is_trained
    assert loaded_model.get_model_name() == "Logistic Regression"


def test_save_model_rejects_untrained_model(tmp_path):
    """Test that untrained models cannot be saved."""

    model = LogisticRegressionModel()

    with pytest.raises(ModelPersistenceError):
        ModelPersistence.save_model(
            model,
            tmp_path / "model.joblib",
        )


def test_save_model_rejects_invalid_object(tmp_path):
    """Test that invalid model objects are rejected."""

    with pytest.raises(ModelPersistenceError):
        ModelPersistence.save_model(
            "invalid_model",
            tmp_path / "model.joblib",
        )


def test_load_model_rejects_missing_file(tmp_path):
    """Test loading a model from a nonexistent path."""

    with pytest.raises(ModelPersistenceError):
        ModelPersistence.load_model(
            tmp_path / "missing.joblib"
        )


def test_save_preprocessor(fitted_pipeline, tmp_path):
    """Test saving a fitted preprocessing pipeline."""

    file_path = tmp_path / "preprocessor.joblib"

    result = ModelPersistence.save_preprocessor(
        fitted_pipeline,
        file_path,
    )

    assert result == file_path
    assert file_path.is_file()


def test_load_preprocessor(fitted_pipeline, tmp_path):
    """Test loading a previously saved preprocessing pipeline."""

    file_path = tmp_path / "preprocessor.joblib"

    ModelPersistence.save_preprocessor(
        fitted_pipeline,
        file_path,
    )

    loaded_pipeline = ModelPersistence.load_preprocessor(
        file_path
    )

    assert isinstance(loaded_pipeline, ColumnTransformer)
    assert hasattr(loaded_pipeline, "transformers_")

    X = pd.DataFrame({"feature_1": [10, 20]})
    transformed = loaded_pipeline.transform(X)

    assert transformed.shape == (2, 1)


def test_save_preprocessor_rejects_unfitted_pipeline(tmp_path):
    """Test that unfitted preprocessing pipelines cannot be saved."""

    pipeline = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), ["feature_1"]),
        ]
    )

    with pytest.raises(ModelPersistenceError):
        ModelPersistence.save_preprocessor(
            pipeline,
            tmp_path / "preprocessor.joblib",
        )


def test_load_preprocessor_rejects_missing_file(tmp_path):
    """Test loading a preprocessing pipeline from a nonexistent path."""

    with pytest.raises(ModelPersistenceError):
        ModelPersistence.load_preprocessor(
            tmp_path / "missing.joblib"
        )
