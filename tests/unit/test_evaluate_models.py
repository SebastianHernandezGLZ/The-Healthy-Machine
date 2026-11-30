
"""Unit tests for the model evaluation script."""

import numpy as np
import pandas as pd
import pytest

from scripts import evaluate_models


class FakeModel:
    """Simulate a trained model."""

    def predict_proba(self, X):
        return pd.DataFrame(
            {
                0: [0.9, 0.2, 0.7, 0.1],
                1: [0.1, 0.8, 0.3, 0.9],
            },
            index=X.index,
        )


def test_load_trained_models(monkeypatch, tmp_path):
    """All existing trained models should be loaded."""
    monkeypatch.setattr(
        evaluate_models,
        "PROJECT_ROOT",
        tmp_path,
    )

    for model_name in evaluate_models.MODEL_NAMES:
        model_directory = tmp_path / "models" / model_name
        model_directory.mkdir(parents=True)

        (model_directory / "model.joblib").touch()

    monkeypatch.setattr(
        evaluate_models.ModelPersistence,
        "load_model",
        lambda path: FakeModel(),
    )

    models = evaluate_models.load_trained_models()

    assert len(models) == 4
    assert set(models.keys()) == set(evaluate_models.MODEL_NAMES)


def test_load_trained_models_raises_error_when_model_is_missing(
    monkeypatch,
    tmp_path,
):
    """A missing model should raise a clear error."""
    monkeypatch.setattr(
        evaluate_models,
        "PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="Trained model not found"):
        evaluate_models.load_trained_models()


def test_evaluate_single_model_returns_metrics_and_probabilities(
    monkeypatch,
):
    """The evaluator should return metrics and positive probabilities."""
    expected_evaluation = {
        "model_name": "FakeModel",
        "accuracy": 0.75,
        "precision": 0.8,
        "recall": 0.8,
        "f1_score": 0.8,
        "roc_auc": 0.9,
        "confusion_matrix": np.array([[2, 0], [1, 1]]),
        "classification_report": {},
    }

    monkeypatch.setattr(
        evaluate_models.ModelEvaluator,
        "evaluate_model",
        lambda model, X, y: expected_evaluation,
    )

    X_test = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y_test = pd.Series([0, 1, 0, 1])

    evaluation, probabilities = (
        evaluate_models.evaluate_single_model(
            FakeModel(),
            X_test,
            y_test,
        )
    )

    assert evaluation["accuracy"] == 0.75

    np.testing.assert_array_equal(
        evaluation["confusion_matrix"],
        expected_evaluation["confusion_matrix"],
    )
    
    assert probabilities.tolist() == [0.1, 0.8, 0.3, 0.9]


def test_evaluate_single_model_rejects_invalid_probability_output(
    monkeypatch,
):
    """Probability output must be a DataFrame."""
    monkeypatch.setattr(
        evaluate_models.ModelEvaluator,
        "evaluate_model",
        lambda model, X, y: {},
    )

    class InvalidModel:
        def predict_proba(self, X):
            return np.array([[0.9, 0.1]])

    X_test = pd.DataFrame({"feature": [1]})
    y_test = pd.Series([0])

    with pytest.raises(ValueError, match="DataFrame"):
        evaluate_models.evaluate_single_model(
            InvalidModel(),
            X_test,
            y_test,
        )


def test_save_confusion_matrix_creates_files(
    monkeypatch,
    tmp_path,
):
    """The confusion matrix should be saved as CSV and PNG."""
    monkeypatch.setattr(
        evaluate_models,
        "CONFUSION_MATRIX_DIRECTORY",
        tmp_path,
    )

    matrix = np.array([
        [900, 66],
        [20, 14],
    ])

    csv_path, image_path = evaluate_models.save_confusion_matrix(
        "random_forest",
        matrix,
    )

    assert csv_path.exists()
    assert image_path.exists()

    saved_matrix = pd.read_csv(csv_path, index_col=0)

    assert saved_matrix.shape == (2, 2)
    assert saved_matrix.iloc[0, 0] == 900
    assert saved_matrix.iloc[1, 1] == 14


def test_save_confusion_matrix_rejects_invalid_dimensions(
    monkeypatch,
    tmp_path,
):
    """Only 2x2 confusion matrices should be accepted."""
    monkeypatch.setattr(
        evaluate_models,
        "CONFUSION_MATRIX_DIRECTORY",
        tmp_path,
    )

    with pytest.raises(ValueError, match="2x2"):
        evaluate_models.save_confusion_matrix(
            "random_forest",
            np.array([[1, 2, 3], [4, 5, 6]]),
        )


def test_save_classification_report_creates_files(
    monkeypatch,
    tmp_path,
):
    """The classification report should be saved in JSON and CSV."""
    monkeypatch.setattr(
        evaluate_models,
        "CLASSIFICATION_REPORT_DIRECTORY",
        tmp_path,
    )

    report = {
        "No Failure": {
            "precision": 0.98,
            "recall": 0.99,
            "f1-score": 0.985,
            "support": 100,
        },
        "Failure": {
            "precision": 0.80,
            "recall": 0.70,
            "f1-score": 0.75,
            "support": 10,
        },
    }

    json_path, csv_path = (
        evaluate_models.save_classification_report(
            "random_forest",
            report,
        )
    )

    assert json_path.exists()
    assert csv_path.exists()

    import json

    with json_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["Failure"]["precision"] == 0.80


def test_save_roc_curve_creates_image(monkeypatch, tmp_path):
    """The ROC curve should be saved as an image."""
    monkeypatch.setattr(
        evaluate_models,
        "ROC_DIRECTORY",
        tmp_path,
    )

    y_test = pd.Series([0, 1, 0, 1])
    probabilities = pd.Series([0.1, 0.8, 0.3, 0.9])

    output_path = evaluate_models.save_roc_curve(
        "random_forest",
        y_test,
        probabilities,
    )

    assert output_path.exists()
    assert output_path.suffix == ".png"


def test_save_precision_recall_curve_creates_image(
    monkeypatch,
    tmp_path,
):
    """The Precision-Recall curve should be saved as an image."""
    monkeypatch.setattr(
        evaluate_models,
        "PRECISION_RECALL_DIRECTORY",
        tmp_path,
    )

    y_test = pd.Series([0, 1, 0, 1])
    probabilities = pd.Series([0.1, 0.8, 0.3, 0.9])

    output_path = evaluate_models.save_precision_recall_curve(
        "random_forest",
        y_test,
        probabilities,
    )

    assert output_path.exists()
    assert output_path.suffix == ".png"


def test_create_comparison_dataframe_sorts_by_f1_score():
    """Models should be sorted from highest to lowest F1-score."""
    evaluations = [
        {
            "model_name": "logistic_regression",
            "accuracy": 0.85,
            "precision": 0.70,
            "recall": 0.60,
            "f1_score": 0.65,
            "roc_auc": 0.90,
        },
        {
            "model_name": "xgboost",
            "accuracy": 0.99,
            "precision": 0.95,
            "recall": 0.80,
            "f1_score": 0.87,
            "roc_auc": 0.98,
        },
    ]

    comparison = evaluate_models.create_comparison_dataframe(
        evaluations
    )

    assert comparison.iloc[0]["model_name"] == "xgboost"
    assert comparison.iloc[1]["model_name"] == "logistic_regression"
    assert comparison.iloc[0]["f1_score"] > comparison.iloc[1]["f1_score"]


def test_save_comparison_creates_csv(monkeypatch, tmp_path):
    """The comparison table should be saved as CSV."""
    monkeypatch.setattr(
        evaluate_models,
        "METRICS_DIRECTORY",
        tmp_path,
    )

    comparison = pd.DataFrame(
        [
            {
                "model_name": "xgboost",
                "accuracy": 0.99,
                "precision": 0.95,
                "recall": 0.80,
                "f1_score": 0.87,
                "roc_auc": 0.98,
            }
        ]
    )

    output_path = evaluate_models.save_comparison(comparison)

    assert output_path.exists()

    saved_comparison = pd.read_csv(output_path)

    assert saved_comparison.iloc[0]["model_name"] == "xgboost"


def test_main_executes_evaluation_workflow(monkeypatch):
    """The main function should evaluate all available models."""
    X_test = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y_test = pd.Series([0, 1, 0, 1])

    models = {
        model_name: FakeModel()
        for model_name in evaluate_models.MODEL_NAMES
    }

    monkeypatch.setattr(
        evaluate_models,
        "prepare_test_data",
        lambda: (X_test, y_test),
    )

    monkeypatch.setattr(
        evaluate_models,
        "load_trained_models",
        lambda: models,
    )

    def fake_evaluate_single_model(model, X, y):
        evaluation = {
            "model_name": "FakeModel",
            "accuracy": 0.9,
            "precision": 0.9,
            "recall": 0.9,
            "f1_score": 0.9,
            "roc_auc": 0.9,
            "confusion_matrix": np.array([[2, 0], [0, 2]]),
            "classification_report": {},
        }

        return evaluation, pd.Series(
            [0.1, 0.9, 0.2, 0.8],
            index=X.index,
        )

    monkeypatch.setattr(
        evaluate_models,
        "evaluate_single_model",
        fake_evaluate_single_model,
    )

    monkeypatch.setattr(
        evaluate_models,
        "save_confusion_matrix",
        lambda *args: None,
    )

    monkeypatch.setattr(
        evaluate_models,
        "save_classification_report",
        lambda *args: None,
    )

    monkeypatch.setattr(
        evaluate_models,
        "save_roc_curve",
        lambda *args: None,
    )

    monkeypatch.setattr(
        evaluate_models,
        "save_precision_recall_curve",
        lambda *args: None,
    )

    monkeypatch.setattr(
        evaluate_models,
        "save_comparison",
        lambda comparison: "comparison.csv",
    )

    result = evaluate_models.main()

    assert result is None
