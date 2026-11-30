
"""Evaluate trained models and generate detailed evaluation artifacts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from src.data.loader import load_dataset
from src.data.validator import validate_dataset
from src.data.cleaner import clean_dataset
from src.data.splitter import split_dataset

from src.preprocessing.preprocessing_pipeline import (
    transform_with_pipeline,
)

from src.training.model_persistence import ModelPersistence
from src.evaluation.evaluator import ModelEvaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAMES = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost",
]

PREPROCESSOR_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "preprocessors"
    / "preprocessing_pipeline.joblib"
)

METRICS_DIRECTORY = PROJECT_ROOT / "artifacts" / "metrics"

CONFUSION_MATRIX_DIRECTORY = (
    METRICS_DIRECTORY / "confusion_matrices"
)

CLASSIFICATION_REPORT_DIRECTORY = (
    METRICS_DIRECTORY / "classification_reports"
)

ROC_DIRECTORY = METRICS_DIRECTORY / "roc_curves"

PRECISION_RECALL_DIRECTORY = (
    METRICS_DIRECTORY / "precision_recall_curves"
)


def prepare_test_data():
    """Load and preprocess the original test dataset."""
    dataset = load_dataset()

    validate_dataset(dataset)
    cleaned_dataset = clean_dataset(dataset)

    _, X_test, _, y_test = split_dataset(cleaned_dataset)

    preprocessing_pipeline = ModelPersistence.load_preprocessor(
        PREPROCESSOR_PATH
    )

    X_test_processed = transform_with_pipeline(
        X_test,
        preprocessing_pipeline,
    )

    return X_test_processed, y_test


def load_trained_models():
    """Load all previously trained models."""
    trained_models = {}

    for model_name in MODEL_NAMES:
        model_path = (
            PROJECT_ROOT
            / "models"
            / model_name
            / "model.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}. "
                "Run 'python -m scripts.train_models' first."
            )

        trained_models[model_name] = ModelPersistence.load_model(
            model_path
        )

    return trained_models


def evaluate_single_model(model, X_test, y_test):
    """Evaluate one model and retrieve positive-class probabilities."""
    evaluation = ModelEvaluator.evaluate_model(
        model,
        X_test,
        y_test,
    )

    probabilities = model.predict_proba(X_test)

    if not isinstance(probabilities, pd.DataFrame):
        raise ValueError(
            "Model probabilities must be returned as a DataFrame."
        )

    if 1 not in probabilities.columns:
        raise ValueError(
            "Model probabilities must contain the positive class (1)."
        )

    return evaluation, probabilities[1]


def save_confusion_matrix(model_name, matrix):
    """Save a model confusion matrix as CSV and PNG."""
    CONFUSION_MATRIX_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    matrix = np.asarray(matrix)

    if matrix.shape != (2, 2):
        raise ValueError(
            "Confusion matrix must have dimensions 2x2."
        )

    labels = ["No Failure", "Failure"]

    matrix_dataframe = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels],
    )

    csv_path = (
        CONFUSION_MATRIX_DIRECTORY
        / f"{model_name}_confusion_matrix.csv"
    )

    matrix_dataframe.to_csv(csv_path)

    figure, axis = plt.subplots(figsize=(6, 5))

    image = axis.imshow(matrix, interpolation="nearest")

    axis.set_title(f"Confusion Matrix - {model_name}")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")

    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(labels)
    axis.set_yticklabels(labels)

    figure.colorbar(image, ax=axis)

    threshold = matrix.max() / 2 if matrix.max() > 0 else 0

    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=12,
            )

    figure.tight_layout()

    image_path = (
        CONFUSION_MATRIX_DIRECTORY
        / f"{model_name}_confusion_matrix.png"
    )

    figure.savefig(image_path, dpi=300)
    plt.close(figure)

    return csv_path, image_path


def save_classification_report(model_name, report):
    """Save the classification report as JSON and CSV."""
    CLASSIFICATION_REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        CLASSIFICATION_REPORT_DIRECTORY
        / f"{model_name}_classification_report.json"
    )

    csv_path = (
        CLASSIFICATION_REPORT_DIRECTORY
        / f"{model_name}_classification_report.csv"
    )

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=float,
        )

    report_dataframe = pd.DataFrame(report).transpose()
    report_dataframe.to_csv(csv_path)

    return json_path, csv_path


def save_roc_curve(model_name, y_test, probabilities):
    """Generate and save the ROC curve for a model."""
    ROC_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_test,
        probabilities,
    )

    figure, axis = plt.subplots(figsize=(7, 5))

    axis.plot(
        false_positive_rate,
        true_positive_rate,
        label="ROC curve",
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    axis.set_title(f"ROC Curve - {model_name}")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.legend()
    axis.grid(alpha=0.3)

    figure.tight_layout()

    output_path = ROC_DIRECTORY / f"{model_name}_roc_curve.png"

    figure.savefig(output_path, dpi=300)
    plt.close(figure)

    return output_path


def save_precision_recall_curve(model_name, y_test, probabilities):
    """Generate and save the Precision-Recall curve."""
    PRECISION_RECALL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities,
    )

    average_precision = average_precision_score(
        y_test,
        probabilities,
    )

    figure, axis = plt.subplots(figsize=(7, 5))

    axis.plot(
        recall,
        precision,
        label=f"Average Precision = {average_precision:.4f}",
    )

    axis.set_title(f"Precision-Recall Curve - {model_name}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.legend()
    axis.grid(alpha=0.3)

    figure.tight_layout()

    output_path = (
        PRECISION_RECALL_DIRECTORY
        / f"{model_name}_precision_recall_curve.png"
    )

    figure.savefig(output_path, dpi=300)
    plt.close(figure)

    return output_path


def create_comparison_dataframe(evaluations):
    """Create a comparison table from model evaluation results."""
    comparison_columns = [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    comparison = pd.DataFrame(
        [
            {
                column: evaluation[column]
                for column in comparison_columns
            }
            for evaluation in evaluations
        ]
    )

    return comparison.sort_values(
        by="f1_score",
        ascending=False,
    ).reset_index(drop=True)


def save_comparison(comparison):
    """Save the model comparison table."""
    METRICS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = METRICS_DIRECTORY / "model_comparison.csv"

    comparison.to_csv(output_path, index=False)

    return output_path


def main():
    """Execute the complete model evaluation workflow."""
    print("\n" + "=" * 60)
    print("PREDICTIVE MAINTENANCE - MODEL EVALUATION")
    print("=" * 60)

    print("\n[1/5] Preparing test dataset...")
    X_test, y_test = prepare_test_data()

    print(f"Test samples: {len(X_test)}")

    print("\n[2/5] Loading trained models...")
    trained_models = load_trained_models()

    print(f"Models loaded: {len(trained_models)}")

    evaluations = []

    print("\n[3/5] Evaluating models...")

    for model_name, model in trained_models.items():
        print(f"\nEvaluating {model_name}...")

        evaluation, probabilities = evaluate_single_model(
            model,
            X_test,
            y_test,
        )

        evaluations.append(evaluation)

        print(
            f"Accuracy:  {evaluation['accuracy']:.4f}\n"
            f"Precision: {evaluation['precision']:.4f}\n"
            f"Recall:    {evaluation['recall']:.4f}\n"
            f"F1-score:  {evaluation['f1_score']:.4f}\n"
            f"ROC-AUC:   {evaluation['roc_auc']:.4f}"
        )

        print("\nConfusion matrix:")
        print(evaluation["confusion_matrix"])

        save_confusion_matrix(
            model_name,
            evaluation["confusion_matrix"],
        )

        save_classification_report(
            model_name,
            evaluation["classification_report"],
        )

        save_roc_curve(
            model_name,
            y_test,
            probabilities,
        )

        save_precision_recall_curve(
            model_name,
            y_test,
            probabilities,
        )

    print("\n[4/5] Creating model comparison...")
    comparison = create_comparison_dataframe(evaluations)

    print("\nMODEL COMPARISON")
    print("-" * 60)
    print(comparison.to_string(index=False))

    comparison_path = save_comparison(comparison)

    print("\n[5/5] Evaluation artifacts saved.")
    print(f"Comparison: {comparison_path}")
    print(f"Confusion matrices: {CONFUSION_MATRIX_DIRECTORY}")
    print(f"Classification reports: {CLASSIFICATION_REPORT_DIRECTORY}")
    print(f"ROC curves: {ROC_DIRECTORY}")
    print(f"Precision-Recall curves: {PRECISION_RECALL_DIRECTORY}")

    print("\n" + "=" * 60)
    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
