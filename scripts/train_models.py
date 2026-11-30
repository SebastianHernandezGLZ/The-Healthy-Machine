
"""Run the complete model training, evaluation, and persistence workflow."""

from pathlib import Path

from src.data.loader import load_dataset
from src.data.validator import validate_dataset
from src.data.cleaner import clean_dataset
from src.data.splitter import split_dataset

from src.preprocessing.preprocessing_pipeline import (
    fit_preprocessing_pipeline,
    transform_with_pipeline,
)

from src.training.train_all import ModelTrainingPipeline
from src.training.model_persistence import ModelPersistence


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    print("\n" + "=" * 60)
    print("PREDICTIVE MAINTENANCE - MODEL TRAINING")
    print("=" * 60)

    print("\n[1/7] Loading dataset...")
    dataset = load_dataset()
    print(
        f"Dataset loaded: {dataset.shape[0]} rows, "
        f"{dataset.shape[1]} columns"
    )

    print("\n[2/7] Validating and cleaning dataset...")
    validate_dataset(dataset)
    cleaned_dataset = clean_dataset(dataset)
    print(f"Dataset ready: {cleaned_dataset.shape[0]} rows")

    print("\n[3/7] Splitting dataset...")
    X_train, X_test, y_train, y_test = split_dataset(cleaned_dataset)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    print("\n[4/7] Fitting preprocessing pipeline...")
    preprocessing_pipeline = fit_preprocessing_pipeline(X_train)

    X_train_processed = transform_with_pipeline(
        X_train,
        preprocessing_pipeline,
    )
    X_test_processed = transform_with_pipeline(
        X_test,
        preprocessing_pipeline,
    )

    print(f"Original features: {X_train.shape[1]}")
    print(f"Processed features: {X_train_processed.shape[1]}")

    print("\n[5/7] Training and evaluating models...")
    training_results = ModelTrainingPipeline.train_all_models(
        X_train=X_train_processed,
        y_train=y_train,
        X_test=X_test_processed,
        y_test=y_test,
    )

    comparison = training_results["comparison"]
    trained_models = training_results["models"]
    best_model = training_results["best_model"]

    print("\nMODEL COMPARISON")
    print("-" * 60)
    print(comparison.to_string(index=False))

    print("\nBEST MODEL")
    print("-" * 60)
    print(f"Model: {best_model.get_model_name()}")
    print("Training status: Trained")

    print("\n[6/7] Saving trained models and preprocessor...")

    for model in trained_models:
        model_name = model.get_model_name().lower().replace(" ", "_")
        model_path = (
            PROJECT_ROOT
            / "models"
            / model_name
            / "model.joblib"
        )

        saved_path = ModelPersistence.save_model(
            model,
            model_path,
        )
        print(f"Saved {model.get_model_name()}: {saved_path}")

    preprocessor_path = (
        PROJECT_ROOT
        / "artifacts"
        / "preprocessors"
        / "preprocessing_pipeline.joblib"
    )

    saved_preprocessor = ModelPersistence.save_preprocessor(
        preprocessing_pipeline,
        preprocessor_path,
    )
    print(f"Saved preprocessing pipeline: {saved_preprocessor}")

    print("\n[7/7] Saving evaluation metrics...")

    metrics_path = (
        PROJECT_ROOT
        / "artifacts"
        / "metrics"
        / "model_comparison.csv"
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(metrics_path, index=False)

    print(f"Saved model comparison: {metrics_path}")

    print("\n" + "=" * 60)
    print("TRAINING WORKFLOW COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
