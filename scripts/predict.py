
"""Run interactive predictive maintenance inference from the terminal."""

import argparse
import math
from pathlib import Path

import pandas as pd

from src.inference.model_router import ModelRouter, ModelRouterError


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIRECTORY = PROJECT_ROOT / "models"

PREPROCESSOR_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "preprocessors"
    / "preprocessing_pipeline.joblib"
)

INPUT_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def parse_arguments(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict machine failure using a trained model."
    )

    parser.add_argument(
        "--model",
        type=str,
        help="Model to use for prediction.",
    )

    return parser.parse_args(argv)


def select_model(available_models, requested_model=None):
    """Select a model from the available trained models."""
    if not available_models:
        raise ValueError(
            "No trained models were found. "
            "Run 'python -m scripts.train_models' first."
        )

    if requested_model:
        model_name = requested_model.strip().lower()

        if model_name not in available_models:
            raise ValueError(
                f"Model '{model_name}' is not available. "
                f"Available models: {', '.join(available_models)}"
            )

        return model_name

    print("\nAVAILABLE MODELS")
    print("-" * 40)

    for index, model_name in enumerate(available_models, start=1):
        print(f"{index}. {model_name}")

    while True:
        selection = input("\nSelect a model: ").strip()

        try:
            selected_index = int(selection) - 1

            if 0 <= selected_index < len(available_models):
                return available_models[selected_index]

        except ValueError:
            pass

        print("Invalid selection. Please enter a valid number.")


def collect_machine_data():
    """Collect and validate machine information from the user."""
    print("\nMACHINE INFORMATION")
    print("-" * 40)

    machine_type = input(
        "Machine type (L, M, H): "
    ).strip().upper()

    if machine_type not in {"L", "M", "H"}:
        raise ValueError("Machine type must be L, M, or H.")

    numeric_features = {
        "Air temperature [K]": "Air temperature (K): ",
        "Process temperature [K]": "Process temperature (K): ",
        "Rotational speed [rpm]": "Rotational speed (rpm): ",
        "Torque [Nm]": "Torque (Nm): ",
        "Tool wear [min]": "Tool wear (min): ",
    }

    machine_data = {"Type": machine_type}

    for column, prompt in numeric_features.items():
        value = input(prompt).strip()

        try:
            numeric_value = float(value)
        except ValueError as error:
            raise ValueError(
                f"'{column}' must be a valid number."
            ) from error

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"'{column}' must be a finite number."
            )

        machine_data[column] = numeric_value

    return pd.DataFrame(
        [machine_data],
        columns=INPUT_COLUMNS,
    )


def run_prediction(router, machine_data, model_name):
    """Generate and display a machine failure prediction."""
    prediction = router.predict(machine_data, model_name)
    probability = router.predict_proba(machine_data, model_name)

    predicted_failure = int(prediction.iloc[0])
    failure_probability = float(probability.iloc[0])

    print("\nPREDICTION RESULTS")
    print("=" * 40)
    print(f"Selected model: {model_name}")

    if predicted_failure == 1:
        print("Prediction: Potential machine failure detected.")
    else:
        print("Prediction: No machine failure predicted.")

    print(
        f"Estimated failure probability: "
        f"{failure_probability * 100:.2f}%"
    )

    print("=" * 40)

    return predicted_failure, failure_probability


def main(argv=None):
    """Execute the interactive prediction workflow."""
    print("\n" + "=" * 50)
    print("PREDICTIVE MAINTENANCE - MACHINE INFERENCE")
    print("=" * 50)

    try:
        arguments = parse_arguments(argv)

        router = ModelRouter(
            models_directory=MODELS_DIRECTORY,
            preprocessor_path=PREPROCESSOR_PATH,
        )

        available_models = router.get_available_models()

        model_name = select_model(
            available_models,
            arguments.model,
        )

        machine_data = collect_machine_data()

        run_prediction(
            router,
            machine_data,
            model_name,
        )

        return 0

    except (ValueError, ModelRouterError) as error:
        print(f"\nError: {error}")
        return 1

    except KeyboardInterrupt:
        print("\nPrediction cancelled by user.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
