
"""Factory for creating machine learning model instances."""

from src.models.base.base_model import BaseModel
from src.models.registry.model_registry import (
    ModelRegistry,
    ModelRegistrationError,
)


class ModelCreationError(ValueError):
    """Raised when a model cannot be created."""


class ModelFactory:
    """Centralize the creation of machine learning models."""

    @classmethod
    def create_model(
        cls,
        model_type: str,
        **kwargs,
    ) -> BaseModel:
        """Create a model instance based on its registered type."""

        if not isinstance(model_type, str) or not model_type.strip():
            raise ModelCreationError(
                "model_type must be a non-empty string."
            )

        normalized_type = model_type.strip().lower()

        try:
            model_class = ModelRegistry.get_model_class(normalized_type)

        except ModelRegistrationError as exc:
            available_models = ", ".join(
                ModelRegistry.get_available_models()
            )

            raise ModelCreationError(
                f"Unknown model type: '{normalized_type}'. "
                f"Available models: {available_models}."
            ) from exc

        try:
            model = model_class(**kwargs)   # **kwargs (keyword arguments) permite que una función acepte una cantidad variable de argumentos nombrados (pares clave=valor) que no estaban listados explícitamente en su firma.

        except (TypeError, ValueError) as exc:
            raise ModelCreationError(
                f"Failed to create model: '{normalized_type}'."
            ) from exc

        if not isinstance(model, BaseModel):
            raise ModelCreationError(
                "Model implementation must inherit from BaseModel."
            )

        return model
