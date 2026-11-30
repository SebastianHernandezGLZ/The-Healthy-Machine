from src.models.implementations.decision_tree_model import (
    DecisionTreeModel,
)


"""Registry for available machine learning model implementations."""


from typing import Type 


from src.models.base.base_model import BaseModel
from src.models.implementations.logistic_regression_model import LogisticRegressionModel
from src.models.implementations.random_forest_model import RandomForestModel
from src.models.implementations.xgboost_model import XGBoostModel




class ModelRegistrationError(ValueError):
    """Raised when a model registration operation fails."""



class ModelRegistry:
    """Manage the available machine learning model implementations."""



    _models: dict[str, Type[BaseModel]] = {
        "logistic_regression": LogisticRegressionModel,
        "decision_tree": DecisionTreeModel,
        "random_forest": RandomForestModel,
        "xgboost": XGBoostModel,
    }


    @classmethod
    def register_model(
        cls,
        model_type: str,
        model_class: Type[BaseModel],
    ) -> None:
        """Register a model implementation."""


        if not isinstance(model_type, str) or not model_type.strip():
            raise ModelRegistrationError(
                "model_type must be a non-empty string."
            )


        normalized_type = model_type.strip().lower()


        if not isinstance(model_class, type) or not issubclass(
            model_class, BaseModel
        ):
            raise ModelRegistrationError(
                "model_class must inherit from BaseModel."
            )
        

        if normalized_type in cls._models:
            raise ModelRegistrationError(
                f"Model '{normalized_type}' is already registered."
            )
        

        cls._models[normalized_type] = model_class


    @classmethod
    def get_model_class(
        cls,
        model_type: str,
    ) -> Type [BaseModel]:
        """Return the implementation class for a model type."""


        if not isinstance(model_type, str) or not model_type.strip():
            raise ModelRegistrationError(
                "model_type must be a non-empty string."
            )

        
        normalized_type = model_type.strip().lower()


        model_class = cls._models.get(normalized_type)


        if model_class is None:
            raise ModelRegistrationError(
                f"Model '{normalized_type}' is not registered."
            )

        
        return model_class

    
    @classmethod
    def get_available_models(cls) -> list[str]:
        """Return the names of all registered models."""


        return sorted(cls._models.keys())

    
    @classmethod
    def is_registered(cls, model_type: str) -> bool:
        """Check whether a model type is registered."""


        if not isinstance(model_type, str) or not model_type.strip():
            return False

        
        normalized_type = model_type.strip().lower()


        return normalized_type in cls._models

    