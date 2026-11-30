
"""Prediction endpoints."""

import pandas as pd

from fastapi import APIRouter, Depends, HTTPException, status

# Import the dependency provider that supplies the loaded ModelRouter instance
from src.api.dependencies.model_dependencies import get_model_router
# Import Pydantic request and response schemas for input validation and serialization
from src.api.schemas.prediction_schema import (
    PredictionRequest,
    PredictionResponse,
)
from src.inference.model_router import ModelRouter
# Import the prediction service and its domain error class
from src.services.prediction_service import (
    PredictionService,
    PredictionServiceError,
)


# Create a modular router to register prediction routes on the main app
router = APIRouter()


# Register an HTTP POST endpoint at "/predict" returning a validated PredictionResponse (HTTP 200)
@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
)
def predict_machine_failure(
    request: PredictionRequest,
    # Resolve and inject ModelRouter via FastAPI's dependency injection system
    model_router: ModelRouter = Depends(get_model_router),
) -> PredictionResponse:
    """Generate a machine failure prediction."""

    # Convert the single-row request payload into a DataFrame with exact training feature names
    machine_data = pd.DataFrame(
        [
            {
                "Type": request.machine_type,
                "Air temperature [K]": request.air_temperature,
                "Process temperature [K]": request.process_temperature,
                "Rotational speed [rpm]": request.rotational_speed,
                "Torque [Nm]": request.torque,
                "Tool wear [min]": request.tool_wear,
            }
        ]
    )

    # Instantiate the service layer with the model router
    prediction_service = PredictionService(model_router)

    try:
        # Run inference using the feature DataFrame and requested model identifier
        result = prediction_service.predict(
            X=machine_data,
            model_name=request.model_name,
        )

        # Unpack the result dictionary into a PredictionResponse schema instance
        return PredictionResponse(**result)

    # Translate domain-level prediction errors into an HTTP 400 Bad Request response
    except PredictionServiceError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error
