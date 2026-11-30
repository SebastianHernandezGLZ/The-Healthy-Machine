
"""Main entry point for the FastAPI application."""

# Import the FastAPI class to instantiate the web application
from fastapi import FastAPI

# Import route handlers for health checks and ML predictions, aliasing them for clarity
from src.api.routes.health import router as health_router
from src.api.routes.predictions import router as predictions_router


# Initialize the FastAPI application with API metadata used for OpenAPI docs
app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Machine learning API for predictive maintenance "
        "using multiple classification models."
    ),
    # Semantic version identifier for the API
    version="1.0.0",
)

# Register health-check endpoints under the "Health" tag in the API schema
app.include_router(
    health_router,
    tags=["Health"],
)

# Register prediction endpoints under the "Predictions" tag in the API schema
app.include_router(
    predictions_router,
    tags=["Predictions"],
)
