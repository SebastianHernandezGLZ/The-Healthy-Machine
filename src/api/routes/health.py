
"""Health check endpoint for the application API."""

# Import APIRouter to group modular route handlers before attaching them to the FastAPI app
from fastapi import APIRouter

# Instantiate a router that collects endpoint definitions for this module
router = APIRouter()


# Register an HTTP GET endpoint at "/health" for liveness and readiness checks
@router.get("/health")
def health_check() -> dict:
    """Return the current API health status."""
    # Return a JSON-serializable dictionary indicating the service is operational
    return {
        "status": "healthy",
        "message": "Predictive Maintenance API is running."
    }
