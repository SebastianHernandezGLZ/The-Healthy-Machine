
"""Pydantic schemas for prediction requests and responses."""

from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class PredictionRequest(BaseModel):
    """Validate machine data submitted for prediction."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    machine_type: Literal["L", "M", "H"] = Field(
        description="Machine quality type."
    )

    air_temperature: float = Field(
        gt=0,
        description="Air temperature in Kelvin."
    )

    process_temperature: float = Field(
        gt=0,
        description="Process temperature in Kelvin."
    )

    rotational_speed: float = Field(
        gt=0,
        description="Rotational speed in RPM."
    )

    torque: float = Field(
        gt=0,
        description="Torque in Newton-meters."
    )

    tool_wear: float = Field(
        ge=0,
        description="Tool wear in minutes."
    )

    model_name: Literal[
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "xgboost",
    ] = Field(
        default="xgboost",
        description="Machine learning model selected for prediction."
    )


class PredictionResponse(BaseModel):
    """Represent the result of a machine failure prediction."""

    model_config = ConfigDict(extra="forbid")

    model_name: str

    prediction: Literal[0, 1]

    failure_probability: float = Field(
        ge=0,
        le=1,
    )

    status: Literal[
        "failure_detected",
        "no_failure_detected",
    ]
