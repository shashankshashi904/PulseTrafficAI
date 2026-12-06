"""
PulseTrafficAI Phase 2 - Integrated Emergency Prediction API.

Connects the active ambulance journey to:
1. Frozen Phase 1 IGSTGNN traffic prediction.
2. Phase 2 directed OSM route calculation.
3. Normal and clearance-scenario ETA.

Sensor IDs are always retrieved from SQLite.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .emergency import (
    get_connection,
    _request_or_404,
    _ambulance_or_404,
)

from ...services.emergency_facilitation_service import (
    EmergencyFacilitationService,
    EmergencyFacilitationError,
)


router = APIRouter(
    prefix="/api/v1/emergency",
    tags=["Emergency Traffic Prediction"],
)


# ---------------------------------------------------------
# Request schema
# ---------------------------------------------------------

class EmergencyPredictionRequest(BaseModel):

    ambulance_id: int = Field(..., ge=1)

    request_id: int = Field(..., ge=1)

    segment: str = Field(default="A_to_B")

    normal_speed_kmh: float = Field(..., gt=0)

    clearance_speed_kmh: float = Field(..., gt=0)


# ---------------------------------------------------------
# Timestamp validation
# ---------------------------------------------------------

def parse_journey_timestamp(value: str | None, label: str):

    if not value:
        raise HTTPException(
            status_code=409,
            detail=f"{label} timestamp is unavailable.",
        )

    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    except (TypeError, ValueError):

        raise HTTPException(
            status_code=500,
            detail=f"Stored {label} timestamp is invalid.",
        )


# ---------------------------------------------------------
# Integrated prediction endpoint
# ---------------------------------------------------------

@router.post("/predict-traffic")
def predict_emergency_traffic_api(
    request: EmergencyPredictionRequest,
):

    if request.segment not in {"A_to_B", "B_to_C"}:

        raise HTTPException(
            status_code=400,
            detail="segment must be A_to_B or B_to_C.",
        )

    if (
        request.clearance_speed_kmh
        < request.normal_speed_kmh
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Clearance speed must be greater than "
                "or equal to normal speed."
            ),
        )

    # -----------------------------------------------------
    # 1. Retrieve active journey from SQLite
    # -----------------------------------------------------

    with get_connection() as connection:

        ambulance = _ambulance_or_404(
            connection,
            request.ambulance_id,
        )

        incident = _request_or_404(
            connection,
            request.request_id,
        )

        if incident["status"] != "ASSIGNED":

            raise HTTPException(
                status_code=409,
                detail="This emergency request is no longer active.",
            )

        if incident["assigned_ambulance_id"] != request.ambulance_id:

            raise HTTPException(
                status_code=403,
                detail="This request belongs to another ambulance.",
            )

        if ambulance["duty_status"] != "BUSY":

            raise HTTPException(
                status_code=409,
                detail="Assigned ambulance is not BUSY.",
            )

        location = incident["location"]

        sensor_b = incident["sensor_node"]

        sensor_a = incident["source_sensor_node"]

        sensor_c = incident["hospital_sensor_node"]

        # -------------------------------------------------
        # A -> B validation
        # -------------------------------------------------

        if request.segment == "A_to_B":

            if incident["journey_stage"] != "ASSIGNED":

                raise HTTPException(
                    status_code=409,
                    detail=(
                        "A_to_B prediction is allowed only "
                        "before marking the incident reached."
                    ),
                )

            if sensor_a is None:

                raise HTTPException(
                    status_code=409,
                    detail="Save source sensor A before prediction.",
                )

            timeline_value = incident["created_at"]

        # -------------------------------------------------
        # B -> C validation
        # -------------------------------------------------

        else:

            if (
                incident["journey_stage"]
                != "TRANSPORTING_TO_HOSPITAL"
            ):

                raise HTTPException(
                    status_code=409,
                    detail=(
                        "B_to_C prediction is allowed only "
                        "after reaching the incident and "
                        "selecting hospital sensor C."
                    ),
                )

            if sensor_c is None:

                raise HTTPException(
                    status_code=409,
                    detail="Save hospital sensor C before prediction.",
                )

            timeline_value = incident[
                "hospital_journey_started_at"
            ]

    # -----------------------------------------------------
    # 2. Parse journey timestamp
    # -----------------------------------------------------

    prediction_datetime = parse_journey_timestamp(
        timeline_value,
        "incident"
        if request.segment == "A_to_B"
        else "hospital journey",
    )

    # -----------------------------------------------------
    # 3. Integrated Phase 1 + Phase 2 calculation
    # -----------------------------------------------------

    try:

        service = EmergencyFacilitationService()

        result = service.generate_emergency_facilitation(

            location=location,

            prediction_datetime=prediction_datetime,

            sensor_a=sensor_a,

            sensor_b=sensor_b,

            sensor_c=sensor_c,

            segment=request.segment,

            normal_speed_kmh=request.normal_speed_kmh,

            clearance_speed_kmh=request.clearance_speed_kmh,

        )

        result["journey"]["request_id"] = request.request_id

        result["journey"]["ambulance_id"] = request.ambulance_id

        return {
            "success": True,
            "message": "Emergency facilitation generated successfully.",
            "data": result,
        }

    except (ValueError, EmergencyFacilitationError) as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Emergency facilitation failed: {exc}",
        )