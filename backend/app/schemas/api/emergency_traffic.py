"""
PulseTraffic AI - Phase 2
Emergency Traffic Sensor Mapping API
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...services.emergency_traffic_service import (
    map_location_to_sensors
)


# ============================================================
# 1. API ROUTER
# ============================================================

router = APIRouter(
    prefix="/api/v1/emergency/traffic",
    tags=["Emergency Traffic Prediction"]
)


# ============================================================
# 2. REQUEST MODEL
# ============================================================

class SensorMappingRequest(BaseModel):
    """
    Request schema for mapping a location to traffic sensors.
    """

    latitude: float = Field(
        ...,
        ge=-90,
        le=90,
        description="Location latitude"
    )

    longitude: float = Field(
        ...,
        ge=-180,
        le=180,
        description="Location longitude"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of nearest sensors to return"
    )


# ============================================================
# 3. SENSOR MAPPING ENDPOINT
# ============================================================

@router.post("/map-sensor")
def map_sensor(request: SensorMappingRequest):
    """
    Map a geographical location to its nearest traffic sensors.
    """

    try:

        # Call sensor mapping service.
        result = map_location_to_sensors(
            latitude=request.latitude,
            longitude=request.longitude,
            top_k=request.top_k
        )

        return {
            "success": True,
            "message": "Sensor mapping completed successfully",
            **result
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Sensor mapping failed: {exc}"
        )