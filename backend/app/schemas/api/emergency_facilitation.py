"""Integrated emergency traffic, OSM route and ETA API."""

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
)

from src.models.phase2.emergency_eta.road_network.route_service import (
    RouteServiceError,
)

router = APIRouter(
    prefix="/api/v1/emergency",
    tags=["Emergency Facilitation"],
)


class EmergencyFacilitationRequest(BaseModel):

    ambulance_id: int = Field(..., ge=1)
    request_id: int = Field(..., ge=1)

    segment: str = Field(
        default="A_TO_B",
        description="A_TO_B or B_TO_C",
    )

    normal_speed_kmh: float = Field(..., gt=0)
    clearance_speed_kmh: float = Field(..., gt=0)


def parse_timestamp(value: str, label: str) -> datetime:

    if not value:
        raise HTTPException(
            status_code=409,
            detail=f"{label} timestamp is unavailable.",
        )

    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid stored {label} timestamp.",
        )


@router.post("/facilitate")
def generate_emergency_facilitation(
    request: EmergencyFacilitationRequest,
):

    segment = request.segment.upper()

    if segment not in {"A_TO_B", "B_TO_C"}:
        raise HTTPException(
            status_code=400,
            detail="segment must be A_TO_B or B_TO_C.",
        )

    # -----------------------------------------------------
    # 1. Validate active ambulance and emergency request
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
                detail="Emergency request is not active.",
            )

        if incident["assigned_ambulance_id"] != request.ambulance_id:
            raise HTTPException(
                status_code=403,
                detail="Request is not assigned to this ambulance.",
            )

        if ambulance["duty_status"] != "BUSY":
            raise HTTPException(
                status_code=409,
                detail="Ambulance is not in BUSY status.",
            )

        location = incident["location"]

        sensor_a = incident["source_sensor_node"]
        sensor_b = incident["sensor_node"]
        sensor_c = incident["hospital_sensor_node"]

        # -------------------------------------------------
        # 2. Validate journey stage
        # -------------------------------------------------

        if segment == "A_TO_B":

            if incident["journey_stage"] != "ASSIGNED":
                raise HTTPException(
                    status_code=409,
                    detail="A_TO_B is available only before reaching the incident.",
                )

            if sensor_a is None:
                raise HTTPException(
                    status_code=409,
                    detail="Save ambulance source sensor A first.",
                )

            source_sensor = int(sensor_a)
            destination_sensor = int(sensor_b)

            timeline_value = incident["created_at"]

            required_roles = ("A", "B")

        else:

            if incident["journey_stage"] != "TRANSPORTING_TO_HOSPITAL":
                raise HTTPException(
                    status_code=409,
                    detail="B_TO_C is available only during hospital transport.",
                )

            if sensor_c is None:
                raise HTTPException(
                    status_code=409,
                    detail="Save hospital sensor C first.",
                )

            if sensor_a is None:
                raise HTTPException(
                    status_code=409,
                    detail="Ambulance source sensor A is missing.",
                )

            source_sensor = int(sensor_b)
            destination_sensor = int(sensor_c)

            timeline_value = incident["hospital_journey_started_at"]

            required_roles = ("B", "C")

        prediction_datetime = parse_timestamp(
            timeline_value,
            "Journey",
        )

        # -------------------------------------------------
        # 3. Retrieve explicit REVIEW mapping approvals
        # -------------------------------------------------

        placeholders = ",".join("?" for _ in required_roles)

        approval_rows = connection.execute(
            f"""
            SELECT sensor_node
            FROM sensor_mapping_approvals
            WHERE request_id = ?
              AND sensor_role IN ({placeholders})
            """,
            (request.request_id, *required_roles),
        ).fetchall()

        approved_review_nodes = {
            int(row["sensor_node"])
            for row in approval_rows
        }

    # -----------------------------------------------------
    # 4. Generate integrated traffic, route and ETA result
    # -----------------------------------------------------

    try:

        service = EmergencyFacilitationService()

        result = service.generate_emergency_facilitation(
            location=location,
            prediction_datetime=prediction_datetime,
            sensor_a=int(sensor_a),
            sensor_b=int(sensor_b),
            sensor_c=(
                int(sensor_c)
                if sensor_c is not None
                else None
            ),
            segment=segment,
            normal_speed_kmh=request.normal_speed_kmh,
            clearance_speed_kmh=request.clearance_speed_kmh,
            approved_review_nodes=approved_review_nodes,
        )

        result["journey"]["request_id"] = request.request_id
        result["journey"]["ambulance_id"] = request.ambulance_id

        result["eta_assumptions"] = {
            "normal_speed_kmh": request.normal_speed_kmh,
            "clearance_speed_kmh": request.clearance_speed_kmh,
            "source": "User-configured scenario assumptions",
        }

        return {
            "success": True,
            "message": "Emergency facilitation generated successfully.",
            "data": result,
        }

    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))

    except RouteServiceError as exc:
        raise HTTPException(422, detail=str(exc))

    except FileNotFoundError as exc:
        raise HTTPException(500, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            500,
            detail=f"Emergency facilitation failed: {exc}",
        )
