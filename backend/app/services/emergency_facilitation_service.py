"""
PulseTrafficAI Phase 2 - Emergency Facilitation Integration Service.

Connects:
1. Frozen Phase 1 IGSTGNN traffic prediction.
2. Phase 2 directed OSM route calculation.
3. Phase 2 emergency ETA calculation.

Phase 1 model and checkpoint remain unchanged.

Clearance traffic is not presented as a validated prediction.
"""

import logging
import numpy as np

from datetime import datetime
from typing import Optional

from pyproj import Transformer

from backend.app.services.emergency_prediction_service import (
    predict_emergency_traffic,
)
from backend.app.services.prediction_service import load_sensors, get_sensor_street

from src.models.phase2.emergency_eta.road_network.route_service import (
    OSMRouteService,
)

from src.models.phase2.emergency_eta.eta.eta_service import (
    EmergencyETAService,
)


LOGGER = logging.getLogger(__name__)

def to_json_safe(value):
    """
    Recursively convert NumPy values into native Python
    values supported by JSON serialization.
    """

    # NumPy integer, float and boolean scalars
    if isinstance(value, np.generic):
        return value.item()

    # NumPy arrays
    if isinstance(value, np.ndarray):
        return value.tolist()

    # Dictionaries
    if isinstance(value, dict):
        return {
            str(key): to_json_safe(item)
            for key, item in value.items()
        }

    # Lists and tuples
    if isinstance(value, (list, tuple)):
        return [
            to_json_safe(item)
            for item in value
        ]

    return value


def _sensor_metadata(location: str, node: int) -> dict:
    """Return display metadata for an original XTraffic node index."""
    sensors = load_sensors(location)
    if node < 0 or node >= len(sensors):
        raise ValueError(f"Sensor node {node} is outside the {location} sensor metadata.")
    row = sensors.iloc[int(node)]

    def optional_float(value):
        try:
            number = float(value)
            return number if np.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    return {
        "node": int(node),
        "sensor_name": str(row.get("Name", f"Sensor {node}")),
        "station_id": str(row.get("station_id", node)),
        "street": str(get_sensor_street(sensors, int(node)) or ""),
        "latitude": optional_float(row.get("Lat")),
        "longitude": optional_float(row.get("Lng")),
    }


def _route_geometry_wgs84(route_geometry, route_service):
    """Convert projected OSM route coordinates to Leaflet-ready [lat, lon]."""
    if not route_geometry:
        return None
    try:
        source_crs = route_service.graph.graph.get("crs")
        if not source_crs:
            LOGGER.warning("OSM graph CRS unavailable; cannot transform route geometry for map display.")
            return None
        transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
        converted = []
        for x, y in route_geometry:
            longitude, latitude = transformer.transform(float(x), float(y))
            converted.append([float(latitude), float(longitude)])
        return converted if len(converted) >= 2 else None
    except Exception:
        LOGGER.exception("Failed to transform OSM route geometry to WGS84.")
        return None


class EmergencyFacilitationError(RuntimeError):
    """Raised when emergency facilitation integration fails."""


class EmergencyFacilitationService:

    def __init__(
        self,
        route_service: Optional[OSMRouteService] = None,
    ):

        # Load the OSM route service once and reuse it.
        self.route_service = route_service or OSMRouteService()

        # Reuse the same route service for ETA calculations.
        self.eta_service = EmergencyETAService(
            route_service=self.route_service
        )

        LOGGER.info(
            "Emergency facilitation service initialized."
        )

    # ---------------------------------------------------------
    # Main integration method
    # ---------------------------------------------------------

    def generate_emergency_facilitation(
        self,
        location: str,
        prediction_datetime: datetime,
        sensor_a: int,
        sensor_b: int,
        sensor_c: Optional[int],
        segment: str,
        normal_speed_kmh: float,
        clearance_speed_kmh: float,
        approved_review_nodes=None,
    ) -> dict:

        segment = segment.upper()

        if segment not in {"A_TO_B", "B_TO_C"}:
            raise EmergencyFacilitationError(
                "Segment must be A_TO_B or B_TO_C."
            )

        if segment == "A_TO_B":

            source_sensor = sensor_a
            destination_sensor = sensor_b

            prediction_segment = "A_to_B"

        else:

            if sensor_c is None:
                raise EmergencyFacilitationError(
                    "Hospital sensor C is required for B_TO_C."
                )

            source_sensor = sensor_b
            destination_sensor = sensor_c

            prediction_segment = "B_to_C"

        LOGGER.info(
            "Starting emergency facilitation: %s -> %s (%s)",
            source_sensor,
            destination_sensor,
            segment,
        )

        # -----------------------------------------------------
        # 1. Normal traffic prediction using frozen Phase 1
        # -----------------------------------------------------

        traffic_prediction = predict_emergency_traffic(
            location=location,
            prediction_datetime=prediction_datetime,
            sensor_a=sensor_a,
            sensor_b=sensor_b,
            sensor_c=sensor_c,
            segment=prediction_segment,
        )

        # -----------------------------------------------------
        # 2. Calculate directed OSM road distance
        # -----------------------------------------------------

        route_result = self.route_service.calculate_route(
            source_node=source_sensor,
            destination_node=destination_sensor,
            approved_review_nodes=approved_review_nodes,
        )

        # -----------------------------------------------------
        # 3. Calculate baseline normal and clearance ETA
        # -----------------------------------------------------

        eta_result = self.eta_service.calculate_segment_eta(
            source_sensor=source_sensor,
            destination_sensor=destination_sensor,
            segment=segment,
            normal_speed_kmh=normal_speed_kmh,
            clearance_speed_kmh=clearance_speed_kmh,
            approved_review_nodes=approved_review_nodes,
        )

        # -----------------------------------------------------
        # 4. Prepare map and endpoint sensor metadata
        # -----------------------------------------------------

        source_details = _sensor_metadata(location, int(source_sensor))
        destination_details = _sensor_metadata(location, int(destination_sensor))
        route_geometry_wgs84 = _route_geometry_wgs84(
            route_result.get("route_geometry"),
            self.route_service,
        )

        # -----------------------------------------------------
        # 5. Return integrated result
        # -----------------------------------------------------

        result = {
            "success": True,

            "location": location,

            "journey": {
                "segment": segment,
                "source_sensor": int(source_sensor),
                "destination_sensor": int(destination_sensor),
                "sensor_a": int(sensor_a),
                "sensor_b": int(sensor_b),
                "sensor_c": (
                    int(sensor_c)
                    if sensor_c is not None
                    else None
                ),
            },

            "traffic_prediction": traffic_prediction,

            "sensors": {
                "start": source_details,
                "end": destination_details,
            },

            "route": {
                "distance_m": route_result["distance_m"],
                "distance_km": route_result["distance_km"],
                "route_method": route_result["route_method"],
                "route_nodes": route_result["route_nodes"],
                "route_geometry": route_result["route_geometry"],
                "route_geometry_wgs84": route_geometry_wgs84,
                "source_mapping_status": (
                    route_result["source_mapping_status"]
                ),
                "destination_mapping_status": (
                    route_result["destination_mapping_status"]
                ),
            },

            "eta": eta_result,

            "clearance_prediction_status": (
                "NOT_CALIBRATED"
            ),

            "clearance_prediction_message": (
                "ETA clearance is a baseline scenario using the "
                "provided speed assumption. A validated traffic "
                "clearance graph is not available yet."
            ),

            "integration_status": "PARTIAL_READY",
        }

        LOGGER.info(
            "Emergency facilitation completed for %s.",
            segment,
        )

        return to_json_safe(result)