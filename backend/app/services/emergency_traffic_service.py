"""PulseTraffic AI - Phase 2 emergency traffic sensor mapping service.

Maps a requested latitude/longitude to the nearest XTraffic sensors and enriches
those sensors with the reviewed OSM road association and human decision overlay.

Important:
- XTraffic node_index ordering is preserved (0..520).
- REVIEW sensors are never silently promoted to MATCHED.
- This module exposes approval metadata; the API/UI must obtain user approval
  before committing a REVIEW sensor to an emergency journey.
- Phase 1 prediction code and model node ordering are not modified.
"""

from functools import lru_cache
from pathlib import Path
import math
from typing import Any, Dict, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------------------------
# File location: <project>/backend/app/services/emergency_traffic_service.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data"

SENSOR_FILE = DATA_ROOT / "raw" / "XTraffic" / "Alameda" / "sensors.csv"
# Main artifacts directory
OSM_DIR = DATA_ROOT / "processed" / "OSM" / "Alameda"
# Validation artifacts directory
VALIDATION_DIR = OSM_DIR / "validation_v1"
# Main mapping files
MAPPING_FILE = OSM_DIR / "sensor_road_mapping.csv"
CANDIDATES_FILE = OSM_DIR / "sensor_road_mapping_candidates.csv"
# Sensor validation decisions
DECISIONS_FILE = VALIDATION_DIR / "sensor_validation_decisions.csv"

# ---------------------------------------------------------------------------
# 2. SMALL DATA NORMALIZATION HELPERS
# ---------------------------------------------------------------------------
def _clean(value: Any, default: Any = None) -> Any:
    """Convert pandas NaN/NA values to JSON-safe Python values."""
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    return value


def _as_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    value = _clean(value)
    if value is None:
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    value = _clean(value)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_text(value: Any, default: str = "") -> str:
    value = _clean(value)
    return default if value is None else str(value)


def _first_text(*values: Any) -> str:
    """Return the first non-empty, non-NaN text value."""
    for value in values:
        cleaned = _clean(value)
        if cleaned is not None and str(cleaned).strip():
            return str(cleaned).strip()
    return ""


# ---------------------------------------------------------------------------
# 3. LOAD THE THREE MAPPING INPUTS
# ---------------------------------------------------------------------------
def load_sensor_metadata() -> pd.DataFrame:
    """Load the original 521 XTraffic sensors without changing node ordering."""
    if not SENSOR_FILE.exists():
        raise FileNotFoundError(f"XTraffic sensor metadata not found: {SENSOR_FILE}")

    sensors = pd.read_csv(SENSOR_FILE)
    required = {"Lat", "Lng"}
    missing = required - set(sensors.columns)
    if missing:
        raise ValueError(f"Sensor metadata is missing required columns: {sorted(missing)}")

    # The original row position is the IGSTGNN node index. Do not sort/reset it.
    sensors = sensors.copy()
    sensors["Lat"] = pd.to_numeric(sensors["Lat"], errors="coerce")
    sensors["Lng"] = pd.to_numeric(sensors["Lng"], errors="coerce")
    sensors = sensors.dropna(subset=["Lat", "Lng"])
    sensors.index.name = "node_index"
    return sensors


@lru_cache(maxsize=1)
def _load_mapping_tables_cached(
    mapping_mtime: float,
    decisions_mtime: float,
    candidates_mtime: float,
):
    """Load mapping/decision/candidate CSVs once; mtimes invalidate the cache."""
    del mapping_mtime, decisions_mtime, candidates_mtime  # cache-key only

    if not MAPPING_FILE.exists():
        raise FileNotFoundError(f"OSM sensor mapping file not found: {MAPPING_FILE}")

    mapping = pd.read_csv(MAPPING_FILE)
    if "node_index" not in mapping.columns:
        raise ValueError("OSM mapping CSV must contain node_index.")
    mapping["node_index"] = pd.to_numeric(mapping["node_index"], errors="coerce")
    mapping = mapping.dropna(subset=["node_index"]).copy()
    mapping["node_index"] = mapping["node_index"].astype(int)
    mapping = mapping.drop_duplicates(subset=["node_index"], keep="first")
    mapping_by_node = mapping.set_index("node_index").to_dict(orient="index")

    decisions_by_node: Dict[int, Dict[str, Any]] = {}
    if DECISIONS_FILE.exists():
        decisions = pd.read_csv(DECISIONS_FILE)
        if "node_index" in decisions.columns:
            decisions["node_index"] = pd.to_numeric(decisions["node_index"], errors="coerce")
            decisions = decisions.dropna(subset=["node_index"])
            for _, row in decisions.iterrows():
                node = int(row["node_index"])
                decisions_by_node[node] = {
                    key: _clean(row.get(key))
                    for key in (
                        "action", "selected_candidate_rank", "confirmed_mapping_status",
                        "confirmed_carriageway", "google_maps_observation", "reviewer_notes",
                    )
                }

    candidates_by_node: Dict[int, list] = {}
    if CANDIDATES_FILE.exists():
        candidates = pd.read_csv(CANDIDATES_FILE)
        if {"node_index", "candidate_rank"}.issubset(candidates.columns):
            candidates["node_index"] = pd.to_numeric(candidates["node_index"], errors="coerce")
            candidates["candidate_rank"] = pd.to_numeric(candidates["candidate_rank"], errors="coerce")
            candidates = candidates.dropna(subset=["node_index", "candidate_rank"])
            candidates = candidates.sort_values(["node_index", "candidate_rank"])
            for node, group in candidates.groupby("node_index"):
                candidates_by_node[int(node)] = group.to_dict(orient="records")

    return mapping_by_node, decisions_by_node, candidates_by_node


def load_sensor_mapping_data():
    """Return mapping overlays, automatically refreshing when source CSVs change."""
    mtimes = []
    for path in (MAPPING_FILE, DECISIONS_FILE, CANDIDATES_FILE):
        mtimes.append(path.stat().st_mtime if path.exists() else 0.0)
    return _load_mapping_tables_cached(*mtimes)


# ---------------------------------------------------------------------------
# 4. DISTANCE AND SENSOR ENRICHMENT
# ---------------------------------------------------------------------------
def calculate_distance_km(latitude1, longitude1, latitude2, longitude2) -> float:
    """Calculate great-circle distance using the Haversine formula."""
    earth_radius_km = 6371.0
    lat1, lon1 = math.radians(float(latitude1)), math.radians(float(longitude1))
    lat2, lon2 = math.radians(float(latitude2)), math.radians(float(longitude2))
    delta_lat, delta_lon = lat2 - lat1, lon2 - lon1
    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    a = min(1.0, max(0.0, a))
    return earth_radius_km * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _candidate_summary(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Keep candidate details concise and JSON-safe for the API response."""
    fields = (
        "candidate_rank", "u", "v", "key", "osm_edge_row_id", "osmid", "ref",
        "name", "highway", "oneway", "length", "distance_m", "osm_route_ids",
        "route_comparison", "route_match_type", "inferred_route_id", "mapping_method",
        "mapping_confidence", "corridor_id", "carriageway_validation", "highway_category",
        "direction_comparison", "edge_bearing_degrees", "direction_difference_degrees",
        "candidate_score",
    )
    result = {field: _clean(candidate.get(field)) for field in fields if field in candidate}
    for key in ("candidate_rank", "osm_edge_row_id"):
        if key in result:
            result[key] = _as_int(result[key])
    for key in ("length", "distance_m", "edge_bearing_degrees", "direction_difference_degrees", "candidate_score"):
        if key in result:
            result[key] = _as_float(result[key])
    if "oneway" in result:
        result["oneway"] = _as_text(result["oneway"]).lower() in {"true", "1", "yes"}
    return result


def get_sensor_mapping_details(sensor_node: int) -> Dict[str, Any]:
    """Get OSM mapping and validation metadata for one original XTraffic node."""
    mapping_by_node, decisions_by_node, candidates_by_node = load_sensor_mapping_data()
    mapping = mapping_by_node.get(int(sensor_node))
    if mapping is None:
        raise ValueError(f"No OSM mapping row exists for sensor node {sensor_node}.")

    decision = decisions_by_node.get(int(sensor_node), {})
    raw_status = _as_text(mapping.get("mapping_status"), "REVIEW").upper()
    confirmed_status = _as_text(decision.get("confirmed_mapping_status"), raw_status).upper()
    # Only explicit MATCHED/REVIEW values are accepted from the decision file.
    effective_status = confirmed_status if confirmed_status in {"MATCHED", "REVIEW"} else raw_status
    action = _as_text(decision.get("action"), "NO_DECISION")

    rank = _as_int(decision.get("selected_candidate_rank"))
    candidate_rows = candidates_by_node.get(int(sensor_node), [])
    selected_candidate = None
    if rank is not None:
        selected_candidate = next(
            (row for row in candidate_rows if _as_int(row.get("candidate_rank")) == rank),
            None,
        )
    if selected_candidate is None:
        selected_candidate = mapping

    distance_m = _as_float(mapping.get("distance_m"))
    review_required = effective_status == "REVIEW"
    mapping_reason = _as_text(mapping.get("mapping_reason"))
    reviewer_notes = _as_text(decision.get("reviewer_notes"))
    carriageway = _as_text(decision.get("confirmed_carriageway"))
    road_name = _first_text(
        selected_candidate.get("name"), selected_candidate.get("ref"),
        mapping.get("name"), carriageway, mapping.get("Fwy")
    )
    road_class = _first_text(selected_candidate.get("highway"), mapping.get("highway"))

    if review_required:
        approval_message = (
            f"Sensor {sensor_node} has a REVIEW road association. "
            "The system proposes the displayed road association, but it is not field-verified. "
            "Approve this sensor substitution before using its traffic prediction."
        )
    else:
        approval_message = "Sensor road association passed the configured mapping checks."

    return {
        "mapping_status": effective_status,
        "source_mapping_status": raw_status,
        "validation_action": action,
        "selected_candidate_rank": rank if rank is not None else _as_int(mapping.get("candidate_rank")),
        "mapped_road_name": road_name,
        "mapped_road_class": road_class,
        "mapped_route": _first_text(
            selected_candidate.get("ref"), selected_candidate.get("inferred_route_id"),
            mapping.get("sensor_route_ids")
        ),
        "mapped_direction": _as_text(mapping.get("Direction")),
        "mapping_distance_m": round(distance_m, 2) if distance_m is not None else None,
        "route_comparison": _as_text(mapping.get("route_comparison")),
        "route_match_type": _as_text(mapping.get("route_match_type")),
        "direction_comparison": _as_text(mapping.get("direction_comparison")),
        "carriageway_validation": _as_text(mapping.get("carriageway_validation")),
        "confirmed_carriageway": carriageway,
        "mapping_method": _as_text(mapping.get("mapping_method")),
        "mapping_confidence": _as_text(mapping.get("mapping_confidence")),
        "mapping_reason": mapping_reason,
        "reviewer_notes": reviewer_notes,
        "google_maps_observation": _as_text(decision.get("google_maps_observation")),
        "approval_required": review_required,
        "approval_message": approval_message,
        "selected_osm_candidate": _candidate_summary(selected_candidate),
        "top_osm_candidates": [
            _candidate_summary(row) for row in candidate_rows[:5]
        ],
    }


# ---------------------------------------------------------------------------
# 5. LOCATION-TO-SENSOR MAPPING API SERVICE
# ---------------------------------------------------------------------------
def map_location_to_sensors(latitude, longitude, top_k=5):
    """Return nearest sensors enriched with OSM mapping and approval metadata."""
    latitude, longitude = float(latitude), float(longitude)
    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")
    if isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError("top_k must be at least 1.")
    top_k = min(int(top_k), 20)

    sensors = load_sensor_metadata()
    mapping_by_node, _, _ = load_sensor_mapping_data()

    # Do not silently change the original node IDs. Index == dataset node index.
    sensors["distance_km"] = sensors.apply(
        lambda row: calculate_distance_km(latitude, longitude, row["Lat"], row["Lng"]),
        axis=1,
    )
    nearest = sensors.sort_values("distance_km", ascending=True, kind="mergesort").head(top_k)

    candidates = []
    for node_index, row in nearest.iterrows():
        node = int(node_index)
        mapping_details = get_sensor_mapping_details(node)
        sensor_details = {
            "node": node,
            "node_index": node,
            "station_id": _as_text(row.get("station_id"), str(node)),
            "name": _as_text(row.get("Name"), f"Sensor {node}"),
            "road": _as_text(row.get("Fwy")),
            "city": _as_text(row.get("City")),
            "direction": _as_text(row.get("Direction")),
            "latitude": float(row["Lat"]),
            "longitude": float(row["Lng"]),
            "distance_km": round(float(row["distance_km"]), 3),
            **mapping_details,
        }
        candidates.append(sensor_details)

    selected_sensor = candidates[0] if candidates else None
    return {
        "requested_location": {"latitude": latitude, "longitude": longitude},
        "selected_sensor": selected_sensor,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "mapping_summary": {
            "total_sensors": len(sensors),
            "mapped_sensors": len(mapping_by_node),
            "matched_sensors": sum(
                1 for item in mapping_by_node.values()
                if _as_text(item.get("mapping_status")).upper() == "MATCHED"
            ),
            "review_sensors": sum(
                1 for item in mapping_by_node.values()
                if _as_text(item.get("mapping_status")).upper() == "REVIEW"
            ),
        },
        "approval_required": bool(selected_sensor and selected_sensor["approval_required"]),
        "approval_message": selected_sensor["approval_message"] if selected_sensor else None,
        "notice": (
            "REVIEW sensors are visibly flagged and require explicit user approval. "
            "This endpoint only proposes a sensor; it does not commit an approval or change journey state."
        ),
    }
