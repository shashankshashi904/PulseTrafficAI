"""PulseTraffic AI - emergency management and ambulance journey APIs.

Existing incident, ambulance, manual assignment and 120-second automatic
assignment behaviour is retained. New journey endpoints are documented inline.
"""
import asyncio
import sqlite3
import math
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...services.prediction_service import load_sensors, get_sensor_street
from ...services.emergency_traffic_service import get_sensor_mapping_details
from ...services.emergency_facilitation_service import EmergencyFacilitationService

router = APIRouter(prefix="/api/v1/emergency", tags=["Emergency Service"])

# AUTO ASSIGNMENT CONFIGURATION - deliberately retained from existing code.
AUTO_ASSIGN_AFTER_SECONDS = 120
AUTO_ASSIGN_CHECK_INTERVAL_SECONDS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "emergency.db"


def utc_now() -> str:
    """Return a timezone-aware UTC timestamp suitable for SQLite storage."""
    return datetime.now(timezone.utc).isoformat()


def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    """Create original tables and safely migrate journey columns in-place.

    Existing rows and tables are preserved. ALTER TABLE only adds missing
    columns, so the user's backed-up database is not recreated or discarded.
    """
    with get_connection() as connection:
        connection.executescript("""
        CREATE TABLE IF NOT EXISTS emergency_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_type TEXT NOT NULL,
            description TEXT NOT NULL,
            severity TEXT NOT NULL,
            location TEXT NOT NULL,
            sensor_node INTEGER NOT NULL,
            sensor_name TEXT NOT NULL,
            street TEXT,
            status TEXT NOT NULL DEFAULT 'PENDING',
            assigned_ambulance_id INTEGER,
            created_at TEXT NOT NULL,
            assigned_at TEXT
        );
        CREATE TABLE IF NOT EXISTS ambulances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            driver_name TEXT NOT NULL,
            vehicle_number TEXT NOT NULL UNIQUE,
            phone TEXT,
            duty_status TEXT NOT NULL DEFAULT 'OFF',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS emergency_assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id INTEGER NOT NULL,
            ambulance_id INTEGER NOT NULL,
            assignment_type TEXT NOT NULL DEFAULT 'DRIVER_ACCEPTED',
            assigned_at TEXT NOT NULL,
            FOREIGN KEY (request_id) REFERENCES emergency_requests(id),
            FOREIGN KEY (ambulance_id) REFERENCES ambulances(id)
        );
        CREATE TABLE IF NOT EXISTS sensor_mapping_approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id INTEGER NOT NULL,
            sensor_role TEXT NOT NULL CHECK(sensor_role IN ('A', 'B', 'C')),
            sensor_node INTEGER NOT NULL,
            mapping_status TEXT NOT NULL,
            selected_candidate_rank INTEGER,
            mapped_road_name TEXT,
            confirmed_carriageway TEXT,
            reviewer_notes TEXT,
            approval_text TEXT NOT NULL,
            approved_at TEXT NOT NULL,
            FOREIGN KEY (request_id) REFERENCES emergency_requests(id) ON DELETE CASCADE
        );
        """)
        existing = {row["name"] for row in connection.execute(
            "PRAGMA table_info(emergency_requests)"
        ).fetchall()}
        migrations = {
            "journey_stage": "TEXT NOT NULL DEFAULT 'NOT_STARTED'",
            "reached_incident_at": "TEXT",
            "hospital_journey_started_at": "TEXT",
            "completed_at": "TEXT",
            "source_sensor_node": "INTEGER",
            "hospital_sensor_node": "INTEGER",
        }
        for column, definition in migrations.items():
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE emergency_requests ADD COLUMN {column} {definition}"
                )


def get_sensor_details(location: str, sensor_node: int):
    sensors = load_sensors(location)
    if sensor_node not in sensors.index:
        raise HTTPException(404, "The selected sensor does not exist in this location.")
    row = sensors.loc[sensor_node]
    return {
        "sensor_name": str(row.get("Name", f"Sensor {sensor_node}")),
        "street": str(get_sensor_street(sensors, sensor_node) or ""),
    }


def _get_mapping_details_or_404(sensor_node: int):
    """Load the reviewed OSM association for an original XTraffic node."""
    try:
        return get_sensor_mapping_details(sensor_node)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))


def _require_mapping_approval(sensor_node: int, approve_review_mapping: bool):
    """Require explicit consent before a REVIEW sensor enters a journey."""
    details = _get_mapping_details_or_404(sensor_node)
    if details.get("mapping_status") == "REVIEW" and not approve_review_mapping:
        # FastAPI returns this structured detail to let the frontend build a
        # confirmation dialog showing the exact sensor and proposed road.
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SENSOR_MAPPING_APPROVAL_REQUIRED",
                "message": details.get("approval_message"),
                "sensor_node": sensor_node,
                "mapping_status": details.get("mapping_status"),
                "mapped_road_name": details.get("mapped_road_name"),
                "mapping_distance_m": details.get("mapping_distance_m"),
                "selected_candidate_rank": details.get("selected_candidate_rank"),
                "confirmed_carriageway": details.get("confirmed_carriageway"),
                "reviewer_notes": details.get("reviewer_notes"),
                "selected_osm_candidate": details.get("selected_osm_candidate"),
            },
        )
    return details


def _record_mapping_approval(connection, request_id: int, sensor_role: str,
                             sensor_node: int, details: dict):
    """Persist explicit REVIEW consent for the selected A/B/C journey sensor."""
    if details.get("mapping_status") != "REVIEW":
        return
    connection.execute(
        """INSERT INTO sensor_mapping_approvals
           (request_id, sensor_role, sensor_node, mapping_status,
            selected_candidate_rank, mapped_road_name, confirmed_carriageway,
            reviewer_notes, approval_text, approved_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (request_id, sensor_role, sensor_node, details.get("mapping_status"),
         details.get("selected_candidate_rank"), details.get("mapped_road_name"),
         details.get("confirmed_carriageway"), details.get("reviewer_notes"),
         "User explicitly approved use of this REVIEW sensor mapping.", utc_now()),
    )


def _ensure_review_sensor_approved(connection, request_id: int, sensor_role: str,
                                   sensor_node: int):
    """Guard journey transitions against legacy/unapproved REVIEW sensor use."""
    details = _get_mapping_details_or_404(sensor_node)
    if details.get("mapping_status") != "REVIEW":
        return details
    approval = connection.execute(
        """SELECT id FROM sensor_mapping_approvals
           WHERE request_id=? AND sensor_role=? AND sensor_node=?
           ORDER BY approved_at DESC LIMIT 1""",
        (request_id, sensor_role, sensor_node),
    ).fetchone()
    if approval is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "SENSOR_MAPPING_APPROVAL_REQUIRED",
                "message": details.get("approval_message"),
                "sensor_node": sensor_node,
                "sensor_role": sensor_role,
                "mapping_status": "REVIEW",
                "mapped_road_name": details.get("mapped_road_name"),
                "mapping_distance_m": details.get("mapping_distance_m"),
                "selected_candidate_rank": details.get("selected_candidate_rank"),
                "selected_osm_candidate": details.get("selected_osm_candidate"),
            },
        )
    return details


def _request_or_404(connection, request_id: int):
    row = connection.execute(
        "SELECT * FROM emergency_requests WHERE id = ?", (request_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Emergency request not found.")
    return row


def _ambulance_or_404(connection, ambulance_id: int):
    row = connection.execute(
        "SELECT * FROM ambulances WHERE id = ?", (ambulance_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Ambulance not found.")
    return row


def process_auto_assignments():
    """Assign oldest eligible pending incidents after exactly 120 seconds."""
    current_time = datetime.now(timezone.utc)
    with get_connection() as connection:
        pending = connection.execute(
            "SELECT * FROM emergency_requests WHERE status='PENDING' ORDER BY created_at ASC"
        ).fetchall()
        for request in pending:
            created = datetime.fromisoformat(request["created_at"].replace("Z", "+00:00"))
            if (current_time - created).total_seconds() < AUTO_ASSIGN_AFTER_SECONDS:
                continue
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT * FROM emergency_requests WHERE id=? AND status='PENDING'",
                (request["id"],),
            ).fetchone()
            if current is None:
                connection.commit()
                continue
            ambulance = connection.execute(
                "SELECT * FROM ambulances WHERE duty_status='ON' ORDER BY id LIMIT 1"
            ).fetchone()
            if ambulance is None:
                connection.commit()
                continue
            assigned_at = utc_now()
            connection.execute("""UPDATE emergency_requests
                SET status='ASSIGNED', assigned_ambulance_id=?, assigned_at=?,
                    journey_stage='ASSIGNED'
                WHERE id=?""", (ambulance["id"], assigned_at, request["id"]))
            connection.execute("UPDATE ambulances SET duty_status='BUSY' WHERE id=?", (ambulance["id"],))
            connection.execute("""INSERT INTO emergency_assignments
                (request_id, ambulance_id, assignment_type, assigned_at)
                VALUES (?, ?, 'AUTO_ASSIGNED', ?)""",
                (request["id"], ambulance["id"], assigned_at))
            connection.commit()
            print(f"[AUTO ASSIGNMENT] Request {request['id']} assigned to Ambulance {ambulance['id']}")


async def auto_assignment_worker():
    print("[AUTO ASSIGNMENT] Background worker started.")
    while True:
        try:
            process_auto_assignments()
        except Exception as error:
            print(f"[AUTO ASSIGNMENT ERROR] {error}")
        await asyncio.sleep(AUTO_ASSIGN_CHECK_INTERVAL_SECONDS)


class IncidentCreate(BaseModel):
    incident_type: str = Field(default="Road Accident", min_length=3, max_length=100)
    description: str = Field(min_length=5, max_length=1000)
    severity: str = Field(default="High")
    location: str = Field(default="Alameda")
    sensor_node: int = Field(ge=0)
    # Must be true only after the UI has displayed the REVIEW warning and the
    # user has explicitly accepted the proposed road association for sensor B.
    approve_review_mapping: bool = Field(default=False)


class AmbulanceCreate(BaseModel):
    driver_name: str = Field(min_length=2, max_length=100)
    vehicle_number: str = Field(min_length=2, max_length=30)
    phone: Optional[str] = Field(default=None, max_length=30)


class JourneySensorUpdate(BaseModel):
    sensor_node: int = Field(ge=0)
    # Explicit consent for REVIEW sensor mappings selected as A or C.
    approve_review_mapping: bool = Field(default=False)


class FacilitationRequest(BaseModel):
    ambulance_id: int = Field(gt=0)
    request_id: int = Field(gt=0)
    segment: str
    normal_speed_kmh: float = Field(default=30, gt=0, le=150)
    clearance_speed_kmh: float = Field(default=40, gt=0, le=150)


@router.post("/facilitate")
def generate_emergency_facilitation(payload: FacilitationRequest):
    """Return OSM distance and IGSTGNN-based journey facilitation for A-B or B-C."""
    segment = payload.segment.upper().strip()
    if segment not in {"A_TO_B", "B_TO_C"}:
        raise HTTPException(400, "segment must be A_TO_B or B_TO_C")

    with get_connection() as connection:
        request = _request_or_404(connection, payload.request_id)
        _ambulance_or_404(connection, payload.ambulance_id)

        if request["status"] != "ASSIGNED":
            raise HTTPException(409, "Emergency request is not currently assigned.")
        if int(request["assigned_ambulance_id"] or 0) != payload.ambulance_id:
            raise HTTPException(409, "Selected ambulance is not assigned to this request.")

        sensor_a = request["source_sensor_node"]
        sensor_b = request["sensor_node"]
        sensor_c = request["hospital_sensor_node"]

        if segment == "A_TO_B":
            if sensor_a is None:
                raise HTTPException(409, "Save source sensor A before generating A to B.")
            if request["journey_stage"] != "ASSIGNED":
                raise HTTPException(409, "A to B facilitation is only available before reaching the incident.")
            roles = ("A", "B")
        else:
            if sensor_c is None:
                raise HTTPException(409, "Save hospital sensor C before generating B to C.")
            if request["journey_stage"] != "TRANSPORTING_TO_HOSPITAL":
                raise HTTPException(409, "B to C facilitation is only available after hospital transport starts.")
            roles = ("B", "C")

        placeholders = ",".join("?" for _ in roles)
        approval_rows = connection.execute(
            f"SELECT sensor_node FROM sensor_mapping_approvals WHERE request_id=? AND sensor_role IN ({placeholders})",
            (payload.request_id, *roles),
        ).fetchall()
        approved_review_nodes = sorted({int(row["sensor_node"]) for row in approval_rows})

    try:
        service = EmergencyFacilitationService()
        result = service.generate_emergency_facilitation(
            location=request["location"],
            prediction_datetime=datetime.now(),
            sensor_a=int(sensor_a) if sensor_a is not None else None,
            sensor_b=int(sensor_b),
            sensor_c=int(sensor_c) if sensor_c is not None else None,
            segment=segment,
            normal_speed_kmh=payload.normal_speed_kmh,
            clearance_speed_kmh=payload.clearance_speed_kmh,
            approved_review_nodes=approved_review_nodes,
        )
        if hasattr(result, "model_dump"):
            result = result.model_dump()
        elif not isinstance(result, dict):
            result = dict(result)
        return {
            "request_id": payload.request_id,
            "ambulance_id": payload.ambulance_id,
            "segment": segment,
            "data": result,
            "clearance_prediction_status": result.get("clearance_prediction_status", "NOT_CALIBRATED"),
            "integration_status": result.get("integration_status", "PARTIAL_READY"),
        }
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc))
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Emergency facilitation failed: {exc}")


initialize_database()


@router.get("/health")
def emergency_health():
    return {"module": "Emergency Service", "status": "running", "database": "SQLite"}


@router.get("/locations")
def emergency_locations(location: str = "Alameda"):
    """Return sensor metadata without changing original XTraffic node IDs."""
    try:
        sensors = load_sensors(location)
        sensor_rows = []
        for index, row in sensors.iterrows():
            try:
                latitude = float(row.get("Lat"))
                if not math.isfinite(latitude):
                    latitude = None
            except (TypeError, ValueError):
                latitude = None
            try:
                longitude = float(row.get("Lng"))
                if not math.isfinite(longitude):
                    longitude = None
            except (TypeError, ValueError):
                longitude = None

            sensor_rows.append({
                "node": int(index),
                "station_id": str(row.get("station_id", index)),
                "name": str(row.get("Name", f"Sensor {index}")),
                "street": str(get_sensor_street(sensors, int(index)) or ""),
                "latitude": latitude,
                "longitude": longitude,
            })
        return {"location": location, "sensors": sensor_rows}
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc))


@router.post("/requests", status_code=201)
def create_emergency_request(request: IncidentCreate):
    if request.severity not in {"Low", "Medium", "High", "Critical"}:
        raise HTTPException(400, "Severity must be Low, Medium, High or Critical.")
    mapping_details = _require_mapping_approval(
        request.sensor_node, request.approve_review_mapping
    )
    sensor = get_sensor_details(request.location, request.sensor_node)
    created_at = utc_now()
    with get_connection() as connection:
        cursor = connection.execute("""INSERT INTO emergency_requests
            (incident_type, description, severity, location, sensor_node,
             sensor_name, street, status, created_at, journey_stage)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, 'NOT_STARTED')""",
            (request.incident_type, request.description, request.severity,
             request.location, request.sensor_node, sensor["sensor_name"],
             sensor["street"], created_at))
        request_id = cursor.lastrowid
        _record_mapping_approval(
            connection, request_id, "B", request.sensor_node, mapping_details
        )
    return {"message": "Emergency request created successfully.",
            "request_id": request_id, "status": "PENDING", "created_at": created_at,
            **request.model_dump(), **sensor, "sensor_mapping": mapping_details}


@router.get("/requests")
def list_emergency_requests():
    with get_connection() as connection:
        rows = connection.execute("""SELECT * FROM emergency_requests
            ORDER BY CASE status WHEN 'PENDING' THEN 0 WHEN 'ASSIGNED' THEN 1 ELSE 2 END, id DESC""").fetchall()
    return {"requests": [dict(row) for row in rows]}


@router.post("/ambulances", status_code=201)
def register_ambulance(ambulance: AmbulanceCreate):
    created_at = utc_now()
    try:
        with get_connection() as connection:
            cursor = connection.execute("""INSERT INTO ambulances
                (driver_name, vehicle_number, phone, duty_status, created_at)
                VALUES (?, ?, ?, 'OFF', ?)""",
                (ambulance.driver_name.strip(), ambulance.vehicle_number.strip().upper(), ambulance.phone, created_at))
            ambulance_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That vehicle number is already registered.")
    return {"message": "Ambulance registered successfully.", "ambulance_id": ambulance_id,
            "driver_name": ambulance.driver_name, "vehicle_number": ambulance.vehicle_number.upper(),
            "duty_status": "OFF"}


@router.get("/ambulances")
def list_ambulances():
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM ambulances ORDER BY id").fetchall()
    return {"ambulances": [dict(row) for row in rows]}


@router.get("/driver/ambulances")
def list_driver_ambulances():
    """Driver selector: return ON and BUSY only; OFF vehicles are excluded."""
    with get_connection() as connection:
        rows = connection.execute("""SELECT * FROM ambulances
            WHERE duty_status IN ('ON','BUSY') ORDER BY duty_status DESC, id""").fetchall()
    return {"ambulances": [dict(row) for row in rows]}


@router.patch("/ambulances/{ambulance_id}/duty")
def update_ambulance_duty(ambulance_id: int, duty_on: bool):
    with get_connection() as connection:
        ambulance = _ambulance_or_404(connection, ambulance_id)
        if ambulance["duty_status"] == "BUSY":
            raise HTTPException(409, "Ambulance is currently handling an emergency.")
        status = "ON" if duty_on else "OFF"
        connection.execute("UPDATE ambulances SET duty_status=? WHERE id=?", (status, ambulance_id))
    return {"ambulance_id": ambulance_id, "duty_status": status}


@router.post("/requests/{request_id}/accept")
def accept_emergency_request(request_id: int, ambulance_id: int):
    assigned_at = utc_now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        ambulance = _ambulance_or_404(connection, ambulance_id)
        if ambulance["duty_status"] != "ON":
            raise HTTPException(409, "Only available ON-duty ambulances can accept requests.")
        request = _request_or_404(connection, request_id)
        if request["status"] != "PENDING":
            raise HTTPException(409, "This request is no longer pending.")
        connection.execute("""UPDATE emergency_requests SET status='ASSIGNED',
            assigned_ambulance_id=?, assigned_at=?, journey_stage='ASSIGNED' WHERE id=?""",
            (ambulance_id, assigned_at, request_id))
        connection.execute("UPDATE ambulances SET duty_status='BUSY' WHERE id=?", (ambulance_id,))
        connection.execute("""INSERT INTO emergency_assignments
            (request_id, ambulance_id, assignment_type, assigned_at)
            VALUES (?, ?, 'DRIVER_ACCEPTED', ?)""", (request_id, ambulance_id, assigned_at))
    return {"message": "Emergency request assigned successfully.", "request_id": request_id,
            "ambulance_id": ambulance_id, "status": "ASSIGNED", "ambulance_status": "BUSY",
            "assigned_at": assigned_at}


@router.get("/ambulances/{ambulance_id}/active-incident")
def get_ambulance_active_incident(ambulance_id: int):
    """Return the active assigned incident, including locked incident sensor B."""
    with get_connection() as connection:
        ambulance = _ambulance_or_404(connection, ambulance_id)
        request = connection.execute("""SELECT * FROM emergency_requests
            WHERE assigned_ambulance_id=? AND status='ASSIGNED'
            ORDER BY assigned_at DESC LIMIT 1""", (ambulance_id,)).fetchone()
    if request is None:
        return {"ambulance": dict(ambulance), "has_incident": False,
                "message": "No incident assigned. Ambulance is available for assignment.", "incident": None}
    return {"ambulance": dict(ambulance), "has_incident": True,
            "message": "Active incident found.", "incident": dict(request)}


@router.patch("/requests/{request_id}/source")
def set_journey_source(request_id: int, update: JourneySensorUpdate):
    """Save driver-selected A sensor; B always remains the incident sensor."""
    with get_connection() as connection:
        request = _request_or_404(connection, request_id)
        if request["status"] != "ASSIGNED" or request["journey_stage"] != "ASSIGNED":
            raise HTTPException(409, "Source sensor can only be set before departure to the incident.")
        if request["sensor_node"] is not None:
            _ensure_review_sensor_approved(
                connection, request_id, "B", int(request["sensor_node"])
            )
        mapping_details = _require_mapping_approval(
            update.sensor_node, update.approve_review_mapping
        )
        details = get_sensor_details(request["location"], update.sensor_node)
        if update.sensor_node == request["sensor_node"]:
            raise HTTPException(400, "Source sensor A must differ from incident sensor B.")
        connection.execute("UPDATE emergency_requests SET source_sensor_node=? WHERE id=?",
                           (update.sensor_node, request_id))
        _record_mapping_approval(
            connection, request_id, "A", update.sensor_node, mapping_details
        )
    return {"request_id": request_id, "source_sensor_node": update.sensor_node,
            **details, "sensor_mapping": mapping_details}


@router.patch("/requests/{request_id}/reached")
def mark_reached_incident(request_id: int):
    """Driver manually confirms arrival at incident; unlocks hospital stage."""
    timestamp = utc_now()
    with get_connection() as connection:
        request = _request_or_404(connection, request_id)
        if request["status"] != "ASSIGNED" or request["journey_stage"] != "ASSIGNED":
            raise HTTPException(409, "Incident can only be marked reached from the assigned stage.")
        if request["source_sensor_node"] is None:
            raise HTTPException(409, "Select and save source sensor A before marking reached.")
        _ensure_review_sensor_approved(
            connection, request_id, "A", int(request["source_sensor_node"])
        )
        _ensure_review_sensor_approved(
            connection, request_id, "B", int(request["sensor_node"])
        )
        connection.execute("UPDATE emergency_requests SET journey_stage='REACHED_INCIDENT', reached_incident_at=? WHERE id=?",
                           (timestamp, request_id))
    return {"request_id": request_id, "journey_stage": "REACHED_INCIDENT", "reached_incident_at": timestamp,
            "incident_sensor_node": request["sensor_node"]}


@router.patch("/requests/{request_id}/hospital")
def set_hospital_sensor(request_id: int, update: JourneySensorUpdate):
    """Save driver-selected hospital C; incident B remains the locked source."""
    with get_connection() as connection:
        request = _request_or_404(connection, request_id)
        if request["journey_stage"] != "REACHED_INCIDENT" or request["status"] != "ASSIGNED":
            raise HTTPException(409, "Hospital can only be selected after marking incident reached.")
        _ensure_review_sensor_approved(
            connection, request_id, "B", int(request["sensor_node"])
        )
        mapping_details = _require_mapping_approval(
            update.sensor_node, update.approve_review_mapping
        )
        get_sensor_details(request["location"], update.sensor_node)
        if update.sensor_node == request["sensor_node"]:
            raise HTTPException(400, "Hospital sensor C must differ from incident sensor B.")
        connection.execute("""UPDATE emergency_requests SET hospital_sensor_node=?,
            journey_stage='TRANSPORTING_TO_HOSPITAL', hospital_journey_started_at=? WHERE id=?""",
            (update.sensor_node, utc_now(), request_id))
        _record_mapping_approval(
            connection, request_id, "C", update.sensor_node, mapping_details
        )
    return {"request_id": request_id, "source_sensor_node": request["sensor_node"],
            "hospital_sensor_node": update.sensor_node, "journey_stage": "TRANSPORTING_TO_HOSPITAL",
            "sensor_mapping": mapping_details}


@router.get("/requests/{request_id}/sensor-approvals")
def get_sensor_mapping_approvals(request_id: int):
    """Return persisted user consent records for journey sensors A, B and C."""
    with get_connection() as connection:
        _request_or_404(connection, request_id)
        rows = connection.execute(
            """SELECT sensor_role, sensor_node, mapping_status,
                      selected_candidate_rank, mapped_road_name,
                      confirmed_carriageway, reviewer_notes, approval_text, approved_at
               FROM sensor_mapping_approvals WHERE request_id=?
               ORDER BY id""",
            (request_id,),
        ).fetchall()
    return {"request_id": request_id, "approvals": [dict(row) for row in rows]}


@router.patch("/requests/{request_id}/complete")
def complete_emergency_journey(request_id: int):
    """Driver manually completes transport; closes request and releases ambulance."""
    completed_at = utc_now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        request = _request_or_404(connection, request_id)
        if request["status"] != "ASSIGNED" or request["journey_stage"] != "TRANSPORTING_TO_HOSPITAL":
            raise HTTPException(409, "Journey can only be completed after hospital transport starts.")
        ambulance_id = request["assigned_ambulance_id"]
        if request["hospital_sensor_node"] is not None:
            _ensure_review_sensor_approved(
                connection, request_id, "C", int(request["hospital_sensor_node"])
            )
        connection.execute("""UPDATE emergency_requests SET status='COMPLETED',
            journey_stage='COMPLETED', completed_at=? WHERE id=?""", (completed_at, request_id))
        connection.execute("UPDATE ambulances SET duty_status='ON' WHERE id=? AND duty_status='BUSY'", (ambulance_id,))
    return {"request_id": request_id, "status": "COMPLETED", "journey_stage": "COMPLETED",
            "ambulance_id": ambulance_id, "ambulance_status": "ON", "completed_at": completed_at}
