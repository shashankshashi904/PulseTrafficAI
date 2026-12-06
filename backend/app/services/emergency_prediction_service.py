"""Phase 2 emergency sensor-level traffic forecasting.

This service reuses the frozen Phase 1 IGSTGNN model. It does not retrain,
modify, or replace the Phase 1 model or its checkpoint.

Important data limitation:
The selected XTraffic test sample is fixed. Journey timestamps are used to
label the displayed timeline; they do not retrieve live or matching historical
traffic observations.

Clearance traffic remains explicitly unimplemented until a documented,
configurable recovery profile can be validated against suitable data.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import torch

from .prediction_service import (
    load_model,
    load_dataset_sample,
    load_sensors,
    prepare_history,
    inverse_transform_traffic,
    build_history_times,
    build_forecast_times,
    build_sensor_forecast,
)

SUPPORTED_LOCATIONS = {"Alameda"}
PREDICTION_HORIZON = 60
TIME_INTERVAL = 5
DATASET_SAMPLE_INDEX = 0


def validate_sensor_node(node: int, sensors, sensor_role: str) -> int:
    """Validate that a sensor node exists in the loaded XTraffic metadata."""
    try:
        node = int(node)
    except (TypeError, ValueError):
        raise ValueError(f"{sensor_role} sensor node must be an integer.")

    if node < 0 or node >= len(sensors):
        raise ValueError(
            f"{sensor_role} sensor node {node} is invalid. "
            f"Valid range: 0 to {len(sensors) - 1}."
        )

    return node


def build_emergency_sensor_data(
    role,
    node,
    sensors,
    historical_all,
    prediction_all,
    history_times,
    forecast_times,
):
    """Build one sensor's historical and forecast series using Phase 1 helpers."""
    return build_sensor_forecast(
        role=role,
        node=node,
        sensors=sensors,
        historical_values=historical_all[:, node],
        forecast_values=prediction_all[:, node],
        history_times=history_times,
        forecast_times=forecast_times,
    )


def build_segment_data(
    segment_name,
    start_role,
    end_role,
    start_sensor_data,
    end_sensor_data,
):
    """Return forecasts for the two endpoint sensors of a journey segment.

    These are sensor-level traffic forecasts. They are not road-route,
    travel-time, or route-connectivity predictions.
    """
    return {
        "segment": segment_name,
        "start": {
            "role": start_role,
            "sensor_node": start_sensor_data["sensor_node"],
            "station_id": start_sensor_data["station_id"],
            "sensor_name": start_sensor_data["sensor_name"],
            "street": start_sensor_data["street"],
        },
        "end": {
            "role": end_role,
            "sensor_node": end_sensor_data["sensor_node"],
            "station_id": end_sensor_data["station_id"],
            "sensor_name": end_sensor_data["sensor_name"],
            "street": end_sensor_data["street"],
        },
        "normal_traffic": {
            "status": "available",
            "source": "IGSTGNN Phase 1 model",
            "start_sensor": {
                "historical": start_sensor_data["historical"],
                "forecast": start_sensor_data["forecast"],
            },
            "end_sensor": {
                "historical": end_sensor_data["historical"],
                "forecast": end_sensor_data["forecast"],
            },
        },
        # Do not fabricate clearance values. A numerical simulation requires
        # an agreed traffic variable, intervention assumptions and validation.
        "clearance_traffic": {
            "status": "not_implemented",
            "source": None,
            "message": (
                "Clearance simulation is not calibrated or validated yet."
            ),
            "start_sensor": None,
            "end_sensor": None,
        },
    }


def predict_emergency_traffic(
    location: str,
    prediction_datetime: datetime,
    sensor_a: int,
    sensor_b: int,
    segment: str,
    sensor_c: int | None = None,
):
    """Run one network-wide inference and extract only the requested segment.

    A_to_B needs A and B only. B_to_C needs B and C; A is still included in
    the model response only when it is supplied by the caller.
    """
    if location not in SUPPORTED_LOCATIONS:
        raise ValueError(
            f"Unsupported location: {location}. "
            f"Supported locations: {sorted(SUPPORTED_LOCATIONS)}"
        )

    if segment not in {"A_to_B", "B_to_C"}:
        raise ValueError("segment must be A_to_B or B_to_C.")

    if segment == "B_to_C" and sensor_c is None:
        raise ValueError("Hospital sensor C is required for B_to_C prediction.")

    sensors = load_sensors(location)
    total_sensors = len(sensors)

    sensor_b = validate_sensor_node(sensor_b, sensors, "B - Accident")

    if segment == "A_to_B":
        sensor_a = validate_sensor_node(sensor_a, sensors, "A - Ambulance")
        if sensor_a == sensor_b:
            raise ValueError("Ambulance source A must differ from incident sensor B.")
    else:
        # During B_to_C, B is the journey start. The original ambulance
        # source sensor A is not needed to construct this segment.
        sensor_a = None
        sensor_c = validate_sensor_node(sensor_c, sensors, "C - Hospital")
        if sensor_b == sensor_c:
            raise ValueError("Incident sensor B must differ from hospital sensor C.")

    # Load the frozen Phase 1 normal-traffic model and its normalization stats.
    model_info = load_model(location=location, incident_enabled=False)
    model = model_info["model"]
    stats = model_info["stats"]

    # The project currently uses a fixed test sample for reproducibility.
    sample = load_dataset_sample(
        location=location,
        index=DATASET_SAMPLE_INDEX,
    )
    history_tensor = prepare_history(sample)

    # IGSTGNN predicts the complete sensor network in one inference pass.
    with torch.inference_mode():
        prediction = model(
            history_data=history_tensor,
            incident_data=None,
            sensor_data=None,
        )

    if prediction.ndim != 4:
        raise RuntimeError(
            f"Unexpected IGSTGNN output shape: {tuple(prediction.shape)}"
        )

    prediction_all = prediction[0, :, :, 0].detach().cpu().numpy()
    prediction_all = inverse_transform_traffic(prediction_all, stats)

    if not np.isfinite(prediction_all).all():
        raise RuntimeError("IGSTGNN produced NaN or Inf predictions.")

    # Convert historical values back to the original traffic scale as well.
    x_data = np.asarray(sample["x_data"], dtype=np.float32)
    historical_all = inverse_transform_traffic(x_data[:, :, 0], stats)

    if not np.isfinite(historical_all).all():
        raise RuntimeError("Historical traffic contains NaN or Inf.")

    # The incident/journey timestamp labels the timeline. It does not change
    # which fixed XTraffic test sample is loaded for model inference.
    history_times = build_history_times(
        prediction_datetime,
        points=12,
        interval_minutes=TIME_INTERVAL,
    )
    forecast_times = build_forecast_times(
        prediction_datetime,
        points=12,
        interval_minutes=TIME_INTERVAL,
    )

    requested_nodes = {}
    if segment == "A_to_B":
        requested_nodes = {
            "A": sensor_a,
            "B": sensor_b,
        }
    else:
        requested_nodes = {
            "B": sensor_b,
            "C": sensor_c,
        }

    # Extract only the sensors required for the current journey stage.
    sensor_data = {
        role: build_emergency_sensor_data(
            role,
            node,
            sensors,
            historical_all,
            prediction_all,
            history_times,
            forecast_times,
        )
        for role, node in requested_nodes.items()
    }

    if segment == "A_to_B":
        segment_data = build_segment_data(
            "A_to_B",
            "A - Ambulance",
            "B - Accident",
            sensor_data["A"],
            sensor_data["B"],
        )
    else:
        segment_data = build_segment_data(
            "B_to_C",
            "B - Accident",
            "C - Hospital",
            sensor_data["B"],
            sensor_data["C"],
        )

    return {
        "location": location,
        "journey_segment": segment,
        "emergency_prediction_time": prediction_datetime.isoformat(),
        "phase": "Phase 2",
        "model": "IGSTGNN",
        "model_source": "Phase 1 frozen model",
        "prediction_horizon_minutes": PREDICTION_HORIZON,
        "interval_minutes": TIME_INTERVAL,
        "dataset": {
            "name": "XTraffic",
            "sample_split": "test",
            "sample_index": DATASET_SAMPLE_INDEX,
            "warning": (
                "Fixed XTraffic test sample. The incident or journey "
                "timestamp labels the display timeline only; it does not "
                "select live or matching historical traffic."
            ),
        },
        "sensor_count": total_sensors,
        "points": sensor_data,
        "segment": segment_data,
        "traffic_clearance": {
            "status": "not_implemented",
            "is_simulation": True,
            "message": (
                "Clearance simulation requires a documented traffic-variable "
                "interpretation, configurable recovery profile and validation "
                "before numerical results are shown."
            ),
        },
    }
