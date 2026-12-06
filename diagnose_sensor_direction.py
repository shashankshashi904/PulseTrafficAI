"""
PulseTrafficAI - Local Road Direction Diagnostic
================================================

Purpose:
    Re-check direction compatibility for selected sensor-to-road
    candidates using the local tangent of each OSM edge near the sensor.

Why this diagnostic is needed:
    The current mapping code calculates bearing from the first to the
    last coordinate of an entire road edge. A long or curved road edge
    can have a different overall bearing from its local direction near
    the sensor. This script measures a short local segment around the
    sensor's nearest point on each candidate edge.

Important:
    - This script DOES NOT modify the mapping files.
    - It DOES NOT modify the OSM graph or Phase 1 model.
    - It is diagnostic only; its results must be reviewed before changing
      the production mapping algorithm.
"""

import math
from pathlib import Path

import geopandas as gpd
import networkx as nx
import osmnx as ox
import pandas as pd


# Resolve project root from the current working directory.
PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "OSM" / "Alameda"
SENSOR_FILE = PROJECT_ROOT / "data" / "raw" / "XTraffic" / "Alameda" / "sensors.csv"
GRAPH_FILE = DATA_DIR / "alameda_drive_network.graphml"
MAPPING_FILE = DATA_DIR / "sensor_road_mapping.csv"
CANDIDATES_FILE = DATA_DIR / "sensor_road_mapping_candidates.csv"
OUTPUT_FILE = DATA_DIR / "sensor_direction_diagnostic.csv"

# Use a short segment around the nearest point to estimate local direction.
# 10 metres on either side gives a 20-metre local tangent where possible.
LOCAL_OFFSET_METERS = 10.0


def bearing_degrees(point_a, point_b):
    """Calculate clockwise-from-north bearing between projected points."""
    dx = point_b.x - point_a.x
    dy = point_b.y - point_a.y
    if dx == 0 and dy == 0:
        return None
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def normalize_direction(value):
    """Normalize the sensor's direction label to a cardinal direction."""
    if pd.isna(value):
        return None
    text = str(value).strip().upper()
    aliases = {
        "NORTH": "N", "NORTHBOUND": "N",
        "SOUTH": "S", "SOUTHBOUND": "S",
        "EAST": "E", "EASTBOUND": "E",
        "WEST": "W", "WESTBOUND": "W",
    }
    return aliases.get(text, text if text in {"N", "S", "E", "W"} else None)


def compare_direction(direction, bearing):
    """Return the angular difference and the existing 45-degree status."""
    targets = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}
    if direction not in targets or bearing is None:
        return None, "UNKNOWN"
    difference = abs((bearing - targets[direction] + 180.0) % 360.0 - 180.0)
    return round(difference, 2), "MATCH" if difference <= 45.0 else "MISMATCH"


def local_edge_bearing(line, sensor_point):
    """Estimate directed local tangent bearing near the sensor projection."""
    if line is None or line.is_empty or line.length == 0:
        return None

    # Project the sensor point onto the candidate line to find the local
    # position along the edge, then sample on either side of that position.
    along_distance = line.project(sensor_point)
    before_distance = max(0.0, along_distance - LOCAL_OFFSET_METERS)
    after_distance = min(line.length, along_distance + LOCAL_OFFSET_METERS)

    # If the projection is at an endpoint, use the closest available local
    # segment rather than returning a zero-length bearing.
    if after_distance - before_distance < 0.1:
        if along_distance <= 0.1:
            after_distance = min(line.length, 20.0)
        else:
            before_distance = max(0.0, line.length - 20.0)

    before_point = line.interpolate(before_distance)
    after_point = line.interpolate(after_distance)
    return bearing_degrees(before_point, after_point)


def main():
    """Load existing mapping data and create a local-direction audit CSV."""
    required = [SENSOR_FILE, GRAPH_FILE, MAPPING_FILE, CANDIDATES_FILE]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Required input file(s) missing:\n" + "\n".join(missing))

    print("Loading sensor metadata, current mappings, candidates and OSM graph...")
    sensors = pd.read_csv(SENSOR_FILE).reset_index(drop=True)
    sensors.insert(0, "node_index", range(len(sensors)))
    mappings = pd.read_csv(MAPPING_FILE)
    candidates = pd.read_csv(CANDIDATES_FILE)

    graph = ox.load_graphml(GRAPH_FILE)
    _, edges = ox.graph_to_gdfs(graph, nodes=True, edges=True, fill_edge_geometry=True)
    edges = edges.reset_index()

    # Match the same edge-row indexing used by the mapping generator.
    if "osm_edge_row_id" not in candidates.columns:
        raise ValueError("Candidate CSV has no osm_edge_row_id column.")
    if "geometry" not in edges.columns:
        raise ValueError("Loaded OSM edge table has no geometry column.")

    metric_crs = edges.estimate_utm_crs()
    edges_metric = edges.to_crs(metric_crs).reset_index(drop=True)

    # The sensor points are transformed into the same metric CRS for local
    # projection onto each candidate road edge.
    sensor_gdf = gpd.GeoDataFrame(
        sensors.copy(),
        geometry=gpd.points_from_xy(sensors["Lng"], sensors["Lat"]),
        crs="EPSG:4326",
    ).to_crs(metric_crs)

    # Use the most relevant first five direction-mismatch sensors plus the
    # 20 largest-distance sensors from the current primary mapping.
    mismatch_ids = mappings.loc[
        mappings["direction_comparison"].eq("MISMATCH"), "node_index"
    ].head(5).tolist()
    outlier_ids = mappings.nlargest(20, "distance_m")["node_index"].tolist()
    inspect_ids = list(dict.fromkeys(mismatch_ids + outlier_ids))

    selected = candidates[candidates["node_index"].isin(inspect_ids)].copy()
    selected = selected.sort_values(["node_index", "candidate_rank"])

    rows = []
    for _, candidate in selected.iterrows():
        edge_id = int(candidate["osm_edge_row_id"])
        if edge_id < 0 or edge_id >= len(edges_metric):
            continue

        sensor_index = int(candidate["node_index"])
        road_geometry = edges_metric.iloc[edge_id].geometry
        sensor_point = sensor_gdf.iloc[sensor_index].geometry
        local_bearing = local_edge_bearing(road_geometry, sensor_point)
        direction = normalize_direction(candidate.get("Direction"))
        difference, local_status = compare_direction(direction, local_bearing)

        rows.append({
            "node_index": sensor_index,
            "station_id": candidate.get("station_id"),
            "Fwy": candidate.get("Fwy"),
            "sensor_direction": direction,
            "candidate_rank": candidate.get("candidate_rank"),
            "ref": candidate.get("ref"),
            "name": candidate.get("name"),
            "highway": candidate.get("highway"),
            "distance_m": candidate.get("distance_m"),
            "route_comparison": candidate.get("route_comparison"),
            "old_edge_bearing_degrees": candidate.get("edge_bearing_degrees"),
            "local_bearing_degrees": round(local_bearing, 2) if local_bearing is not None else None,
            "local_direction_difference_degrees": difference,
            "local_direction_comparison": local_status,
            "candidate_score": candidate.get("candidate_score"),
        })

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nDiagnostic completed. No existing mapping file was changed.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Sensors inspected: {len(inspect_ids)}")
    print(f"Candidate rows inspected: {len(result)}")
    print("\nTop candidate for each inspected sensor:")
    if not result.empty:
        top = result[result["candidate_rank"].eq(1)]
        columns = [
            "node_index", "Fwy", "sensor_direction", "ref", "name",
            "distance_m", "old_edge_bearing_degrees", "local_bearing_degrees",
            "local_direction_difference_degrees", "local_direction_comparison",
        ]
        print(top[columns].to_string(index=False))


if __name__ == "__main__":
    main()
