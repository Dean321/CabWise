"""Pune geospatial engine: real localities, OSRM road-network matrix, bearing & ETA math."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import requests

from cabwise.config import LOCALITIES_PATH, ROAD_MATRIX_PATH, TIME_PERIODS
from cabwise.models import Locality, RoadSegment

EARTH_RADIUS_KM = 6371.0088
OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving/{coords}"
# Pune urban average road circuity fallback (empirically ~1.34x straight-line in Pune)
DEFAULT_PUNE_CIRCUITY = 1.34
# Average off-peak base urban speed for fallback calibration (km/h)
DEFAULT_PUNE_BASE_SPEED_KMH = 26.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute compass bearing in degrees [0, 360) from point 1 to point 2."""
    if abs(lat1 - lat2) < 1e-9 and abs(lon1 - lon2) < 1e-9:
        return 0.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angular_difference_deg(bearing_a: float, bearing_b: float) -> float:
    """Smallest angular separation between two compass bearings in [0, 180]."""
    diff = abs(bearing_a - bearing_b) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


def directional_alignment_score(bearing_trip: float, bearing_pref: float) -> float:
    """Map angular alignment between trip heading and preferred heading to [0, 1].

    0 deg difference -> 1.00 (same direction)
    45 deg difference -> 0.85
    90 deg difference -> 0.50 (perpendicular)
    180 deg difference -> 0.00 (opposite direction)
    """
    angle_rad = math.radians(angular_difference_deg(bearing_trip, bearing_pref))
    return round(0.5 * (1.0 + math.cos(angle_rad)), 4)


def load_localities(path: Path = LOCALITIES_PATH) -> Dict[str, Locality]:
    """Load the 24 real Pune localities from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        item["locality_id"]: Locality(
            locality_id=item["locality_id"],
            name=item["name"],
            landmark=item["landmark"],
            zone=item["zone"],
            locality_type=item["locality_type"],
            lat=float(item["lat"]),
            lon=float(item["lon"]),
            return_demand={k: float(v) for k, v in item["return_demand"].items()},
            avg_pickup_demand_weight=float(item["avg_pickup_demand_weight"]),
            notes=item.get("notes", ""),
        )
        for item in raw
    }


def _build_calibrated_fallback_matrix(
    localities: Dict[str, Locality],
) -> Dict[str, Dict[str, RoadSegment]]:
    """Deterministic fallback road matrix using calibrated Pune circuity."""
    matrix: Dict[str, Dict[str, RoadSegment]] = {}
    for orig_id, orig in localities.items():
        matrix[orig_id] = {}
        for dest_id, dest in localities.items():
            if orig_id == dest_id:
                seg = RoadSegment(
                    origin_id=orig_id,
                    dest_id=dest_id,
                    road_distance_km=0.8,
                    base_duration_min=3.0,
                    haversine_km=0.0,
                    circuity_factor=1.0,
                    bearing_deg=0.0,
                    data_source="calibrated_circuity",
                )
            else:
                hav = haversine_km(orig.lat, orig.lon, dest.lat, dest.lon)
                road_km = round(max(1.0, hav * DEFAULT_PUNE_CIRCUITY), 2)
                base_min = round(max(3.5, (road_km / DEFAULT_PUNE_BASE_SPEED_KMH) * 60.0), 1)
                seg = RoadSegment(
                    origin_id=orig_id,
                    dest_id=dest_id,
                    road_distance_km=road_km,
                    base_duration_min=base_min,
                    haversine_km=round(hav, 2),
                    circuity_factor=DEFAULT_PUNE_CIRCUITY,
                    bearing_deg=round(initial_bearing_deg(orig.lat, orig.lon, dest.lat, dest.lon), 1),
                    data_source="calibrated_circuity",
                )
            matrix[orig_id][dest_id] = seg
    return matrix


def fetch_osrm_road_matrix(
    localities: Dict[str, Locality],
    save_path: Path = ROAD_MATRIX_PATH,
    timeout_sec: int = 20,
) -> Tuple[Dict[str, Dict[str, RoadSegment]], str]:
    """Fetch real OpenStreetMap driving distances & durations via OSRM Table API.

    Performs a single batch call for all N localities (N x N matrix). Falls back
    cleanly to calibrated Pune urban road circuity if offline or rate-limited.
    """
    loc_list: List[Locality] = list(localities.values())
    coords_str = ";".join(f"{loc.lon:.5f},{loc.lat:.5f}" for loc in loc_list)
    url = OSRM_TABLE_URL.format(coords=coords_str)

    try:
        resp = requests.get(
            url,
            params={"annotations": "distance,duration"},
            timeout=timeout_sec,
            headers={"User-Agent": "CabWise-Capstone-Pune/1.0"},
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") != "Ok":
            raise ValueError(f"OSRM returned status: {payload.get('code')}")

        distances = payload["distances"]
        durations = payload["durations"]
        matrix: Dict[str, Dict[str, RoadSegment]] = {}
        serialized: List[dict] = []

        for i, orig in enumerate(loc_list):
            matrix[orig.locality_id] = {}
            for j, dest in enumerate(loc_list):
                if i == j:
                    # Intra-locality average pickup/short-hop distance (~0.9 km, 3.5 min)
                    road_km = 0.9
                    base_min = 3.5
                    hav = 0.0
                    circ = 1.0
                    bearing = 0.0
                else:
                    hav = haversine_km(orig.lat, orig.lon, dest.lat, dest.lon)
                    dist_m = distances[i][j]
                    dur_s = durations[i][j]
                    if dist_m is None or dur_s is None or dist_m <= 0:
                        road_km = round(max(1.0, hav * DEFAULT_PUNE_CIRCUITY), 2)
                        base_min = round(max(3.5, (road_km / DEFAULT_PUNE_BASE_SPEED_KMH) * 60.0), 1)
                    else:
                        road_km = round(max(0.8, dist_m / 1000.0), 2)
                        # OSRM free-flow speeds slightly optimistic for Pune; add mild 1.15 urban baseline
                        base_min = round(max(3.5, (dur_s / 60.0) * 1.15), 1)
                    circ = round(road_km / hav, 3) if hav > 0.05 else 1.0
                    bearing = round(initial_bearing_deg(orig.lat, orig.lon, dest.lat, dest.lon), 1)

                seg = RoadSegment(
                    origin_id=orig.locality_id,
                    dest_id=dest.locality_id,
                    road_distance_km=road_km,
                    base_duration_min=base_min,
                    haversine_km=round(hav, 2),
                    circuity_factor=circ,
                    bearing_deg=bearing,
                    data_source="osrm_osm",
                )
                matrix[orig.locality_id][dest.locality_id] = seg
                serialized.append(seg.__dict__)

        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        return matrix, "osrm_osm"

    except Exception:
        matrix = _build_calibrated_fallback_matrix(localities)
        serialized = [
            seg.__dict__
            for row in matrix.values()
            for seg in row.values()
        ]
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        return matrix, "calibrated_circuity"


def load_road_matrix(
    localities: Dict[str, Locality],
    cache_path: Path = ROAD_MATRIX_PATH,
    fetch_if_missing: bool = True,
) -> Dict[str, Dict[str, RoadSegment]]:
    """Load cached Pune road-network matrix, optionally fetching from OSRM if absent."""
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        matrix: Dict[str, Dict[str, RoadSegment]] = {}
        for item in raw:
            seg = RoadSegment(**item)
            matrix.setdefault(seg.origin_id, {})[seg.dest_id] = seg
        # Ensure completeness
        if len(matrix) == len(localities):
            return matrix

    if fetch_if_missing:
        matrix, _ = fetch_osrm_road_matrix(localities, save_path=cache_path)
        return matrix
    return _build_calibrated_fallback_matrix(localities)


class PuneGeoGraph:
    """Fast cached geospatial query engine over Pune's road network."""

    def __init__(
        self,
        localities: Dict[str, Locality] | None = None,
        road_matrix: Dict[str, Dict[str, RoadSegment]] | None = None,
    ) -> None:
        self.localities = localities or load_localities()
        self.road_matrix = road_matrix or load_road_matrix(self.localities)

    def segment(self, origin_id: str, dest_id: str) -> RoadSegment:
        return self.road_matrix[origin_id][dest_id]

    def road_distance_km(self, origin_id: str, dest_id: str) -> float:
        return self.road_matrix[origin_id][dest_id].road_distance_km

    def estimate_travel_minutes(
        self,
        origin_id: str,
        dest_id: str,
        time_period: str = "midday",
        vehicle_category: str = "sedan_cab",
    ) -> float:
        """Traffic-adjusted road travel time in minutes."""
        seg = self.segment(origin_id, dest_id)
        congestion = TIME_PERIODS.get(time_period, TIME_PERIODS["midday"])["congestion_multiplier"]
        # Auto-rickshaws maneuver slightly faster in dense traffic, slightly slower on highways
        vehicle_factor = 0.96 if vehicle_category == "auto_rickshaw" else 1.0
        return round(max(2.5, seg.base_duration_min * congestion * vehicle_factor), 1)

    def bearing(self, origin_id: str, dest_id: str) -> float:
        return self.segment(origin_id, dest_id).bearing_deg

    def return_demand_prob(self, locality_id: str, time_period: str = "midday") -> float:
        loc = self.localities[locality_id]
        return loc.return_demand.get(time_period, 0.55)

    def data_source_summary(self) -> str:
        sample = next(iter(next(iter(self.road_matrix.values())).values()))
        return sample.data_source
