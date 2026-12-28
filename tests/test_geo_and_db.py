"""Tests for Pune geospatial graph, bearing math, SQLite schema, and SQL analytics views."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cabwise.config import DB_PATH
from cabwise.database import CabWiseDB
from cabwise.geo import (
    PuneGeoGraph,
    angular_difference_deg,
    directional_alignment_score,
    haversine_km,
)


def test_pune_geo_matrix_integrity() -> None:
    geo = PuneGeoGraph()
    assert len(geo.localities) == 24
    # All 24x24 pairs present and positive
    for orig in geo.localities:
        for dest in geo.localities:
            d = geo.road_distance_km(orig, dest)
            assert d > 0.0
    # Sanity check Kothrud -> Hinjawadi road distance is realistically 12–22 km
    kh = geo.road_distance_km("kothrud", "hinjawadi_p1")
    assert 12.0 <= kh <= 22.0
    # Straight-line distance must be <= road distance for distinct hubs
    orig, dest = geo.localities["kothrud"], geo.localities["hinjawadi_p1"]
    assert haversine_km(orig.lat, orig.lon, dest.lat, dest.lon) <= kh


def test_directional_alignment_math() -> None:
    assert angular_difference_deg(350.0, 10.0) == pytest.approx(20.0)
    assert directional_alignment_score(90.0, 90.0) == pytest.approx(1.0)
    assert directional_alignment_score(0.0, 180.0) == pytest.approx(0.0)
    assert directional_alignment_score(0.0, 90.0) == pytest.approx(0.5)


def test_sqlite_views_and_readonly_guard() -> None:
    assert DB_PATH.exists(), "Run scripts/build_pune_data.py before running DB tests."
    db = CabWiseDB(DB_PATH)

    # All 8 analytical views (including 2x2 factorial ablation views) must return non-empty results
    for view in (
        "vw_algorithm_comparison",
        "vw_cabwise_vs_baseline_delta",
        "vw_factorial_ablation",
        "vw_ablation_three_questions",
        "vw_destination_service_equity",
        "vw_corridor_performance",
        "vw_fare_compliance_audit",
        "vw_driver_economics_by_alignment",
    ):
        df = db.query_df(f"SELECT * FROM {view} LIMIT 5;")
        assert len(df) > 0, f"Expected rows in view {view}"

    # Read-only explorer must reject writes/DDL
    with pytest.raises(ValueError):
        db.query_df("DROP TABLE localities;")
    with pytest.raises(ValueError):
        db.query_df("DELETE FROM evaluation_runs;")
