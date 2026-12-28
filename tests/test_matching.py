"""Unit tests for Baseline, CabWise Greedy, and CabWise Hungarian Batch Matching."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cabwise.config import MatchWeights
from cabwise.geo import PuneGeoGraph
from cabwise.matching import match_batch_fleet, match_single_request
from cabwise.models import Driver, RideRequest
from cabwise.simulator import build_flagship_demo_presets


def test_flagship_kothrud_to_hinjawadi_example() -> None:
    """Verify the exact motivating case from the CabWise proposal:
    - Baseline picks nearest Kothrud driver Rajesh (who prefers Central/Kothrud).
    - Baseline with Rapido-style incentive still picks Rajesh but adds legal upfront incentive.
    - CabWise picks Hinjawadi-aligned driver Sandeep (lower empty return, higher compatibility, ₹0 extra).
    """
    geo = PuneGeoGraph()
    preset = build_flagship_demo_presets(geo)["kothrud_to_hinjawadi"]
    req = preset["request"]
    drivers = preset["drivers"]

    base_off = match_single_request(
        req, drivers, geo, algorithm="baseline_nearest", allow_fallback_incentive=False
    )
    base_on = match_single_request(
        req, drivers, geo, algorithm="baseline_nearest", allow_fallback_incentive=True
    )
    cw_res = match_single_request(req, drivers, geo, algorithm="cabwise_greedy")

    assert base_off.selected is not None
    assert base_on.selected is not None
    assert cw_res.selected is not None
    assert base_off.selected.driver.driver_id == "DRV-A1"  # Rajesh in Kothrud
    assert base_on.selected.driver.driver_id == "DRV-A1"   # Same nearest driver, Rapido-style incentive
    assert base_on.selected.fare_breakdown.upfront_fallback_incentive_inr > 0.0
    assert base_on.selected.driver_acceptance_prob > base_off.selected.driver_acceptance_prob
    assert base_on.selected.total_empty_km == base_off.selected.total_empty_km
    assert cw_res.selected.driver.driver_id == "DRV-A2"    # Sandeep headed to Hinjawadi
    assert cw_res.selected.preference_compatibility_score > base_off.selected.preference_compatibility_score
    assert cw_res.selected.total_empty_km < base_off.selected.total_empty_km
    assert cw_res.selected.fare_breakdown.upfront_fallback_incentive_inr == 0.0
    assert cw_res.selected.fare_breakdown.is_compliant is True


def test_fallback_transparency_when_no_compatible_driver_exists() -> None:
    """When no driver prefers Katraj late at night, CabWise displays capped upfront return-assist."""
    geo = PuneGeoGraph()
    preset = build_flagship_demo_presets(geo)["station_to_katraj_fallback"]
    req = preset["request"]
    drivers = preset["drivers"]

    cw_res = match_single_request(
        req, drivers, geo, algorithm="cabwise_greedy", allow_fallback_incentive=True
    )
    assert cw_res.selected is not None
    assert cw_res.selected.requires_fallback_incentive is True
    assert cw_res.selected.fare_breakdown.upfront_fallback_incentive_inr > 0.0
    assert cw_res.selected.fare_breakdown.is_compliant is True
    assert cw_res.selected.fare_breakdown.effective_multiplier <= 1.50


def test_end_of_shift_return_alignment() -> None:
    """CabWise prioritizes an end-of-shift driver returning home to Kharadi."""
    geo = PuneGeoGraph()
    preset = build_flagship_demo_presets(geo)["swargate_to_kharadi_eos"]
    cw_res = match_single_request(
        preset["request"], preset["drivers"], geo, algorithm="cabwise_greedy"
    )
    assert cw_res.selected is not None
    assert cw_res.selected.driver.driver_id == "DRV-C2"  # Amol heading home to Kharadi


def test_max_pickup_distance_enforced() -> None:
    """Drivers beyond their declared max_pickup_km must be marked ineligible."""
    geo = PuneGeoGraph()
    req = RideRequest(
        request_id="TEST-FAR",
        pickup_locality_id="wagholi",
        dropoff_locality_id="kothrud",
        vehicle_category="auto_rickshaw",
        request_hour=10,
        time_period="morning",
        trip_distance_km=geo.road_distance_km("wagholi", "kothrud"),
        trip_duration_min=45.0,
    )
    far_driver = Driver(
        driver_id="DRV-FAR",
        driver_name="Far Driver",
        vehicle_category="auto_rickshaw",
        current_locality_id="hinjawadi_p3",
        preferred_operating_locality_id="kothrud",
        open_to_any_destination=True,
        max_pickup_km=5.0,
    )
    res = match_single_request(req, [far_driver], geo, algorithm="cabwise_greedy")
    assert res.status == "unmatched"
    assert res.selected is None


def test_hungarian_global_batch_prevents_greedy_conflict() -> None:
    """Hungarian batch assignment assigns each driver uniquely and beats greedy conflict."""
    geo = PuneGeoGraph()
    req1 = RideRequest(
        request_id="R1",
        pickup_locality_id="kothrud",
        dropoff_locality_id="hinjawadi_p1",
        vehicle_category="sedan_cab",
        request_hour=9,
        time_period="morning",
        trip_distance_km=geo.road_distance_km("kothrud", "hinjawadi_p1"),
        trip_duration_min=30.0,
    )
    req2 = RideRequest(
        request_id="R2",
        pickup_locality_id="kothrud",
        dropoff_locality_id="deccan",
        vehicle_category="sedan_cab",
        request_hour=9,
        time_period="morning",
        trip_distance_km=geo.road_distance_km("kothrud", "deccan"),
        trip_duration_min=15.0,
    )
    # D1 prefers Hinjawadi, D2 prefers Deccan — Hungarian must pair (R1, D1) and (R2, D2)
    d1 = Driver(
        driver_id="D1",
        driver_name="Hinjawadi Driver",
        vehicle_category="sedan_cab",
        current_locality_id="kothrud",
        preferred_operating_locality_id="hinjawadi_p1",
        preferred_destination_ids=["hinjawadi_p1"],
        preferred_zones=["West_IT"],
        max_pickup_km=8.0,
    )
    d2 = Driver(
        driver_id="D2",
        driver_name="Deccan Driver",
        vehicle_category="sedan_cab",
        current_locality_id="kothrud",
        preferred_operating_locality_id="deccan",
        preferred_destination_ids=["deccan"],
        preferred_zones=["Central"],
        max_pickup_km=8.0,
    )
    results = match_batch_fleet(
        [req1, req2],
        [d1, d2],
        geo,
        algorithm="cabwise_batch_hungarian",
        weights=MatchWeights.from_preference_alpha(0.72),
        acceptance_draws={"R1": 0.1, "R2": 0.1},
    )
    assigned = {r.request.request_id: r.selected.driver.driver_id for r in results if r.selected}
    assert assigned == {"R1": "D1", "R2": "D2"}
