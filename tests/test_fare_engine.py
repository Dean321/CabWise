"""Unit tests for CabWise Pune RTA & Maharashtra Aggregator Rules (2026) Fare Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cabwise.fare_engine import (
    PUNE_RTA_TARIFFS,
    calculate_transparent_fare,
    compute_rta_standard_fare,
    is_night_hour,
)


def test_pune_rta_auto_rickshaw_day_fare() -> None:
    """Verify exact Pune RTA revised auto tariff: ₹30 for 1.5 km + ₹20/km thereafter."""
    res = compute_rta_standard_fare(
        trip_distance_km=6.5,
        vehicle_category="auto_rickshaw",
        request_hour=10,
        waiting_minutes=2.0,
    )
    # 30 + (6.5 - 1.5) * 20 = 30 + 100 = ₹130
    assert res["rta_standard_fare"] == pytest.approx(130.0, abs=0.01)
    assert res["night_surcharge"] == 0.0
    assert res["is_night"] is False


def test_pune_rta_night_surcharge_hours() -> None:
    """Verify legal 25% night surcharge strictly applies 00:00–05:00."""
    for h in (0, 1, 2, 3, 4):
        assert is_night_hour(h) is True
    for h in (5, 9, 14, 21, 23):
        assert is_night_hour(h) is False

    day = compute_rta_standard_fare(10.0, "auto_rickshaw", request_hour=14)
    night = compute_rta_standard_fare(10.0, "auto_rickshaw", request_hour=2)
    assert night["rta_standard_fare"] == pytest.approx(day["rta_standard_fare"] * 1.25, abs=0.05)


def test_maharashtra_2026_aggregator_min_distance_floor() -> None:
    """Verify 3.0 km minimum billable distance for aggregator cabs under MH Rules 2026."""
    cab = compute_rta_standard_fare(
        trip_distance_km=1.8,
        vehicle_category="sedan_cab",
        request_hour=11,
        apply_aggregator_min_distance=True,
    )
    assert cab["billable_km"] == 3.0
    # 39 + (3.0 - 1.5) * 25 = 39 + 37.5 = 76.5
    assert cab["rta_standard_fare"] == pytest.approx(76.5, abs=0.01)


def test_fallback_return_assist_respects_1_5x_legal_cap_and_80pct_driver_share() -> None:
    """Even with extreme empty-return km, quoted fare MUST NOT exceed 1.50x RTA base."""
    for cat in PUNE_RTA_TARIFFS:
        fb = calculate_transparent_fare(
            trip_distance_km=12.0,
            vehicle_category=cat,
            request_hour=1,
            demand_flex_multiplier=1.15,
            estimated_empty_return_km=25.0,
            apply_fallback_return_incentive=True,
        )
        assert fb.is_compliant is True
        assert fb.final_quoted_fare_inr <= fb.legal_max_fare_inr + 0.01
        assert fb.final_quoted_fare_inr >= fb.legal_min_fare_inr - 0.01
        assert fb.effective_multiplier <= 1.501
        assert fb.driver_share_pct >= 80.0
        assert fb.upfront_fallback_incentive_inr > 0.0


def test_compatible_driver_gets_zero_fallback_surcharge() -> None:
    fb = calculate_transparent_fare(
        trip_distance_km=16.0,
        vehicle_category="sedan_cab",
        request_hour=9,
        demand_flex_multiplier=1.0,
        estimated_empty_return_km=1.0,
        apply_fallback_return_incentive=False,
    )
    assert fb.upfront_fallback_incentive_inr == 0.0
    assert fb.effective_multiplier == pytest.approx(1.0, abs=0.001)
    assert fb.driver_share_pct >= 85.0
