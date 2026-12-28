"""Transparent Fare Estimation Engine grounded in Pune RTA & Maharashtra Aggregator Rules (2026).

Regulatory basis:
1. Pune Regional Transport Authority (RTA) approved metered tariff structure:
   - Auto-Rickshaw: ₹30 for first 1.5 km, ₹20/km thereafter; +25% night surcharge (00:00–05:00).
   - Metered / Cool Cabs: ₹37–₹39 base (first 1.5 km), ₹21–₹25/km for Hatchback/Sedan;
     SUV/MUV tier scaled transparently; +25% night surcharge (00:00–05:00).
2. Maharashtra Motor Vehicle Aggregator Rules, 2026:
   - Official RTA fare serves as the mandatory baseline.
   - Minimum billable distance of 3.0 km permitted for aggregator cabs to offset pickup deadhead.
   - Dynamic/flex fare strictly bounded within [0.75x, 1.50x] of RTA baseline.
   - Driver must receive >= 80% of the total fare collected.
"""

from __future__ import annotations

from typing import Dict

from cabwise.models import FareBreakdown, FareTariff

PUNE_RTA_TARIFFS: Dict[str, FareTariff] = {
    "auto_rickshaw": FareTariff(
        vehicle_category="auto_rickshaw",
        display_name="Auto-Rickshaw (Metered / App)",
        rta_base_fare_inr=30.0,
        rta_base_distance_km=1.5,
        aggregator_min_distance_km=1.5,  # Metered auto starts at 1.5 km
        per_km_rate_inr=20.0,
        waiting_per_min_inr=2.0,
        night_surcharge_pct=0.25,
        legal_min_multiplier=0.75,
        legal_max_multiplier=1.50,
        driver_min_share_pct=0.80,
        fuel_cost_per_km_inr=3.8,
        regulatory_reference="Pune RTA Revised Auto Tariff (₹30/1.5km + ₹20/km) & MH Aggregator Rules 2026",
    ),
    "mini_cab": FareTariff(
        vehicle_category="mini_cab",
        display_name="Mini / Hatchback Cab (AC)",
        rta_base_fare_inr=37.0,
        rta_base_distance_km=1.5,
        aggregator_min_distance_km=3.0,
        per_km_rate_inr=21.0,
        waiting_per_min_inr=3.0,
        night_surcharge_pct=0.25,
        legal_min_multiplier=0.75,
        legal_max_multiplier=1.50,
        driver_min_share_pct=0.80,
        fuel_cost_per_km_inr=6.5,
        regulatory_reference="Pune RTA Cab Baseline (₹37/1.5km + ₹21/km) & MH Aggregator Rules 2026 (3km min, 1.5x cap)",
    ),
    "sedan_cab": FareTariff(
        vehicle_category="sedan_cab",
        display_name="Sedan / Cool Cab (AC)",
        rta_base_fare_inr=39.0,
        rta_base_distance_km=1.5,
        aggregator_min_distance_km=3.0,
        per_km_rate_inr=25.0,
        waiting_per_min_inr=3.5,
        night_surcharge_pct=0.25,
        legal_min_multiplier=0.75,
        legal_max_multiplier=1.50,
        driver_min_share_pct=0.80,
        fuel_cost_per_km_inr=7.5,
        regulatory_reference="Pune RTA Cool Cab Baseline (₹39/1.5km + ₹25/km) & MH Aggregator Rules 2026 (3km min, 1.5x cap)",
    ),
    "suv_cab": FareTariff(
        vehicle_category="suv_cab",
        display_name="SUV / MUV Cab (AC)",
        rta_base_fare_inr=50.0,
        rta_base_distance_km=1.5,
        aggregator_min_distance_km=3.0,
        per_km_rate_inr=30.0,
        waiting_per_min_inr=4.5,
        night_surcharge_pct=0.25,
        legal_min_multiplier=0.75,
        legal_max_multiplier=1.50,
        driver_min_share_pct=0.80,
        fuel_cost_per_km_inr=9.5,
        regulatory_reference="Pune RTA SUV Tier & MH Aggregator Rules 2026 (3km min, 1.5x cap)",
    ),
}

# CabWise standard platform commission (15% -> 85% driver payout, safely above 80% mandate)
CABWISE_DRIVER_BASE_SHARE = 0.85


def is_night_hour(hour: int) -> bool:
    """Pune RTA night surcharge applies strictly from 00:00 (midnight) to 05:00 AM."""
    return 0 <= (hour % 24) < 5


def get_tariff(vehicle_category: str) -> FareTariff:
    if vehicle_category not in PUNE_RTA_TARIFFS:
        raise ValueError(
            f"Unsupported vehicle_category '{vehicle_category}'. "
            f"Expected one of: {list(PUNE_RTA_TARIFFS.keys())}"
        )
    return PUNE_RTA_TARIFFS[vehicle_category]


def compute_rta_standard_fare(
    trip_distance_km: float,
    vehicle_category: str,
    request_hour: int,
    waiting_minutes: float = 2.0,
    apply_aggregator_min_distance: bool = True,
) -> dict:
    """Compute itemized baseline Pune RTA fare before any legal dynamic/fallback adjustments."""
    tariff = get_tariff(vehicle_category)
    min_dist = (
        tariff.aggregator_min_distance_km
        if apply_aggregator_min_distance
        else tariff.rta_base_distance_km
    )
    billable_km = max(trip_distance_km, min_dist)
    extra_km = max(0.0, billable_km - tariff.rta_base_distance_km)

    base_component = tariff.rta_base_fare_inr
    distance_component = round(extra_km * tariff.per_km_rate_inr, 2)
    # First 2 mins waiting grace period is complimentary
    billable_wait_min = max(0.0, waiting_minutes - 2.0)
    waiting_component = round(billable_wait_min * tariff.waiting_per_min_inr, 2)

    subtotal = base_component + distance_component + waiting_component
    night = is_night_hour(request_hour)
    night_surcharge = round(subtotal * tariff.night_surcharge_pct, 2) if night else 0.0
    rta_standard = round(subtotal + night_surcharge, 2)

    return {
        "tariff": tariff,
        "billable_km": round(billable_km, 2),
        "is_night": night,
        "base_component": round(base_component, 2),
        "distance_component": distance_component,
        "waiting_component": waiting_component,
        "night_surcharge": night_surcharge,
        "rta_standard_fare": rta_standard,
    }


def calculate_transparent_fare(
    trip_distance_km: float,
    vehicle_category: str,
    request_hour: int,
    waiting_minutes: float = 2.0,
    demand_flex_multiplier: float = 1.0,
    estimated_empty_return_km: float = 0.0,
    apply_fallback_return_incentive: bool = False,
    apply_aggregator_min_distance: bool = True,
) -> FareBreakdown:
    """Calculate a fully itemized, legally compliant CabWise upfront fare.

    When no destination-compatible driver is available (`apply_fallback_return_incentive=True`),
    CabWise transparently adds a fuel-and-time grounded return-assist adjustment passed 100%
    to the driver, strictly clamped to the Maharashtra 2026 legal ceiling (1.50x RTA base).
    """
    base = compute_rta_standard_fare(
        trip_distance_km=trip_distance_km,
        vehicle_category=vehicle_category,
        request_hour=request_hour,
        waiting_minutes=waiting_minutes,
        apply_aggregator_min_distance=apply_aggregator_min_distance,
    )
    tariff: FareTariff = base["tariff"]
    rta_std: float = base["rta_standard_fare"]

    legal_min = round(rta_std * tariff.legal_min_multiplier, 2)
    legal_max = round(rta_std * tariff.legal_max_multiplier, 2)

    # Clamp demand multiplier to legal floor/cap
    clamped_demand_mult = max(
        tariff.legal_min_multiplier,
        min(tariff.legal_max_multiplier, float(demand_flex_multiplier)),
    )
    demand_adjusted_fare = round(rta_std * clamped_demand_mult, 2)

    # Calculate transparent fallback return-assist compensation if non-compatible driver is used
    raw_fallback = 0.0
    if apply_fallback_return_incentive and estimated_empty_return_km > 0.5:
        # Grounded in fuel + modest driver deadhead time cost (~1.6x fuel/km), capped legally
        raw_fallback = round(estimated_empty_return_km * tariff.fuel_cost_per_km_inr * 1.6, 2)

    # Enforce strict legal ceiling of 1.50x RTA standard fare
    max_headroom = max(0.0, round(legal_max - demand_adjusted_fare, 2))
    applied_fallback = round(min(raw_fallback, max_headroom), 2)

    final_fare = round(max(legal_min, min(legal_max, demand_adjusted_fare + applied_fallback)), 2)
    effective_mult = round(final_fare / rta_std, 3) if rta_std > 0 else 1.0

    # Driver receives 85% of base/demand fare + 100% of any fallback return-assist incentive
    driver_payout = round(
        (demand_adjusted_fare * CABWISE_DRIVER_BASE_SHARE) + applied_fallback, 2
    )
    # Guarantee legal >= 80% driver payout share floor
    min_legal_driver_payout = round(final_fare * tariff.driver_min_share_pct, 2)
    if driver_payout < min_legal_driver_payout:
        driver_payout = min_legal_driver_payout
    platform_fee = round(max(0.0, final_fare - driver_payout), 2)
    driver_share_pct = round(100.0 * driver_payout / final_fare, 1) if final_fare > 0 else 0.0

    is_compliant = (
        legal_min - 0.05 <= final_fare <= legal_max + 0.05
        and driver_share_pct >= (tariff.driver_min_share_pct * 100.0 - 0.1)
    )
    compliance_status = (
        "COMPLIANT (MH Aggregator Rules 2026: 0.75x–1.50x band & >=80% driver share)"
        if is_compliant
        else "NON-COMPLIANT"
    )

    if applied_fallback > 0:
        explanation = (
            f"No destination-aligned driver nearby. Transparent upfront return-assist of "
            f"₹{applied_fallback:.0f} (100% to driver for ~{estimated_empty_return_km:.1f} km "
            f"expected empty return), strictly within the 1.50x legal cap (₹{legal_max:.0f})."
        )
    elif base["is_night"]:
        explanation = (
            f"Standard Pune RTA fare + legal 25% night tariff (00:00–05:00). "
            f"Matched with a preference-compatible driver — zero extra negotiation."
        )
    else:
        explanation = (
            f"Exact Pune RTA baseline fare ({effective_mult:.2f}x). "
            f"Matched with a preference-compatible driver — zero fallback surcharge."
        )

    return FareBreakdown(
        vehicle_category=tariff.vehicle_category,
        display_name=tariff.display_name,
        trip_distance_km=round(trip_distance_km, 2),
        billable_distance_km=base["billable_km"],
        is_night_hours=base["is_night"],
        waiting_minutes=round(waiting_minutes, 1),
        rta_base_component_inr=base["base_component"],
        distance_component_inr=base["distance_component"],
        waiting_component_inr=base["waiting_component"],
        night_surcharge_inr=base["night_surcharge"],
        rta_standard_fare_inr=rta_std,
        demand_flex_multiplier=round(clamped_demand_mult, 3),
        upfront_fallback_incentive_inr=applied_fallback,
        final_quoted_fare_inr=final_fare,
        effective_multiplier=effective_mult,
        legal_min_fare_inr=legal_min,
        legal_max_fare_inr=legal_max,
        driver_net_payout_inr=driver_payout,
        platform_fee_inr=platform_fee,
        driver_share_pct=driver_share_pct,
        is_compliant=is_compliant,
        compliance_status=compliance_status,
        explanation=explanation,
    )
