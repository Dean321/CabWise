"""CabWise Driver–Passenger Matching & Optimization Engine.

Implements three directly comparable dispatch strategies on identical inputs:
1. Baseline (`baseline_nearest`): Conventional proximity-first nearest-available driver.
2. CabWise Sequential (`cabwise_greedy`): Real-time preference-aware multi-objective scoring.
3. CabWise Global Batch (`cabwise_batch_hungarian`): Exact minimum-cost bipartite matching
   via `scipy.optimize.linear_sum_assignment` (Hungarian algorithm) over a dispatch window.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from cabwise.config import TIME_PERIODS, MatchWeights
from cabwise.fare_engine import calculate_transparent_fare, get_tariff
from cabwise.geo import PuneGeoGraph, directional_alignment_score
from cabwise.models import (
    CandidateEvaluation,
    Driver,
    MatchResult,
    RideRequest,
)

# Minimum compatibility score for a driver to be considered naturally destination-compatible
COMPATIBILITY_THRESHOLD = 0.62


def estimate_empty_return_km(
    driver: Driver,
    request: RideRequest,
    geo: PuneGeoGraph,
) -> float:
    """Estimate expected empty-return kilometres after completing the requested trip.

    Grounded in Pune driver operational economics:
    - If dropoff matches the driver's end-of-shift destination or preferred destination/zone,
      expected empty return is minimal (only brief local repositioning).
    - If dropoff is outside the driver's preferred area, expected empty return scales with
      (1 - return_demand_prob) * road distance back toward the driver's preferred anchor hub.
    """
    dropoff_id = request.dropoff_locality_id
    dropoff_loc = geo.localities[dropoff_id]
    p_return = geo.return_demand_prob(dropoff_id, request.time_period)

    # 1. End-of-shift return driver
    if driver.end_of_shift_active and driver.shift_return_locality_id:
        dist_to_home = geo.road_distance_km(dropoff_id, driver.shift_return_locality_id)
        if dropoff_id == driver.shift_return_locality_id:
            return 0.4
        # At end of shift, driver is heading straight to shift_return_locality_id
        return round(dist_to_home * (0.35 + 0.65 * (1.0 - p_return)), 2)

    # 2. Dropoff is explicitly desired by the driver
    if dropoff_id in driver.preferred_destination_ids:
        return round(0.6 * (1.0 - p_return), 2)

    # 3. Dropoff is inside the driver's preferred operating locality or zone
    if (
        dropoff_id == driver.preferred_operating_locality_id
        or dropoff_loc.zone in driver.preferred_zones
    ):
        return round(1.8 * (1.0 - p_return), 2)

    # 4. Driver is open to operating anywhere (only local repositioning to next high-demand area)
    if driver.open_to_any_destination:
        dist_to_home = geo.road_distance_km(dropoff_id, driver.preferred_operating_locality_id)
        reposition_km = min(4.5, dist_to_home * 0.35)
        return round((1.0 - p_return) * reposition_km + 0.5, 2)

    # 5. Non-aligned trip for a zone/destination-constrained driver: must deadhead back if no return fare
    anchor_id = (
        driver.preferred_destination_ids[0]
        if driver.preferred_destination_ids
        else driver.preferred_operating_locality_id
    )
    dist_back = geo.road_distance_km(dropoff_id, anchor_id)
    return round(dist_back * (1.0 - p_return), 2)


def compute_preference_subscores(
    driver: Driver,
    request: RideRequest,
    geo: PuneGeoGraph,
) -> Tuple[float, float, List[str]]:
    """Compute (destination_compat_score, operating_zone_score, reasons).

    Incorporates all five dynamic driver preference dimensions:
    - Preferred destination / direction (bearing alignment)
    - Preferred operating locality & zone
    - Willingness to accept any destination
    - End-of-shift return destination
    """
    reasons: List[str] = []
    pickup_id = request.pickup_locality_id
    dropoff_id = request.dropoff_locality_id
    dropoff_loc = geo.localities[dropoff_id]
    trip_bearing = geo.bearing(pickup_id, dropoff_id)

    # Operating-zone retention score
    if dropoff_id == driver.preferred_operating_locality_id:
        op_zone_score = 1.0
    elif dropoff_loc.zone == geo.localities[driver.preferred_operating_locality_id].zone:
        op_zone_score = 0.85
    else:
        dist_from_op = geo.road_distance_km(dropoff_id, driver.preferred_operating_locality_id)
        op_zone_score = round(math.exp(-dist_from_op / 11.0), 4)

    # End-of-shift takes highest priority when active
    if driver.end_of_shift_active and driver.shift_return_locality_id:
        ret_id = driver.shift_return_locality_id
        ret_name = geo.localities[ret_id].name
        dist_before = geo.road_distance_km(pickup_id, ret_id)
        dist_after = geo.road_distance_km(dropoff_id, ret_id)
        if dropoff_id == ret_id or dist_after <= 2.8:
            reasons.append(f"Exact end-of-shift return match toward {ret_name}")
            return 1.0, max(op_zone_score, 0.90), reasons

        heading_to_ret = geo.bearing(pickup_id, ret_id)
        dir_align = directional_alignment_score(trip_bearing, heading_to_ret)
        progress_ratio = (dist_before - dist_after) / max(dist_before, 1.0)
        if progress_ratio > 0.25 and dir_align >= 0.72:
            score = round(min(0.95, 0.65 + 0.30 * progress_ratio), 4)
            reasons.append(
                f"En-route toward end-of-shift return hub {ret_name} ({dist_after:.1f} km left)"
            )
            return score, max(op_zone_score, 0.75), reasons

        # Moves driver away from home right before shift ends
        urgency_penalty = 0.15 if driver.minutes_to_shift_end <= 60 else 0.28
        reasons.append(
            f"Conflicts with end-of-shift return to {ret_name} ({driver.minutes_to_shift_end} min left)"
        )
        return urgency_penalty, op_zone_score * 0.5, reasons

    # Explicit preferred destination match
    if dropoff_id in driver.preferred_destination_ids:
        reasons.append(f"Exact match with driver's preferred destination ({dropoff_loc.name})")
        return 1.0, max(op_zone_score, 0.88), reasons

    # Preferred zone match
    if dropoff_loc.zone in driver.preferred_zones:
        reasons.append(f"Dropoff lies in driver's preferred zone ({dropoff_loc.zone.replace('_', ' ')})")
        return 0.84, max(op_zone_score, 0.80), reasons

    # Directional heading alignment toward any declared preferred destination
    best_dir_score = 0.0
    best_pref_name = ""
    for pref_id in driver.preferred_destination_ids:
        if pref_id == pickup_id:
            continue
        pref_bearing = geo.bearing(pickup_id, pref_id)
        align = directional_alignment_score(trip_bearing, pref_bearing)
        dist_before = geo.road_distance_km(pickup_id, pref_id)
        dist_after = geo.road_distance_km(dropoff_id, pref_id)
        if dist_after < dist_before and align > best_dir_score:
            best_dir_score = align
            best_pref_name = geo.localities[pref_id].name

    if best_dir_score >= 0.80:
        score = round(0.66 + 0.18 * best_dir_score, 4)
        reasons.append(
            f"Directionally aligned ({best_dir_score * 100:.0f}%) toward preferred hub {best_pref_name}"
        )
        return score, max(op_zone_score, 0.65), reasons

    # Driver declared willingness to accept trips to any destination
    if driver.open_to_any_destination:
        reasons.append("Driver opted in as open to any Pune destination")
        return 0.76, max(op_zone_score, 0.65), reasons

    # Operating locality retention without explicit destination match
    if op_zone_score >= 0.80:
        reasons.append(
            f"Keeps driver inside preferred operating area ({geo.localities[driver.preferred_operating_locality_id].name})"
        )
        return 0.74, op_zone_score, reasons

    # Mismatch: trip pulls driver outside preferred operating zone / direction
    mismatch_score = round(max(0.12, 0.12 + 0.34 * op_zone_score + 0.12 * best_dir_score), 4)
    reasons.append(
        f"Outside preferred operating area ({geo.localities[driver.preferred_operating_locality_id].name})"
    )
    return mismatch_score, op_zone_score, reasons


def estimate_driver_acceptance_prob(
    preference_compat: float,
    estimated_empty_return_km: float,
    pickup_distance_km: float,
    max_pickup_km: float,
    upfront_fallback_incentive_inr: float,
    rta_standard_fare_inr: float,
    open_to_any: bool,
) -> float:
    """Behavioral model of driver ride-acceptance probability (identical across all algorithms).

    Calibrated to Pune commuter/driver realities:
    - High preference alignment + low empty return -> 92%–98% acceptance.
    - Strong mismatch + high empty-return risk without upfront compensation -> 30%–58% acceptance
      (producing realistic destination-based refusals/cancellations).
    - Transparent legally-capped upfront return compensation recovers acceptance substantially.
    """
    # Base propensity from compatibility
    prob = 0.28 + 0.68 * preference_compat
    if open_to_any:
        prob += 0.08

    # Penalty for expected unpaid empty return kilometres
    empty_penalty = min(0.36, estimated_empty_return_km * 0.026)
    prob -= empty_penalty

    # Mild penalty if pickup approaches max_pickup_km
    pickup_ratio = pickup_distance_km / max(max_pickup_km, 1.0)
    if pickup_ratio > 0.75:
        prob -= 0.08 * (pickup_ratio - 0.75)

    # Upfront legal return-assist incentive directly offsets empty-return reluctance
    if upfront_fallback_incentive_inr > 0 and rta_standard_fare_inr > 0:
        incentive_ratio = upfront_fallback_incentive_inr / rta_standard_fare_inr
        # Up to +0.28 acceptance recovery when empty return is transparently compensated
        prob += min(0.28, incentive_ratio * 0.65)

    return round(max(0.15, min(0.985, prob)), 4)


def evaluate_candidate(
    driver: Driver,
    request: RideRequest,
    geo: PuneGeoGraph,
    weights: MatchWeights,
    apply_fallback_incentive: bool = False,
    demand_flex_multiplier: Optional[float] = None,
    strict_preference_filter: bool = False,
) -> CandidateEvaluation:
    """Score a single driver for a given ride request with full factor explainability."""
    pickup_km = geo.road_distance_km(driver.current_locality_id, request.pickup_locality_id)
    pickup_eta = geo.estimate_travel_minutes(
        driver.current_locality_id,
        request.pickup_locality_id,
        time_period=request.time_period,
        vehicle_category=driver.vehicle_category,
    )
    est_empty_ret_km = estimate_empty_return_km(driver, request, geo)
    total_empty_km = round(pickup_km + est_empty_ret_km, 2)

    dest_compat, op_zone_score, reasons = compute_preference_subscores(driver, request, geo)
    pref_compat = round(0.75 * dest_compat + 0.25 * op_zone_score, 4)

    # Pickup proximity score (1.0 at <= 0.9 km, decays smoothly up to max_pickup_km)
    pickup_score = round(
        max(0.0, 1.0 - max(0.0, pickup_km - 0.8) / max(driver.max_pickup_km + 2.0, 4.0)), 4
    )
    # Empty km efficiency score (1.0 when total empty km <= 1.5, drops toward 0 at >= 18 km)
    empty_km_score = round(math.exp(-max(0.0, total_empty_km - 1.0) / 8.5), 4)

    is_pref_compatible = pref_compat >= COMPATIBILITY_THRESHOLD or (
        driver.open_to_any_destination and est_empty_ret_km <= 4.5
    )

    # Check hard eligibility rules
    eligible = True
    ineligible_reason: Optional[str] = None
    if not driver.is_available:
        eligible = False
        ineligible_reason = "Driver currently unavailable"
    elif driver.vehicle_category != request.vehicle_category:
        eligible = False
        ineligible_reason = (
            f"Vehicle mismatch ({driver.vehicle_category} != {request.vehicle_category})"
        )
    elif pickup_km > driver.max_pickup_km:
        eligible = False
        ineligible_reason = (
            f"Pickup {pickup_km:.1f} km exceeds driver's max acceptable pickup ({driver.max_pickup_km:.1f} km)"
        )
    elif strict_preference_filter and not is_pref_compatible:
        eligible = False
        ineligible_reason = "Filtered out by strict preference-only mode (non-compatible destination)"

    # Demand multiplier from time-of-day profile if not explicitly provided
    if demand_flex_multiplier is None:
        demand_flex_multiplier = TIME_PERIODS.get(request.time_period, TIME_PERIODS["midday"])[
            "base_demand_multiplier"
        ]

    use_fallback = apply_fallback_incentive and (not is_pref_compatible)
    fare = calculate_transparent_fare(
        trip_distance_km=request.trip_distance_km,
        vehicle_category=request.vehicle_category,
        request_hour=request.request_hour,
        waiting_minutes=request.waiting_minutes,
        demand_flex_multiplier=demand_flex_multiplier,
        estimated_empty_return_km=est_empty_ret_km,
        apply_fallback_return_incentive=use_fallback,
    )

    acceptance_prob = estimate_driver_acceptance_prob(
        preference_compat=pref_compat,
        estimated_empty_return_km=est_empty_ret_km,
        pickup_distance_km=pickup_km,
        max_pickup_km=driver.max_pickup_km,
        upfront_fallback_incentive_inr=fare.upfront_fallback_incentive_inr,
        rta_standard_fare_inr=fare.rta_standard_fare_inr,
        open_to_any=driver.open_to_any_destination,
    )

    # Driver net earnings per TOTAL kilometre driven (paid trip + pickup deadhead + expected empty return)
    tariff = get_tariff(request.vehicle_category)
    total_driven_km = max(1.0, request.trip_distance_km + total_empty_km)
    fuel_expense = total_driven_km * tariff.fuel_cost_per_km_inr
    # Gross payout per total km AND net-after-fuel per total km — report net payout per total km
    # (clear economic metric: driver_net_payout_inr / total_driven_km, minus fuel shown separately if needed)
    # Wait: let's track net-of-platform-fee earnings per total km driven (standard ride-hailing KPI)
    net_inr_per_total_km = round(fare.driver_net_payout_inr / total_driven_km, 2)
    _ = fuel_expense  # kept explicit for transparency in UI tooltips if desired

    # Multi-objective composite score
    composite = round(
        weights.pickup_proximity * pickup_score
        + weights.destination_compatibility * dest_compat
        + weights.empty_km_efficiency * empty_km_score
        + weights.operating_zone_alignment * op_zone_score,
        4,
    )

    if use_fallback and fare.upfront_fallback_incentive_inr > 0:
        reasons.append(
            f"Transparent upfront fallback return-assist: +₹{fare.upfront_fallback_incentive_inr:.0f} "
            f"(strictly within 1.50x legal cap)"
        )
    if pickup_km <= 2.5:
        reasons.append(f"Quick pickup ({pickup_km:.1f} km / {pickup_eta:.0f} min ETA)")
    if est_empty_ret_km <= 2.0:
        reasons.append(f"Low empty-return risk (~{est_empty_ret_km:.1f} km)")
    elif est_empty_ret_km >= 6.0:
        reasons.append(f"High empty-return risk (~{est_empty_ret_km:.1f} km)")

    return CandidateEvaluation(
        driver=driver,
        eligible=eligible,
        ineligible_reason=ineligible_reason,
        pickup_distance_km=round(pickup_km, 2),
        pickup_eta_min=round(pickup_eta, 1),
        estimated_empty_return_km=round(est_empty_ret_km, 2),
        total_empty_km=total_empty_km,
        pickup_score=pickup_score,
        destination_compat_score=dest_compat,
        empty_km_score=empty_km_score,
        operating_zone_score=op_zone_score,
        preference_compatibility_score=pref_compat,
        composite_score=composite,
        is_preference_compatible=is_pref_compatible,
        requires_fallback_incentive=use_fallback,
        fare_breakdown=fare,
        driver_acceptance_prob=acceptance_prob,
        driver_net_inr_per_total_km=net_inr_per_total_km,
        match_reasons=reasons,
    )


def match_single_request(
    request: RideRequest,
    drivers: List[Driver],
    geo: PuneGeoGraph,
    algorithm: str = "cabwise_greedy",
    weights: Optional[MatchWeights] = None,
    allow_fallback_incentive: bool = True,
    strict_preference_filter: bool = False,
    acceptance_draw: Optional[float] = None,
) -> MatchResult:
    """Match a single ride request against available drivers using Baseline or CabWise.

    Args:
        acceptance_draw: Optional uniform random draw in [0, 1] to simulate whether the
            matched driver accepts (draw <= acceptance_prob) or cancels. If None, status
            is reported as 'completed' (deterministic inspection mode).
    """
    active_weights = weights or MatchWeights()

    # Pass 1: Evaluate all drivers without fallback incentive first
    evals = [
        evaluate_candidate(
            driver=drv,
            request=request,
            geo=geo,
            weights=active_weights,
            apply_fallback_incentive=False,
            strict_preference_filter=strict_preference_filter,
        )
        for drv in drivers
    ]
    eligible = [ev for ev in evals if ev.eligible]

    if not eligible:
        return MatchResult(
            request=request,
            algorithm=algorithm,
            status="unmatched",
            selected=None,
            candidates_evaluated=evals,
            note="No eligible driver within max pickup radius & vehicle category.",
        )

    if algorithm == "baseline_nearest":
        # Conventional platform: sort purely by shortest pickup distance / ETA
        eligible.sort(key=lambda e: (e.pickup_distance_km, e.pickup_eta_min, -e.driver.rating))
        chosen = eligible[0]
        if allow_fallback_incentive and (not chosen.is_preference_compatible):
            # Rapido-style user-added upfront incentive on top of nearest-driver matching:
            # Assignment remains proximity-first, while passenger adds a legally capped
            # upfront return-assist incentive (<= 1.50x RTA) to encourage acceptance.
            chosen = evaluate_candidate(
                driver=chosen.driver,
                request=request,
                geo=geo,
                weights=active_weights,
                apply_fallback_incentive=True,
                strict_preference_filter=False,
            )
            evals = [
                chosen if ev.driver.driver_id == chosen.driver.driver_id else ev
                for ev in evals
            ]
            note = (
                f"Nearest-driver + incentive (Rapido-style): {chosen.driver.driver_name} "
                f"({chosen.pickup_distance_km:.1f} km away, {chosen.pickup_eta_min:.0f} min ETA) "
                f"with upfront user incentive +₹{chosen.fare_breakdown.upfront_fallback_incentive_inr:.0f} "
                f"({chosen.fare_breakdown.effective_multiplier:.2f}x RTA)."
            )
        else:
            note = (
                f"Baseline nearest-driver match: {chosen.driver.driver_name} "
                f"({chosen.pickup_distance_km:.1f} km away, {chosen.pickup_eta_min:.0f} min ETA). "
                f"Driver preferences were not considered."
            )
    else:
        # CabWise preference-aware matching:
        # Check if any eligible driver is naturally preference-compatible
        compatible_pool = [e for e in eligible if e.is_preference_compatible]
        if compatible_pool:
            compatible_pool.sort(
                key=lambda e: (-e.composite_score, e.total_empty_km, e.pickup_eta_min)
            )
            chosen = compatible_pool[0]
            note = (
                f"CabWise matched compatible driver {chosen.driver.driver_name} "
                f"(compat {chosen.preference_compatibility_score * 100:.0f}%, "
                f"total empty {chosen.total_empty_km:.1f} km) at standard RTA fare."
            )
        elif allow_fallback_incentive and not strict_preference_filter:
            # No naturally compatible driver -> re-evaluate eligible pool with legal upfront fallback
            fallback_evals = [
                evaluate_candidate(
                    driver=ev.driver,
                    request=request,
                    geo=geo,
                    weights=active_weights,
                    apply_fallback_incentive=True,
                    strict_preference_filter=False,
                )
                for ev in eligible
            ]
            # Replace eligible records in evals list for full UI visibility
            fallback_by_id = {ev.driver.driver_id: ev for ev in fallback_evals}
            evals = [fallback_by_id.get(ev.driver.driver_id, ev) for ev in evals]
            fallback_evals.sort(
                key=lambda e: (-e.composite_score, e.total_empty_km, e.pickup_eta_min)
            )
            chosen = fallback_evals[0]
            note = (
                f"No destination-compatible driver nearby. CabWise selected the best fallback driver "
                f"{chosen.driver.driver_name} with a transparent upfront return-assist "
                f"(+₹{chosen.fare_breakdown.upfront_fallback_incentive_inr:.0f}, "
                f"{chosen.fare_breakdown.effective_multiplier:.2f}× RTA — legally capped at ≤1.50×)."
            )
        else:
            eligible.sort(
                key=lambda e: (-e.composite_score, e.total_empty_km, e.pickup_eta_min)
            )
            chosen = eligible[0]
            note = (
                f"CabWise matched the best available driver {chosen.driver.driver_name} "
                f"(fallback incentive disabled)."
            )

    # Determine completion vs. preference-driven driver cancellation
    if acceptance_draw is None:
        status = "completed"
    else:
        status = "completed" if acceptance_draw <= chosen.driver_acceptance_prob else "cancelled_by_driver"

    # Sort all evaluated candidates for clean display (eligible best-first, then ineligible)
    if algorithm == "baseline_nearest":
        evals.sort(key=lambda e: (not e.eligible, e.pickup_distance_km, e.pickup_eta_min))
    else:
        evals.sort(key=lambda e: (not e.eligible, -e.composite_score, e.total_empty_km))

    return MatchResult(
        request=request,
        algorithm=algorithm,
        status=status,
        selected=chosen,
        candidates_evaluated=evals,
        note=note,
    )


def match_batch_fleet(
    requests: List[RideRequest],
    drivers: List[Driver],
    geo: PuneGeoGraph,
    algorithm: str = "cabwise_batch_hungarian",
    weights: Optional[MatchWeights] = None,
    allow_fallback_incentive: bool = True,
    strict_preference_filter: bool = False,
    seed: int = 42,
    acceptance_draws: Optional[Dict[str, float]] = None,
) -> List[MatchResult]:
    """Match a full set of ride requests against a driver fleet.

    Args:
        acceptance_draws: Optional dict mapping request_id -> uniform(0,1) draw. Passing the
            SAME draws across Baseline and CabWise guarantees paired, variance-reduced comparisons.
    """
    active_weights = weights or MatchWeights()
    rng = random.Random(seed)
    draws = acceptance_draws or {req.request_id: rng.random() for req in requests}

    # Work on clean driver availability copies
    pool = [
        Driver(
            driver_id=d.driver_id,
            driver_name=d.driver_name,
            vehicle_category=d.vehicle_category,
            current_locality_id=d.current_locality_id,
            preferred_operating_locality_id=d.preferred_operating_locality_id,
            preferred_destination_ids=list(d.preferred_destination_ids),
            preferred_zones=list(d.preferred_zones),
            open_to_any_destination=d.open_to_any_destination,
            end_of_shift_active=d.end_of_shift_active,
            shift_return_locality_id=d.shift_return_locality_id,
            minutes_to_shift_end=d.minutes_to_shift_end,
            max_pickup_km=d.max_pickup_km,
            rating=d.rating,
            is_available=True,
        )
        for d in drivers
    ]

    if algorithm in ("baseline_nearest", "cabwise_greedy"):
        results: List[MatchResult] = []
        for req in requests:
            res = match_single_request(
                request=req,
                drivers=pool,
                geo=geo,
                algorithm=algorithm,
                weights=active_weights,
                allow_fallback_incentive=allow_fallback_incentive,
                strict_preference_filter=strict_preference_filter,
                acceptance_draw=draws[req.request_id],
            )
            if res.selected is not None:
                # Consume driver from active dispatch pool once matched (even if cancelled later,
                # driver took time to inspect/cancel during this dispatch wave)
                res.selected.driver.is_available = False
            results.append(res)
        return results

    if algorithm == "cabwise_batch_hungarian":
        return _match_hungarian_global(
            requests=requests,
            drivers=pool,
            geo=geo,
            weights=active_weights,
            allow_fallback_incentive=allow_fallback_incentive,
            strict_preference_filter=strict_preference_filter,
            draws=draws,
        )

    raise ValueError(f"Unknown matching algorithm: {algorithm}")


def _match_hungarian_global(
    requests: List[RideRequest],
    drivers: List[Driver],
    geo: PuneGeoGraph,
    weights: MatchWeights,
    allow_fallback_incentive: bool,
    strict_preference_filter: bool,
    draws: Dict[str, float],
) -> List[MatchResult]:
    """Exact global bipartite matching via Hungarian algorithm (`linear_sum_assignment`).

    Constructs a rectangular cost matrix of shape (R, D + R), where the last R columns
    represent 'leave request unmatched' dummy slots with cost `UNMATCHED_COST`.
    Ineligible pairs receive a prohibitive penalty `INFEASIBLE_COST`, ensuring only valid
    matches are selected while globally maximizing aggregate multi-objective match quality.
    """
    n_req = len(requests)
    n_drv = len(drivers)
    if n_req == 0:
        return []

    INFEASIBLE_COST = 1e6
    UNMATCHED_COST = 1.05  # Any eligible match (cost in [0, ~0.95]) is preferred over leaving unmatched

    cost_matrix = np.full((n_req, n_drv + n_req), INFEASIBLE_COST, dtype=float)
    eval_grid: Dict[Tuple[int, int], CandidateEvaluation] = {}

    for i, req in enumerate(requests):
        # Allow leaving request i unmatched in its dedicated dummy column
        cost_matrix[i, n_drv + i] = UNMATCHED_COST

        # First evaluate all drivers to see if any compatible driver exists for this request
        raw_evals: List[Tuple[int, CandidateEvaluation]] = []
        any_compatible = False
        for j, drv in enumerate(drivers):
            ev = evaluate_candidate(
                driver=drv,
                request=req,
                geo=geo,
                weights=weights,
                apply_fallback_incentive=False,
                strict_preference_filter=strict_preference_filter,
            )
            raw_evals.append((j, ev))
            if ev.eligible and ev.is_preference_compatible:
                any_compatible = True

        for j, ev in raw_evals:
            if not ev.eligible:
                continue
            # If no compatible driver exists in the pool for this request and fallback is on,
            # upgrade non-compatible candidates with transparent upfront legal return-assist
            if (not ev.is_preference_compatible) and (not any_compatible) and allow_fallback_incentive:
                ev = evaluate_candidate(
                    driver=ev.driver,
                    request=req,
                    geo=geo,
                    weights=weights,
                    apply_fallback_incentive=True,
                    strict_preference_filter=False,
                )
            eval_grid[(i, j)] = ev
            # Cost = 1.0 - utility; slight bonus (+0.08) for naturally preference-compatible matches
            # and expected acceptance probability so the optimizer jointly maximizes successful completions
            compat_bonus = 0.08 if ev.is_preference_compatible else 0.0
            utility = 0.78 * ev.composite_score + 0.22 * ev.driver_acceptance_prob + compat_bonus
            cost_matrix[i, j] = max(0.0, 1.05 - utility)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    results: List[MatchResult] = []
    for i, j in zip(row_ind, col_ind):
        req = requests[i]
        if j >= n_drv or (i, j) not in eval_grid:
            results.append(
                MatchResult(
                    request=req,
                    algorithm="cabwise_batch_hungarian",
                    status="unmatched",
                    selected=None,
                    note="Unmatched in global optimization (no eligible driver available).",
                )
            )
            continue

        chosen = eval_grid[(i, j)]
        # Re-check: if a globally assigned non-compatible driver was assigned because compatible
        # drivers were better used elsewhere, apply transparent upfront fallback if enabled!
        if (
            not chosen.is_preference_compatible
            and allow_fallback_incentive
            and not chosen.requires_fallback_incentive
        ):
            chosen = evaluate_candidate(
                driver=chosen.driver,
                request=req,
                geo=geo,
                weights=weights,
                apply_fallback_incentive=True,
                strict_preference_filter=False,
            )

        status = (
            "completed"
            if draws[req.request_id] <= chosen.driver_acceptance_prob
            else "cancelled_by_driver"
        )
        note = (
            f"Global Hungarian optimal match: {chosen.driver.driver_name} "
            f"(compat {chosen.preference_compatibility_score * 100:.0f}%, "
            f"empty {chosen.total_empty_km:.1f} km)."
        )
        results.append(
            MatchResult(
                request=req,
                algorithm="cabwise_batch_hungarian",
                status=status,
                selected=chosen,
                note=note,
            )
        )

    return results
