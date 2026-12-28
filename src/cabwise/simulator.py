"""Pune operational scenario simulator, benchmark harness and trade-off analyzer.

Clearly labels all generated operational datasets as SIMULATED SCENARIOS grounded in
real Pune OpenStreetMap road distances, verified Pune RTA 2026 tariffs and Pune
commuter-corridor patterns.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cabwise.config import DEFAULT_RANDOM_SEED, TIME_PERIODS, MatchWeights
from cabwise.geo import PuneGeoGraph
from cabwise.matching import match_batch_fleet
from cabwise.models import Driver, MatchResult, RideRequest, SimulationMetrics

PUNE_DRIVER_NAMES = [
    "Rajesh Kulkarni", "Sandeep Pawar", "Vikram Deshmukh", "Mahesh Jadhav",
    "Pravin Shinde", "Nitin Gaikwad", "Sachin More", "Ganesh Bhosale",
    "Amol Kale", "Dinesh Patil", "Yogesh Chavan", "Ramesh Mane",
    "Santosh Kadam", "Ajit Sawant", "Kiran Salunkhe", "Sunil Jagtap",
    "Deepak Thorat", "Anil Gholap", "Vijay Phadtare", "Manoj Nimbalkar",
    "Ashok Deshpande", "Suresh Gokhale", "Tushar Joshi", "Pankaj Naik",
    "Rohit Suryawanshi", "Hemant Kulkarni", "Nilesh Barge", "Vaibhav Raut",
    "Prasad Kamble", "Shrikant Londhe", "Omkar Shelke", "Swapnil Borawake",
    "Raju Waghmare", "Sanjay Dabhade", "Imran Shaikh", "Farhan Pathan",
    "Harish Sonar", "Mangesh Tawde", "Bala Kakade", "Dattatray Mali",
]

VEHICLE_WEIGHTS = {
    "auto_rickshaw": 0.44,
    "mini_cab": 0.24,
    "sedan_cab": 0.24,
    "suv_cab": 0.08,
}


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str
    name: str
    description: str
    time_period: str
    num_requests: int
    num_drivers: int
    origin_weights: Dict[str, float]
    dest_weights: Dict[str, float]
    open_driver_share: float
    end_of_shift_share: float


def get_pune_scenarios() -> Dict[str, ScenarioConfig]:
    """Four representative Pune operational scenarios highlighting directional & equity challenges."""
    return {
        "morning_it_commute": ScenarioConfig(
            scenario_id="morning_it_commute",
            name="Morning IT Commute (Kothrud/Central → Hinjawadi/Kharadi)",
            description=(
                "08:00–11:00 directional commute surge from residential & transit hubs toward "
                "Hinjawadi Ph1/Ph3, Kharadi EON and Magarpatta. High risk of empty return trips "
                "for Central/West residential drivers."
            ),
            time_period="morning",
            num_requests=140,
            num_drivers=210,
            origin_weights={
                "kothrud": 3.2, "baner": 2.4, "aundh": 2.2, "deccan": 2.2,
                "shivajinagar": 2.2, "pune_station": 2.6, "swargate": 2.6,
                "wakad": 2.0, "viman_nagar": 2.2, "camp": 1.8, "pashan": 1.6,
                "warje": 1.6, "katraj": 1.5, "kondhwa": 1.4, "pimpri": 1.5,
            },
            dest_weights={
                "hinjawadi_p1": 4.2, "hinjawadi_p3": 2.8, "kharadi": 3.6,
                "magarpatta": 2.8, "yerawada": 2.2, "viman_nagar": 2.0,
                "pune_airport": 1.8, "shivajinagar": 1.8, "baner": 1.8,
                "balewadi": 1.5, "katraj": 1.1, "wagholi": 1.1, "kondhwa": 1.0,
            },
            open_driver_share=0.22,
            end_of_shift_share=0.14,
        ),
        "evening_return_rush": ScenarioConfig(
            scenario_id="evening_return_rush",
            name="Evening Return Rush (IT Hubs → Residential & Peripheral)",
            description=(
                "18:00–21:00 heavy outbound wave from IT parks back to Kothrud, Baner, Swargate, "
                "Katraj, Kondhwa and Wagholi. Many drivers near end-of-shift want home-bound rides."
            ),
            time_period="evening",
            num_requests=140,
            num_drivers=210,
            origin_weights={
                "hinjawadi_p1": 3.8, "hinjawadi_p3": 2.6, "kharadi": 3.4,
                "magarpatta": 2.8, "yerawada": 2.2, "shivajinagar": 2.2,
                "deccan": 2.2, "viman_nagar": 2.4, "pune_station": 2.4,
                "swargate": 2.4, "koregaon_park": 2.0, "baner": 1.8,
            },
            dest_weights={
                "kothrud": 3.0, "baner": 2.6, "wakad": 2.2, "aundh": 2.0,
                "swargate": 2.2, "pune_station": 2.2, "viman_nagar": 2.0,
                "katraj": 2.2, "kondhwa": 2.0, "wagholi": 2.0, "warje": 1.8,
                "pimpri": 1.8, "koregaon_park": 1.8, "camp": 1.6,
            },
            open_driver_share=0.20,
            end_of_shift_share=0.30,
        ),
        "late_night_transit": ScenarioConfig(
            scenario_id="late_night_transit",
            name="Late-Night Transit & Airport (00:00–04:30)",
            description=(
                "Night tariff window (+25% legal Pune RTA surcharge) with heavy arrivals at "
                "Pune Railway Station, Pune Airport (Lohegaon) and Swargate heading across Pune, "
                "including low-return peripheral localities."
            ),
            time_period="night",
            num_requests=110,
            num_drivers=175,
            origin_weights={
                "pune_station": 4.5, "pune_airport": 4.5, "swargate": 3.6,
                "koregaon_park": 2.4, "viman_nagar": 2.2, "hinjawadi_p1": 2.0,
                "deccan": 1.8, "kothrud": 1.5, "baner": 1.5,
            },
            dest_weights={
                "kothrud": 2.4, "baner": 2.2, "wakad": 2.0, "hinjawadi_p1": 2.0,
                "hinjawadi_p3": 1.8, "katraj": 2.2, "kondhwa": 2.0, "wagholi": 2.0,
                "pimpri": 1.8, "aundh": 1.6, "viman_nagar": 1.8, "kharadi": 1.8,
                "magarpatta": 1.6, "warje": 1.5,
            },
            open_driver_share=0.18,
            end_of_shift_share=0.28,
        ),
        "midday_balanced": ScenarioConfig(
            scenario_id="midday_balanced",
            name="Midday Citywide Balanced (All 24 Localities)",
            description=(
                "12:00–16:00 distributed urban trips across shopping, commercial, medical "
                "and residential zones in Pune and PCMC."
            ),
            time_period="midday",
            num_requests=130,
            num_drivers=200,
            origin_weights={},  # uniform scaled by avg_pickup_demand_weight
            dest_weights={},
            open_driver_share=0.28,
            end_of_shift_share=0.12,
        ),
    }


def _weighted_choice(rng: random.Random, items: List[str], weights: List[float]) -> str:
    return rng.choices(items, weights=weights, k=1)[0]


def generate_simulated_fleet_and_requests(
    scenario: ScenarioConfig,
    geo: PuneGeoGraph,
    seed: int = DEFAULT_RANDOM_SEED,
    num_requests_override: Optional[int] = None,
    num_drivers_override: Optional[int] = None,
) -> Tuple[List[Driver], List[RideRequest]]:
    """Generate a reproducible simulated Pune driver fleet and passenger request wave."""
    rng = random.Random(seed)
    loc_ids = list(geo.localities.keys())
    all_zones = sorted({loc.zone for loc in geo.localities.values()})
    veh_cats = list(VEHICLE_WEIGHTS.keys())
    veh_probs = list(VEHICLE_WEIGHTS.values())

    n_req = num_requests_override or scenario.num_requests
    n_drv = num_drivers_override or scenario.num_drivers

    orig_weights = [
        scenario.origin_weights.get(lid, geo.localities[lid].avg_pickup_demand_weight)
        for lid in loc_ids
    ]
    dest_weights = [
        scenario.dest_weights.get(lid, geo.localities[lid].avg_pickup_demand_weight)
        for lid in loc_ids
    ]

    hours = TIME_PERIODS[scenario.time_period]["hours"]

    # 1. Generate ride requests
    requests: List[RideRequest] = []
    for idx in range(1, n_req + 1):
        pickup = _weighted_choice(rng, loc_ids, orig_weights)
        dropoff = _weighted_choice(rng, loc_ids, dest_weights)
        attempts = 0
        while dropoff == pickup and attempts < 8:
            dropoff = _weighted_choice(rng, loc_ids, dest_weights)
            attempts += 1

        # Long-distance trips (>14 km) slightly more likely to request Cabs than Autos
        trip_km = geo.road_distance_km(pickup, dropoff)
        if trip_km > 15.0:
            v_probs = [0.24, 0.30, 0.34, 0.12]
        elif trip_km < 5.0:
            v_probs = [0.62, 0.18, 0.16, 0.04]
        else:
            v_probs = veh_probs
        veh = _weighted_choice(rng, veh_cats, v_probs)
        req_hour = rng.choice(hours)
        dur_min = geo.estimate_travel_minutes(
            pickup, dropoff, time_period=scenario.time_period, vehicle_category=veh
        )
        requests.append(
            RideRequest(
                request_id=f"REQ-{scenario.scenario_id[:3].upper()}-{idx:03d}",
                pickup_locality_id=pickup,
                dropoff_locality_id=dropoff,
                vehicle_category=veh,
                request_hour=req_hour,
                time_period=scenario.time_period,
                trip_distance_km=trip_km,
                trip_duration_min=dur_min,
                is_peripheral_dest=geo.localities[dropoff].is_peripheral,
                waiting_minutes=round(rng.uniform(1.0, 4.5), 1),
            )
        )

    # 2. Generate realistic Pune drivers with diverse dynamic preferences
    # Driver supply spatially tracks origin demand with natural spread
    supply_weights = [0.65 * w + 0.35 * geo.localities[lid].avg_pickup_demand_weight
                      for lid, w in zip(loc_ids, orig_weights)]

    # Match fleet vehicle category mix closely to demand mix so vehicle mismatch isn't artificial noise
    req_veh_counts = {v: sum(1 for r in requests if r.vehicle_category == v) for v in veh_cats}
    total_req = max(1, len(requests))
    fleet_veh_probs = [max(0.08, req_veh_counts[v] / total_req) for v in veh_cats]

    drivers: List[Driver] = []
    for idx in range(1, n_drv + 1):
        curr_loc = _weighted_choice(rng, loc_ids, supply_weights)
        veh = _weighted_choice(rng, veh_cats, fleet_veh_probs)
        curr_zone = geo.localities[curr_loc].zone

        # 60% currently operating in their home locality; 40% drifted elsewhere and want to work back
        if rng.random() < 0.60:
            pref_op = curr_loc
        else:
            pref_op = _weighted_choice(rng, loc_ids, dest_weights)

        open_any = rng.random() < scenario.open_driver_share
        end_of_shift = (not open_any) and (rng.random() < scenario.end_of_shift_share)

        pref_dests: List[str] = []
        pref_zones: List[str] = []
        shift_ret: Optional[str] = None
        mins_left = rng.randint(120, 360)

        if end_of_shift:
            # Driver wants a ride back toward home locality
            shift_ret = _weighted_choice(rng, loc_ids, dest_weights)
            pref_dests = [shift_ret]
            pref_zones = [geo.localities[shift_ret].zone]
            mins_left = rng.randint(25, 75)
        elif not open_any:
            # 55% declare 1–2 preferred destination corridors (e.g., heading toward Hinjawadi/Kharadi/Central)
            if rng.random() < 0.60:
                d1 = _weighted_choice(rng, loc_ids, dest_weights)
                pref_dests.append(d1)
                if rng.random() < 0.45:
                    d2 = _weighted_choice(rng, loc_ids, dest_weights)
                    if d2 != d1:
                        pref_dests.append(d2)
                pref_zones = sorted({geo.localities[d].zone for d in pref_dests})
            else:
                # Zone-loyal driver (e.g. prefers staying around Kothrud / Central / West_Residential)
                pref_zones = [geo.localities[pref_op].zone]
                if curr_zone not in pref_zones and rng.random() < 0.35:
                    pref_zones.append(curr_zone)
                # Prefer major hubs in their operating zone
                zone_locs = [l for l in loc_ids if geo.localities[l].zone in pref_zones]
                pref_dests = rng.sample(zone_locs, k=min(2, len(zone_locs)))
        else:
            pref_zones = list(all_zones)

        # Max pickup distance: Autos prefer shorter pickups (3.5–7.5 km), Cabs up to 6–12 km
        if veh == "auto_rickshaw":
            max_pickup = round(rng.uniform(4.0, 8.0), 1)
        else:
            max_pickup = round(rng.uniform(6.0, 12.0), 1)

        base_name = PUNE_DRIVER_NAMES[(idx - 1) % len(PUNE_DRIVER_NAMES)]
        suffix = "" if idx <= len(PUNE_DRIVER_NAMES) else f" #{(idx - 1) // len(PUNE_DRIVER_NAMES) + 1}"
        drivers.append(
            Driver(
                driver_id=f"DRV-{idx:03d}",
                driver_name=f"{base_name}{suffix}",
                vehicle_category=veh,
                current_locality_id=curr_loc,
                preferred_operating_locality_id=pref_op,
                preferred_destination_ids=pref_dests,
                preferred_zones=pref_zones,
                open_to_any_destination=open_any,
                end_of_shift_active=end_of_shift,
                shift_return_locality_id=shift_ret,
                minutes_to_shift_end=mins_left,
                max_pickup_km=max_pickup,
                rating=round(rng.uniform(4.3, 4.95), 2),
            )
        )

    return drivers, requests


def compute_metrics(
    run_id: str,
    scenario: ScenarioConfig,
    algorithm: str,
    preference_weight: float,
    allow_fallback_incentive: bool,
    num_drivers: int,
    results: List[MatchResult],
) -> SimulationMetrics:
    """Aggregate all six proposal KPIs plus destination equity metrics."""
    n_req = len(results)
    matched = [r for r in results if r.selected is not None]
    completed = [r for r in results if r.status == "completed" and r.selected is not None]
    cancelled = [r for r in results if r.status == "cancelled_by_driver"]
    unmatched = [r for r in results if r.status == "unmatched"]

    # Measure operational metrics over matched assignments (and completion rate over all requests)
    eval_pool = matched if matched else []
    waits = [r.selected.pickup_eta_min for r in eval_pool if r.selected]
    pickup_kms = [r.selected.pickup_distance_km for r in eval_pool if r.selected]
    empty_ret_kms = [r.selected.estimated_empty_return_km for r in eval_pool if r.selected]
    total_empty_kms = [r.selected.total_empty_km for r in eval_pool if r.selected]
    compats = [r.selected.preference_compatibility_score * 100.0 for r in eval_pool if r.selected]
    high_compat = [c for c in compats if c >= 70.0]
    inr_per_km = [r.selected.driver_net_inr_per_total_km for r in eval_pool if r.selected]
    fares = [r.selected.fare_breakdown.final_quoted_fare_inr for r in eval_pool if r.selected]
    incentives = [
        r.selected.fare_breakdown.upfront_fallback_incentive_inr for r in eval_pool if r.selected
    ]
    incentivized_count = sum(1 for inc in incentives if inc > 0.0)
    compliant = [1 if r.selected.fare_breakdown.is_compliant else 0 for r in eval_pool if r.selected]

    peripheral_reqs = [r for r in results if r.request.is_peripheral_dest]
    peripheral_completed = [r for r in peripheral_reqs if r.status == "completed"]
    peripheral_rate = (
        100.0 * len(peripheral_completed) / len(peripheral_reqs) if peripheral_reqs else 100.0
    )

    return SimulationMetrics(
        run_id=run_id,
        scenario_name=scenario.name,
        time_period=scenario.time_period,
        algorithm=algorithm,
        preference_weight=round(preference_weight, 2),
        allow_fallback_incentive=allow_fallback_incentive,
        num_requests=n_req,
        num_drivers=num_drivers,
        matched_requests=len(matched),
        completed_requests=len(completed),
        cancelled_requests=len(cancelled),
        unmatched_requests=len(unmatched),
        initial_match_rate_pct=round(100.0 * len(matched) / max(1, n_req), 2),
        effective_completion_rate_pct=round(100.0 * len(completed) / max(1, n_req), 2),
        cancellation_rate_pct=round(100.0 * len(cancelled) / max(1, len(matched)), 2),
        avg_pickup_wait_min=round(float(np.mean(waits)), 2) if waits else 0.0,
        p90_pickup_wait_min=round(float(np.percentile(waits, 90)), 2) if waits else 0.0,
        avg_pickup_distance_km=round(float(np.mean(pickup_kms)), 2) if pickup_kms else 0.0,
        avg_empty_return_km=round(float(np.mean(empty_ret_kms)), 2) if empty_ret_kms else 0.0,
        avg_total_empty_km=round(float(np.mean(total_empty_kms)), 2) if total_empty_kms else 0.0,
        total_empty_km=round(float(np.sum(total_empty_kms)), 1) if total_empty_kms else 0.0,
        avg_preference_compatibility_pct=round(float(np.mean(compats)), 1) if compats else 0.0,
        high_compatibility_share_pct=round(100.0 * len(high_compat) / max(1, len(compats)), 1),
        avg_driver_net_inr_per_total_km=round(float(np.mean(inr_per_km)), 2) if inr_per_km else 0.0,
        avg_passenger_fare_inr=round(float(np.mean(fares)), 1) if fares else 0.0,
        fare_compliance_rate_pct=round(100.0 * float(np.mean(compliant)), 1) if compliant else 100.0,
        peripheral_completion_rate_pct=round(peripheral_rate, 1),
        avg_upfront_incentive_inr=round(float(np.mean(incentives)), 2) if incentives else 0.0,
        incentivized_ride_share_pct=round(100.0 * incentivized_count / max(1, len(incentives)), 1),
    )


def run_scenario_comparison(
    scenario: ScenarioConfig,
    geo: PuneGeoGraph,
    preference_alpha: float = 0.72,
    allow_fallback_incentive: bool = True,
    seed: int = DEFAULT_RANDOM_SEED,
    num_requests_override: Optional[int] = None,
    num_drivers_override: Optional[int] = None,
) -> Dict[str, Tuple[SimulationMetrics, List[Driver], List[RideRequest], List[MatchResult]]]:
    """Run Baseline, CabWise Greedy and CabWise Hungarian Batch on identical inputs."""
    drivers, requests = generate_simulated_fleet_and_requests(
        scenario=scenario,
        geo=geo,
        seed=seed,
        num_requests_override=num_requests_override,
        num_drivers_override=num_drivers_override,
    )
    # Shared acceptance draws per request for variance-reduced paired evaluation
    draw_rng = random.Random(seed + 1000)
    shared_draws = {req.request_id: draw_rng.random() for req in requests}
    weights = MatchWeights.from_preference_alpha(preference_alpha)

    outputs: Dict[str, Tuple[SimulationMetrics, List[Driver], List[RideRequest], List[MatchResult]]] = {}
    for algo in ("baseline_nearest", "cabwise_greedy", "cabwise_batch_hungarian"):
        algo_pref_w = 0.0 if algo == "baseline_nearest" else preference_alpha
        algo_fb = False if algo == "baseline_nearest" else allow_fallback_incentive
        results = match_batch_fleet(
            requests=requests,
            drivers=drivers,
            geo=geo,
            algorithm=algo,
            weights=weights,
            allow_fallback_incentive=algo_fb,
            strict_preference_filter=False,
            seed=seed,
            acceptance_draws=shared_draws,
        )
        run_id = f"{scenario.scenario_id}__{algo}__a{int(algo_pref_w * 100)}__fb{int(algo_fb)}"
        metrics = compute_metrics(
            run_id=run_id,
            scenario=scenario,
            algorithm=algo,
            preference_weight=algo_pref_w,
            allow_fallback_incentive=algo_fb,
            num_drivers=len(drivers),
            results=results,
        )
        outputs[algo] = (metrics, drivers, requests, results)

    return outputs


FACTORIAL_CONDITIONS = [
    ("C1", "1. Nearest-Driver · Incentive OFF", "baseline_nearest", False),
    ("C2", "2. Nearest-Driver · Incentive ON (Rapido-style)", "baseline_nearest", True),
    ("C3", "3. Preference-Aware Hungarian · Incentive OFF", "cabwise_batch_hungarian", False),
    ("C4", "4. Preference-Aware Hungarian · Incentive ON (CabWise)", "cabwise_batch_hungarian", True),
]


def run_factorial_ablation(
    scenario: ScenarioConfig,
    geo: PuneGeoGraph,
    preference_alpha: float = 0.72,
    seed: int = DEFAULT_RANDOM_SEED,
    num_requests_override: Optional[int] = None,
    num_drivers_override: Optional[int] = None,
) -> Dict[str, Tuple[SimulationMetrics, List[Driver], List[RideRequest], List[MatchResult]]]:
    """Run a clean 2x2 factorial ablation separating Matching Policy vs. Upfront Incentive.

    Evaluates all 4 conditions on the exact same fleet, requests and paired acceptance draws:
      C1: Nearest-driver with incentive OFF (pure proximity baseline)
      C2: Nearest-driver with incentive ON  (Rapido-style user-added incentive)
      C3: Preference-aware Hungarian with incentive OFF (matching alone)
      C4: Preference-aware Hungarian with incentive ON  (CabWise combined)
    """
    drivers, requests = generate_simulated_fleet_and_requests(
        scenario=scenario,
        geo=geo,
        seed=seed,
        num_requests_override=num_requests_override,
        num_drivers_override=num_drivers_override,
    )
    draw_rng = random.Random(seed + 1000)
    shared_draws = {req.request_id: draw_rng.random() for req in requests}
    weights = MatchWeights.from_preference_alpha(preference_alpha)

    outputs: Dict[str, Tuple[SimulationMetrics, List[Driver], List[RideRequest], List[MatchResult]]] = {}
    for code, _label, algo, inc_on in FACTORIAL_CONDITIONS:
        algo_pref_w = 0.0 if algo == "baseline_nearest" else preference_alpha
        results = match_batch_fleet(
            requests=requests,
            drivers=drivers,
            geo=geo,
            algorithm=algo,
            weights=weights,
            allow_fallback_incentive=inc_on,
            strict_preference_filter=False,
            seed=seed,
            acceptance_draws=shared_draws,
        )
        run_id = f"{scenario.scenario_id}__{algo}__a{int(algo_pref_w * 100)}__fb{int(inc_on)}"
        metrics = compute_metrics(
            run_id=run_id,
            scenario=scenario,
            algorithm=algo,
            preference_weight=algo_pref_w,
            allow_fallback_incentive=inc_on,
            num_drivers=len(drivers),
            results=results,
        )
        outputs[code] = (metrics, drivers, requests, results)

    return outputs


def summarize_ablation_answers(
    ablation_outputs: Dict[str, Tuple[SimulationMetrics, List[Driver], List[RideRequest], List[MatchResult]]],
) -> dict:
    """Compute direct quantitative answers to the 3 causal ablation questions from C1..C4."""
    c1 = ablation_outputs["C1"][0]
    c2 = ablation_outputs["C2"][0]
    c3 = ablation_outputs["C3"][0]
    c4 = ablation_outputs["C4"][0]

    def pct_drop(old: float, new: float) -> float:
        return round(100.0 * (old - new) / old, 1) if old > 0 else 0.0

    return {
        "q1_matching_alone": {
            "comparison": "C3 (Hungarian · Incentive OFF) vs. C1 (Nearest · Incentive OFF)",
            "empty_km_saved_pct": pct_drop(c1.avg_total_empty_km, c3.avg_total_empty_km),
            "completion_gain_pp": round(c3.effective_completion_rate_pct - c1.effective_completion_rate_pct, 1),
            "compat_gain_pp": round(c3.avg_preference_compatibility_pct - c1.avg_preference_compatibility_pct, 1),
            "wait_delta_min": round(c3.avg_pickup_wait_min - c1.avg_pickup_wait_min, 2),
            "extra_passenger_cost_inr": round(c3.avg_upfront_incentive_inr - c1.avg_upfront_incentive_inr, 2),
            "driver_inr_km_gain": round(c3.avg_driver_net_inr_per_total_km - c1.avg_driver_net_inr_per_total_km, 2),
        },
        "q2_incentive_alone": {
            "comparison": "C2 (Nearest · Incentive ON / Rapido-style) vs. C1 (Nearest · Incentive OFF)",
            "empty_km_saved_pct": pct_drop(c1.avg_total_empty_km, c2.avg_total_empty_km),
            "completion_gain_pp": round(c2.effective_completion_rate_pct - c1.effective_completion_rate_pct, 1),
            "compat_gain_pp": round(c2.avg_preference_compatibility_pct - c1.avg_preference_compatibility_pct, 1),
            "extra_passenger_cost_inr": round(c2.avg_upfront_incentive_inr, 2),
            "incentivized_ride_share_pct": c2.incentivized_ride_share_pct,
            "driver_inr_km_gain": round(c2.avg_driver_net_inr_per_total_km - c1.avg_driver_net_inr_per_total_km, 2),
        },
        "q3_combined_synergy": {
            "comparison": "C4 (CabWise Combined) vs. C3 (Matching Only) & vs. C2 (Rapido-style Incentive Only)",
            "completion_gain_over_c3_pp": round(c4.effective_completion_rate_pct - c3.effective_completion_rate_pct, 1),
            "peripheral_gain_over_c3_pp": round(c4.peripheral_completion_rate_pct - c3.peripheral_completion_rate_pct, 1),
            "c4_extra_cost_inr": round(c4.avg_upfront_incentive_inr, 2),
            "c4_incentivized_share_pct": c4.incentivized_ride_share_pct,
            "completion_gain_over_c2_pp": round(c4.effective_completion_rate_pct - c2.effective_completion_rate_pct, 1),
            "empty_km_saved_vs_c2_pct": pct_drop(c2.avg_total_empty_km, c4.avg_total_empty_km),
            "fare_saved_vs_c2_inr": round(c2.avg_passenger_fare_inr - c4.avg_passenger_fare_inr, 1),
            "incentive_saved_vs_c2_inr": round(c2.avg_upfront_incentive_inr - c4.avg_upfront_incentive_inr, 2),
        },
    }


def run_tradeoff_sweep(
    scenario: ScenarioConfig,
    geo: PuneGeoGraph,
    seed: int = DEFAULT_RANDOM_SEED,
    supply_ratio: float = 1.05,
) -> pd.DataFrame:
    """Investigate the core capstone trade-off:
    How does increasing driver preference control (alpha: 0.0 -> 1.0) affect:
    - Passenger pickup wait time
    - Empty kilometres
    - Effective completion rate
    - Peripheral / hard-to-serve destination completion rate (Katraj, Wagholi, Kondhwa, Hinjawadi Ph3)

    Also compares:
    - 'CabWise (Soft Pref + Legal Upfront Fallback)' (balanced preference + capped upfront return assist)
    - 'Strict Driver Veto (Hard Filter, No Fallback)' (drivers reject any non-compatible trip -> service deserts!)
    """
    n_drv = max(30, int(round(scenario.num_requests * supply_ratio)))
    # Under strict-veto stress testing, evaluate realistic peak supply pressure
    stressed_scenario = ScenarioConfig(
        scenario_id=scenario.scenario_id,
        name=scenario.name,
        description=scenario.description,
        time_period=scenario.time_period,
        num_requests=scenario.num_requests,
        num_drivers=n_drv,
        origin_weights=scenario.origin_weights,
        dest_weights=scenario.dest_weights,
        open_driver_share=min(scenario.open_driver_share, 0.14),
        end_of_shift_share=scenario.end_of_shift_share,
    )
    drivers, requests = generate_simulated_fleet_and_requests(
        scenario=stressed_scenario, geo=geo, seed=seed
    )
    draw_rng = random.Random(seed + 2000)
    shared_draws = {req.request_id: draw_rng.random() for req in requests}

    rows = []
    alphas = [0.0, 0.20, 0.40, 0.55, 0.72, 0.85, 1.0]
    for alpha in alphas:
        weights = MatchWeights.from_preference_alpha(alpha)
        algo = "baseline_nearest" if alpha == 0.0 else "cabwise_batch_hungarian"
        results = match_batch_fleet(
            requests=requests,
            drivers=drivers,
            geo=geo,
            algorithm=algo,
            weights=weights,
            allow_fallback_incentive=(alpha > 0.0),
            strict_preference_filter=False,
            seed=seed,
            acceptance_draws=shared_draws,
        )
        m = compute_metrics(
            run_id=f"sweep_{scenario.scenario_id}_soft_{int(alpha * 100)}",
            scenario=stressed_scenario,
            algorithm=algo,
            preference_weight=alpha,
            allow_fallback_incentive=(alpha > 0.0),
            num_drivers=len(drivers),
            results=results,
        )
        rows.append(
            {
                "policy": "CabWise (Soft Pref + Legal Upfront Fallback)",
                "preference_alpha": alpha,
                "avg_pickup_wait_min": m.avg_pickup_wait_min,
                "avg_total_empty_km": m.avg_total_empty_km,
                "effective_completion_rate_pct": m.effective_completion_rate_pct,
                "cancellation_rate_pct": m.cancellation_rate_pct,
                "peripheral_completion_rate_pct": m.peripheral_completion_rate_pct,
                "avg_preference_compatibility_pct": m.avg_preference_compatibility_pct,
                "avg_driver_net_inr_per_total_km": m.avg_driver_net_inr_per_total_km,
                "unmatched_rate_pct": round(100.0 * m.unmatched_requests / max(1, m.num_requests), 1),
            }
        )

    # Compare against Strict Driver Veto (Hard Preference Filter, No Fallback) across alphas
    for alpha in (0.40, 0.72, 1.0):
        weights = MatchWeights.from_preference_alpha(alpha)
        results = match_batch_fleet(
            requests=requests,
            drivers=drivers,
            geo=geo,
            algorithm="cabwise_batch_hungarian",
            weights=weights,
            allow_fallback_incentive=False,
            strict_preference_filter=True,
            seed=seed,
            acceptance_draws=shared_draws,
        )
        m = compute_metrics(
            run_id=f"sweep_{scenario.scenario_id}_strict_{int(alpha * 100)}",
            scenario=stressed_scenario,
            algorithm="cabwise_strict_veto",
            preference_weight=alpha,
            allow_fallback_incentive=False,
            num_drivers=len(drivers),
            results=results,
        )
        rows.append(
            {
                "policy": "Strict Driver Veto (Hard Filter, No Fallback)",
                "preference_alpha": alpha,
                "avg_pickup_wait_min": m.avg_pickup_wait_min,
                "avg_total_empty_km": m.avg_total_empty_km,
                "effective_completion_rate_pct": m.effective_completion_rate_pct,
                "cancellation_rate_pct": m.cancellation_rate_pct,
                "peripheral_completion_rate_pct": m.peripheral_completion_rate_pct,
                "avg_preference_compatibility_pct": m.avg_preference_compatibility_pct,
                "avg_driver_net_inr_per_total_km": m.avg_driver_net_inr_per_total_km,
                "unmatched_rate_pct": round(100.0 * m.unmatched_requests / max(1, m.num_requests), 1),
            }
        )

    return pd.DataFrame(rows)


def build_flagship_demo_presets(geo: PuneGeoGraph) -> Dict[str, dict]:
    """Curated live interactive scenarios directly illustrating CabWise's core thesis."""
    # Preset 1: Exact example from the CabWise Capstone Proposal!
    kothrud_hinj_dist = geo.road_distance_km("kothrud", "hinjawadi_p1")
    kothrud_hinj_dur = geo.estimate_travel_minutes("kothrud", "hinjawadi_p1", "morning", "sedan_cab")

    # Preset 2: Pune Railway Station -> Katraj (Peripheral / Fallback Transparency Demo)
    stn_katraj_dist = geo.road_distance_km("pune_station", "katraj")
    stn_katraj_dur = geo.estimate_travel_minutes("pune_station", "katraj", "night", "auto_rickshaw")

    # Preset 3: Swargate -> Kharadi EON IT Park (End-of-Shift Return Alignment)
    swar_khar_dist = geo.road_distance_km("swargate", "kharadi")
    swar_khar_dur = geo.estimate_travel_minutes("swargate", "kharadi", "evening", "mini_cab")

    # Preset 4: Baner -> Pune Airport (Lohegaon) Early Morning
    baner_air_dist = geo.road_distance_km("baner", "pune_airport")
    baner_air_dur = geo.estimate_travel_minutes("baner", "pune_airport", "night", "sedan_cab")

    return {
        "kothrud_to_hinjawadi": {
            "title": "Flagship Proposal Case: Kothrud → Hinjawadi Phase 1 (Morning)",
            "summary": (
                "The exact scenario from the CabWise proposal: nearest driver Rajesh in Kothrud "
                "prefers Central/Kothrud and risks an empty return from Hinjawadi (~12.2 km total empty), "
                "while Sandeep nearby in Deccan (4.6 km away) explicitly wants to head toward Hinjawadi Phase 1."
            ),
            "request": RideRequest(
                request_id="DEMO-001",
                pickup_locality_id="kothrud",
                dropoff_locality_id="hinjawadi_p1",
                vehicle_category="sedan_cab",
                request_hour=9,
                time_period="morning",
                trip_distance_km=kothrud_hinj_dist,
                trip_duration_min=kothrud_hinj_dur,
                is_peripheral_dest=False,
                waiting_minutes=2.0,
                passenger_label="Daily IT Commuter (Kothrud → Hinjawadi Ph1)",
            ),
            "drivers": [
                Driver(
                    driver_id="DRV-A1",
                    driver_name="Rajesh Kulkarni",
                    vehicle_category="sedan_cab",
                    current_locality_id="kothrud",
                    preferred_operating_locality_id="kothrud",
                    preferred_destination_ids=["deccan", "shivajinagar"],
                    preferred_zones=["Central", "West_Residential"],
                    open_to_any_destination=False,
                    end_of_shift_active=False,
                    max_pickup_km=6.0,
                    rating=4.8,
                ),
                Driver(
                    driver_id="DRV-A2",
                    driver_name="Sandeep Pawar",
                    vehicle_category="sedan_cab",
                    current_locality_id="deccan",
                    preferred_operating_locality_id="hinjawadi_p1",
                    preferred_destination_ids=["hinjawadi_p1", "wakad"],
                    preferred_zones=["West_IT"],
                    open_to_any_destination=False,
                    end_of_shift_active=False,
                    max_pickup_km=8.0,
                    rating=4.85,
                ),
                Driver(
                    driver_id="DRV-A3",
                    driver_name="Vikram Deshmukh",
                    vehicle_category="sedan_cab",
                    current_locality_id="warje",
                    preferred_operating_locality_id="kothrud",
                    preferred_destination_ids=["swargate", "katraj"],
                    preferred_zones=["South_Peripheral", "Central"],
                    open_to_any_destination=False,
                    end_of_shift_active=True,
                    shift_return_locality_id="katraj",
                    minutes_to_shift_end=45,
                    max_pickup_km=7.0,
                    rating=4.6,
                ),
                Driver(
                    driver_id="DRV-A4",
                    driver_name="Mahesh Jadhav",
                    vehicle_category="sedan_cab",
                    current_locality_id="warje",
                    preferred_operating_locality_id="warje",
                    preferred_destination_ids=[],
                    preferred_zones=[],
                    open_to_any_destination=True,
                    end_of_shift_active=False,
                    max_pickup_km=9.0,
                    rating=4.7,
                ),
                Driver(
                    driver_id="DRV-A5",
                    driver_name="Pravin Shinde",
                    vehicle_category="sedan_cab",
                    current_locality_id="pashan",
                    preferred_operating_locality_id="wakad",
                    preferred_destination_ids=["hinjawadi_p1"],
                    preferred_zones=["West_IT"],
                    open_to_any_destination=False,
                    end_of_shift_active=False,
                    max_pickup_km=10.0,
                    rating=4.9,
                ),
            ],
        },
        "station_to_katraj_fallback": {
            "title": "Fallback Fare Transparency: Pune Station → Katraj (Late Night Auto)",
            "summary": (
                "No nearby auto driver prefers Katraj at 1:00 AM due to low return demand. "
                "Instead of off-app haggling, CabWise shows the legal 25% night tariff + "
                "transparent, capped upfront return-assist (≤ 1.50× RTA)."
            ),
            "request": RideRequest(
                request_id="DEMO-002",
                pickup_locality_id="pune_station",
                dropoff_locality_id="katraj",
                vehicle_category="auto_rickshaw",
                request_hour=1,
                time_period="night",
                trip_distance_km=stn_katraj_dist,
                trip_duration_min=stn_katraj_dur,
                is_peripheral_dest=True,
                waiting_minutes=3.0,
                passenger_label="Late-Night Train Arrival (Pune Station → Katraj)",
            ),
            "drivers": [
                Driver(
                    driver_id="DRV-B1",
                    driver_name="Sachin More",
                    vehicle_category="auto_rickshaw",
                    current_locality_id="pune_station",
                    preferred_operating_locality_id="pune_station",
                    preferred_destination_ids=["viman_nagar", "koregaon_park"],
                    preferred_zones=["Central", "East_IT"],
                    open_to_any_destination=False,
                    max_pickup_km=5.0,
                    rating=4.6,
                ),
                Driver(
                    driver_id="DRV-B2",
                    driver_name="Ganesh Bhosale",
                    vehicle_category="auto_rickshaw",
                    current_locality_id="camp",
                    preferred_operating_locality_id="swargate",
                    preferred_destination_ids=["swargate", "camp"],
                    preferred_zones=["Central"],
                    open_to_any_destination=False,
                    max_pickup_km=6.0,
                    rating=4.75,
                ),
                Driver(
                    driver_id="DRV-B3",
                    driver_name="Imran Shaikh",
                    vehicle_category="auto_rickshaw",
                    current_locality_id="swargate",
                    preferred_operating_locality_id="swargate",
                    preferred_destination_ids=["deccan"],
                    preferred_zones=["Central"],
                    open_to_any_destination=False,
                    max_pickup_km=6.5,
                    rating=4.8,
                ),
            ],
        },
        "swargate_to_kharadi_eos": {
            "title": "End-of-Shift Return Matching: Swargate → Kharadi (Evening)",
            "summary": (
                "An evening commuter needs a Mini Cab from Swargate to Kharadi. A driver in Camp "
                "finishing their shift and heading home to Kharadi gets prioritized over a Swargate "
                "driver who wants to stay in South/Central Pune."
            ),
            "request": RideRequest(
                request_id="DEMO-003",
                pickup_locality_id="swargate",
                dropoff_locality_id="kharadi",
                vehicle_category="mini_cab",
                request_hour=19,
                time_period="evening",
                trip_distance_km=swar_khar_dist,
                trip_duration_min=swar_khar_dur,
                is_peripheral_dest=False,
                waiting_minutes=2.0,
                passenger_label="Evening Commuter (Swargate → Kharadi EON)",
            ),
            "drivers": [
                Driver(
                    driver_id="DRV-C1",
                    driver_name="Dinesh Patil",
                    vehicle_category="mini_cab",
                    current_locality_id="swargate",
                    preferred_operating_locality_id="swargate",
                    preferred_destination_ids=["kothrud", "katraj"],
                    preferred_zones=["Central", "South_Peripheral"],
                    open_to_any_destination=False,
                    max_pickup_km=6.0,
                    rating=4.65,
                ),
                Driver(
                    driver_id="DRV-C2",
                    driver_name="Amol Kale",
                    vehicle_category="mini_cab",
                    current_locality_id="camp",
                    preferred_operating_locality_id="kharadi",
                    preferred_destination_ids=["kharadi"],
                    preferred_zones=["East_IT"],
                    open_to_any_destination=False,
                    end_of_shift_active=True,
                    shift_return_locality_id="kharadi",
                    minutes_to_shift_end=50,
                    max_pickup_km=8.0,
                    rating=4.9,
                ),
                Driver(
                    driver_id="DRV-C3",
                    driver_name="Yogesh Chavan",
                    vehicle_category="mini_cab",
                    current_locality_id="deccan",
                    preferred_operating_locality_id="deccan",
                    preferred_destination_ids=[],
                    preferred_zones=[],
                    open_to_any_destination=True,
                    max_pickup_km=8.0,
                    rating=4.7,
                ),
            ],
        },
        "baner_to_airport": {
            "title": "Cross-City Airport Run: Baner → Pune Airport (Early Morning)",
            "summary": (
                "Early 4:00 AM airport transfer across Pune. CabWise picks an Aundh driver "
                "headed toward Viman Nagar / Airport rather than a Baner driver loyal to West IT."
            ),
            "request": RideRequest(
                request_id="DEMO-004",
                pickup_locality_id="baner",
                dropoff_locality_id="pune_airport",
                vehicle_category="sedan_cab",
                request_hour=4,
                time_period="night",
                trip_distance_km=baner_air_dist,
                trip_duration_min=baner_air_dur,
                is_peripheral_dest=False,
                waiting_minutes=2.0,
                passenger_label="Early Flight Traveler (Baner → Pune Airport)",
            ),
            "drivers": [
                Driver(
                    driver_id="DRV-D1",
                    driver_name="Nitin Gaikwad",
                    vehicle_category="sedan_cab",
                    current_locality_id="baner",
                    preferred_operating_locality_id="baner",
                    preferred_destination_ids=["hinjawadi_p1", "wakad"],
                    preferred_zones=["West_IT"],
                    open_to_any_destination=False,
                    max_pickup_km=6.0,
                    rating=4.7,
                ),
                Driver(
                    driver_id="DRV-D2",
                    driver_name="Santosh Kadam",
                    vehicle_category="sedan_cab",
                    current_locality_id="aundh",
                    preferred_operating_locality_id="viman_nagar",
                    preferred_destination_ids=["pune_airport", "viman_nagar"],
                    preferred_zones=["East_Transit", "East_IT"],
                    open_to_any_destination=False,
                    max_pickup_km=8.0,
                    rating=4.88,
                ),
                Driver(
                    driver_id="DRV-D3",
                    driver_name="Ramesh Mane",
                    vehicle_category="sedan_cab",
                    current_locality_id="balewadi",
                    preferred_operating_locality_id="balewadi",
                    preferred_destination_ids=[],
                    preferred_zones=[],
                    open_to_any_destination=True,
                    max_pickup_km=9.0,
                    rating=4.65,
                ),
            ],
        },
    }
