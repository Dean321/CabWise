"""Core domain data structures for CabWise."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Locality:
    locality_id: str
    name: str
    landmark: str
    zone: str
    locality_type: str  # transit_hub, it_hub, residential, commercial, peripheral
    lat: float
    lon: float
    return_demand: Dict[str, float]
    avg_pickup_demand_weight: float
    notes: str = ""

    @property
    def is_peripheral(self) -> bool:
        return self.locality_type == "peripheral"


@dataclass(frozen=True)
class RoadSegment:
    origin_id: str
    dest_id: str
    road_distance_km: float
    base_duration_min: float
    haversine_km: float
    circuity_factor: float
    bearing_deg: float
    data_source: str


@dataclass(frozen=True)
class FareTariff:
    vehicle_category: str
    display_name: str
    rta_base_fare_inr: float
    rta_base_distance_km: float
    aggregator_min_distance_km: float
    per_km_rate_inr: float
    waiting_per_min_inr: float
    night_surcharge_pct: float
    legal_min_multiplier: float
    legal_max_multiplier: float
    driver_min_share_pct: float
    fuel_cost_per_km_inr: float
    regulatory_reference: str


@dataclass
class FareBreakdown:
    vehicle_category: str
    display_name: str
    trip_distance_km: float
    billable_distance_km: float
    is_night_hours: bool
    waiting_minutes: float
    rta_base_component_inr: float
    distance_component_inr: float
    waiting_component_inr: float
    night_surcharge_inr: float
    rta_standard_fare_inr: float
    demand_flex_multiplier: float
    upfront_fallback_incentive_inr: float
    final_quoted_fare_inr: float
    effective_multiplier: float
    legal_min_fare_inr: float
    legal_max_fare_inr: float
    driver_net_payout_inr: float
    platform_fee_inr: float
    driver_share_pct: float
    is_compliant: bool
    compliance_status: str
    explanation: str


@dataclass
class Driver:
    driver_id: str
    driver_name: str
    vehicle_category: str
    current_locality_id: str
    preferred_operating_locality_id: str
    preferred_destination_ids: List[str] = field(default_factory=list)
    preferred_zones: List[str] = field(default_factory=list)
    open_to_any_destination: bool = False
    end_of_shift_active: bool = False
    shift_return_locality_id: Optional[str] = None
    minutes_to_shift_end: int = 180
    max_pickup_km: float = 6.0
    rating: float = 4.7
    is_available: bool = True


@dataclass
class RideRequest:
    request_id: str
    pickup_locality_id: str
    dropoff_locality_id: str
    vehicle_category: str
    request_hour: int
    time_period: str
    trip_distance_km: float
    trip_duration_min: float
    is_peripheral_dest: bool = False
    waiting_minutes: float = 2.0
    passenger_label: str = ""


@dataclass
class CandidateEvaluation:
    driver: Driver
    eligible: bool
    ineligible_reason: Optional[str]
    pickup_distance_km: float
    pickup_eta_min: float
    estimated_empty_return_km: float
    total_empty_km: float
    pickup_score: float                  # 0..1
    destination_compat_score: float      # 0..1
    empty_km_score: float                # 0..1
    operating_zone_score: float          # 0..1
    preference_compatibility_score: float  # 0..1 combined driver-side compatibility
    composite_score: float               # 0..1 overall matching utility
    is_preference_compatible: bool
    requires_fallback_incentive: bool
    fare_breakdown: FareBreakdown
    driver_acceptance_prob: float        # 0..1 modeled probability driver accepts without cancelling
    driver_net_inr_per_total_km: float
    match_reasons: List[str] = field(default_factory=list)


@dataclass
class MatchResult:
    request: RideRequest
    algorithm: str
    status: str  # 'completed', 'cancelled_by_driver', 'unmatched'
    selected: Optional[CandidateEvaluation]
    candidates_evaluated: List[CandidateEvaluation] = field(default_factory=list)
    note: str = ""


@dataclass
class SimulationMetrics:
    run_id: str
    scenario_name: str
    time_period: str
    algorithm: str
    preference_weight: float
    allow_fallback_incentive: bool
    num_requests: int
    num_drivers: int
    matched_requests: int
    completed_requests: int
    cancelled_requests: int
    unmatched_requests: int
    initial_match_rate_pct: float
    effective_completion_rate_pct: float
    cancellation_rate_pct: float
    avg_pickup_wait_min: float
    p90_pickup_wait_min: float
    avg_pickup_distance_km: float
    avg_empty_return_km: float
    avg_total_empty_km: float
    total_empty_km: float
    avg_preference_compatibility_pct: float
    high_compatibility_share_pct: float
    avg_driver_net_inr_per_total_km: float
    avg_passenger_fare_inr: float
    fare_compliance_rate_pct: float
    peripheral_completion_rate_pct: float
    avg_upfront_incentive_inr: float = 0.0
    incentivized_ride_share_pct: float = 0.0
