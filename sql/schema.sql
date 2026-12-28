-- CabWise Relational Database Schema (SQLite)
-- Captures Pune geospatial network, verified RTA tariffs, dynamic driver preferences,
-- simulated ride requests, matching decisions and evaluation benchmarks.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS localities (
    locality_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    landmark TEXT NOT NULL,
    zone TEXT NOT NULL,
    locality_type TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    return_demand_morning REAL NOT NULL,
    return_demand_midday REAL NOT NULL,
    return_demand_evening REAL NOT NULL,
    return_demand_night REAL NOT NULL,
    avg_pickup_demand_weight REAL NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS road_matrix (
    origin_id TEXT NOT NULL,
    dest_id TEXT NOT NULL,
    road_distance_km REAL NOT NULL,
    base_duration_min REAL NOT NULL,
    haversine_km REAL NOT NULL,
    circuity_factor REAL NOT NULL,
    bearing_deg REAL NOT NULL,
    data_source TEXT NOT NULL, -- 'osrm_osm' or 'calibrated_circuity'
    PRIMARY KEY (origin_id, dest_id),
    FOREIGN KEY (origin_id) REFERENCES localities(locality_id),
    FOREIGN KEY (dest_id) REFERENCES localities(locality_id)
);

CREATE TABLE IF NOT EXISTS fare_tariffs (
    vehicle_category TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    rta_base_fare_inr REAL NOT NULL,
    rta_base_distance_km REAL NOT NULL,
    aggregator_min_distance_km REAL NOT NULL,
    per_km_rate_inr REAL NOT NULL,
    waiting_per_min_inr REAL NOT NULL,
    night_surcharge_pct REAL NOT NULL,        -- 0.25 (25% from 00:00 to 05:00)
    legal_min_multiplier REAL NOT NULL,       -- 0.75 (Maharashtra Aggregator Rules 2026)
    legal_max_multiplier REAL NOT NULL,       -- 1.50 (Maharashtra Aggregator Rules 2026)
    driver_min_share_pct REAL NOT NULL,       -- 0.80 (80% minimum payout share)
    fuel_cost_per_km_inr REAL NOT NULL,
    regulatory_reference TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    scenario_name TEXT NOT NULL,
    time_period TEXT NOT NULL,
    algorithm TEXT NOT NULL,                  -- 'baseline_nearest', 'cabwise_greedy', 'cabwise_batch_hungarian'
    preference_weight REAL NOT NULL,
    allow_fallback_incentive INTEGER NOT NULL,
    num_requests INTEGER NOT NULL,
    num_drivers INTEGER NOT NULL,
    matched_requests INTEGER NOT NULL,
    completed_requests INTEGER NOT NULL,
    cancelled_requests INTEGER NOT NULL,
    unmatched_requests INTEGER NOT NULL,
    initial_match_rate_pct REAL NOT NULL,
    effective_completion_rate_pct REAL NOT NULL,
    cancellation_rate_pct REAL NOT NULL,
    avg_pickup_wait_min REAL NOT NULL,
    p90_pickup_wait_min REAL NOT NULL,
    avg_pickup_distance_km REAL NOT NULL,
    avg_empty_return_km REAL NOT NULL,
    avg_total_empty_km REAL NOT NULL,
    total_empty_km REAL NOT NULL,
    avg_preference_compatibility_pct REAL NOT NULL,
    high_compatibility_share_pct REAL NOT NULL,
    avg_driver_net_inr_per_total_km REAL NOT NULL,
    avg_passenger_fare_inr REAL NOT NULL,
    avg_upfront_incentive_inr REAL NOT NULL DEFAULT 0.0,
    incentivized_ride_share_pct REAL NOT NULL DEFAULT 0.0,
    fare_compliance_rate_pct REAL NOT NULL,
    peripheral_completion_rate_pct REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drivers (
    driver_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    driver_name TEXT NOT NULL,
    vehicle_category TEXT NOT NULL,
    current_locality_id TEXT NOT NULL,
    preferred_operating_locality_id TEXT NOT NULL,
    preferred_destination_ids TEXT NOT NULL,  -- comma-separated locality_ids
    preferred_zones TEXT NOT NULL,            -- comma-separated zones
    open_to_any_destination INTEGER NOT NULL, -- 0 or 1
    end_of_shift_active INTEGER NOT NULL,     -- 0 or 1
    shift_return_locality_id TEXT,
    minutes_to_shift_end INTEGER NOT NULL,
    max_pickup_km REAL NOT NULL,
    rating REAL NOT NULL,
    PRIMARY KEY (driver_id, run_id),
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id),
    FOREIGN KEY (current_locality_id) REFERENCES localities(locality_id),
    FOREIGN KEY (preferred_operating_locality_id) REFERENCES localities(locality_id)
);

CREATE TABLE IF NOT EXISTS ride_requests (
    request_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    pickup_locality_id TEXT NOT NULL,
    dropoff_locality_id TEXT NOT NULL,
    vehicle_category TEXT NOT NULL,
    request_hour INTEGER NOT NULL,
    trip_distance_km REAL NOT NULL,
    trip_duration_min REAL NOT NULL,
    is_peripheral_dest INTEGER NOT NULL,
    rta_base_fare_inr REAL NOT NULL,
    PRIMARY KEY (request_id, run_id),
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id),
    FOREIGN KEY (pickup_locality_id) REFERENCES localities(locality_id),
    FOREIGN KEY (dropoff_locality_id) REFERENCES localities(locality_id)
);

CREATE TABLE IF NOT EXISTS match_assignments (
    assignment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    driver_id TEXT,
    algorithm TEXT NOT NULL,
    status TEXT NOT NULL,                     -- 'completed', 'cancelled_by_driver', 'unmatched'
    pickup_distance_km REAL,
    pickup_eta_min REAL,
    estimated_empty_return_km REAL,
    total_empty_km REAL,
    preference_compatibility_score REAL,      -- 0.0 to 1.0
    composite_match_score REAL,
    driver_acceptance_prob REAL,
    quoted_fare_inr REAL,
    rta_base_fare_inr REAL,
    fare_multiplier REAL,
    upfront_fallback_incentive_inr REAL,
    driver_net_payout_inr REAL,
    driver_net_inr_per_total_km REAL,
    is_fare_compliant INTEGER NOT NULL,
    match_reason TEXT,
    FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_match_run_algo ON match_assignments(run_id, algorithm);
CREATE INDEX IF NOT EXISTS idx_match_status ON match_assignments(status);
CREATE INDEX IF NOT EXISTS idx_req_run_dest ON ride_requests(run_id, dropoff_locality_id);
CREATE INDEX IF NOT EXISTS idx_road_origin ON road_matrix(origin_id);
