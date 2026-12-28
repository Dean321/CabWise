-- CabWise Analytical SQL Views
-- Demonstrates SQL-based evaluation of matching performance, 2x2 factorial ablation
-- (Preference Matching vs. Rapido-style Upfront Incentive), destination service equity,
-- driver unit economics and fare compliance.

-- Standard headline filter: pure baseline (C1: incentive OFF) vs. CabWise Greedy & Hungarian (incentive ON)
-- Factorial ablation views below expose all 4 conditions (C1, C2, C3, C4) side by side.

-- 1. Head-to-head Scenario Comparison: Baseline (Incentive OFF) vs. CabWise Greedy vs. CabWise Batch (Hungarian)
DROP VIEW IF EXISTS vw_algorithm_comparison;
CREATE VIEW vw_algorithm_comparison AS
SELECT
    scenario_name,
    time_period,
    algorithm,
    ROUND(preference_weight, 2) AS pref_weight,
    num_requests,
    completed_requests,
    cancelled_requests,
    unmatched_requests,
    ROUND(initial_match_rate_pct, 1) AS initial_match_rate_pct,
    ROUND(effective_completion_rate_pct, 1) AS effective_completion_rate_pct,
    ROUND(cancellation_rate_pct, 1) AS cancellation_rate_pct,
    ROUND(avg_pickup_wait_min, 2) AS avg_pickup_wait_min,
    ROUND(p90_pickup_wait_min, 2) AS p90_pickup_wait_min,
    ROUND(avg_total_empty_km, 2) AS avg_total_empty_km,
    ROUND(avg_preference_compatibility_pct, 1) AS avg_pref_compat_pct,
    ROUND(avg_driver_net_inr_per_total_km, 2) AS driver_inr_per_total_km,
    ROUND(avg_passenger_fare_inr, 1) AS avg_passenger_fare_inr,
    ROUND(avg_upfront_incentive_inr, 2) AS avg_upfront_incentive_inr,
    ROUND(incentivized_ride_share_pct, 1) AS incentivized_ride_share_pct,
    ROUND(fare_compliance_rate_pct, 1) AS fare_compliance_pct,
    ROUND(peripheral_completion_rate_pct, 1) AS peripheral_completion_pct
FROM evaluation_runs
WHERE (algorithm = 'baseline_nearest' AND allow_fallback_incentive = 0)
   OR (algorithm IN ('cabwise_greedy', 'cabwise_batch_hungarian') AND allow_fallback_incentive = 1)
ORDER BY scenario_name, algorithm;

-- 2. Delta Improvement of CabWise (Batch Hungarian) over Baseline (Incentive OFF) per Scenario
DROP VIEW IF EXISTS vw_cabwise_vs_baseline_delta;
CREATE VIEW vw_cabwise_vs_baseline_delta AS
WITH base AS (
    SELECT * FROM evaluation_runs
    WHERE algorithm = 'baseline_nearest' AND allow_fallback_incentive = 0
),
cw AS (
    SELECT * FROM evaluation_runs
    WHERE algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 1
)
SELECT
    cw.scenario_name,
    cw.time_period,
    ROUND(base.avg_total_empty_km, 2) AS baseline_empty_km,
    ROUND(cw.avg_total_empty_km, 2) AS cabwise_empty_km,
    ROUND(100.0 * (base.avg_total_empty_km - cw.avg_total_empty_km) / NULLIF(base.avg_total_empty_km, 0), 1) AS empty_km_reduction_pct,
    ROUND(base.avg_pickup_wait_min, 2) AS baseline_wait_min,
    ROUND(cw.avg_pickup_wait_min, 2) AS cabwise_wait_min,
    ROUND(cw.avg_pickup_wait_min - base.avg_pickup_wait_min, 2) AS wait_delta_min,
    ROUND(base.effective_completion_rate_pct, 1) AS baseline_completion_pct,
    ROUND(cw.effective_completion_rate_pct, 1) AS cabwise_completion_pct,
    ROUND(cw.effective_completion_rate_pct - base.effective_completion_rate_pct, 1) AS completion_gain_pp,
    ROUND(base.avg_preference_compatibility_pct, 1) AS baseline_compat_pct,
    ROUND(cw.avg_preference_compatibility_pct, 1) AS cabwise_compat_pct,
    ROUND(base.avg_driver_net_inr_per_total_km, 2) AS baseline_driver_inr_km,
    ROUND(cw.avg_driver_net_inr_per_total_km, 2) AS cabwise_driver_inr_km,
    ROUND(100.0 * (cw.avg_driver_net_inr_per_total_km - base.avg_driver_net_inr_per_total_km) / NULLIF(base.avg_driver_net_inr_per_total_km, 0), 1) AS earnings_per_km_gain_pct
FROM cw
JOIN base ON cw.scenario_name = base.scenario_name;

-- 3. 2x2 Factorial Ablation View: Isolating Matching Policy vs. Upfront Incentive (Rapido-style vs. CabWise)
DROP VIEW IF EXISTS vw_factorial_ablation;
CREATE VIEW vw_factorial_ablation AS
SELECT
    scenario_name,
    time_period,
    CASE
        WHEN algorithm = 'baseline_nearest' AND allow_fallback_incentive = 0 THEN 'C1'
        WHEN algorithm = 'baseline_nearest' AND allow_fallback_incentive = 1 THEN 'C2'
        WHEN algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 0 THEN 'C3'
        WHEN algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 1 THEN 'C4'
    END AS condition_code,
    CASE
        WHEN algorithm = 'baseline_nearest' AND allow_fallback_incentive = 0 THEN '1. Nearest-Driver · Incentive OFF'
        WHEN algorithm = 'baseline_nearest' AND allow_fallback_incentive = 1 THEN '2. Nearest-Driver · Incentive ON (Rapido-style)'
        WHEN algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 0 THEN '3. Preference-Aware Hungarian · Incentive OFF'
        WHEN algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 1 THEN '4. Preference-Aware Hungarian · Incentive ON (CabWise)'
    END AS condition_label,
    algorithm,
    allow_fallback_incentive AS incentive_on,
    num_requests,
    completed_requests,
    cancelled_requests,
    ROUND(effective_completion_rate_pct, 1) AS effective_completion_pct,
    ROUND(cancellation_rate_pct, 1) AS cancellation_rate_pct,
    ROUND(avg_pickup_wait_min, 2) AS avg_pickup_wait_min,
    ROUND(avg_total_empty_km, 2) AS avg_total_empty_km,
    ROUND(avg_preference_compatibility_pct, 1) AS avg_pref_compat_pct,
    ROUND(avg_passenger_fare_inr, 1) AS avg_passenger_fare_inr,
    ROUND(avg_upfront_incentive_inr, 2) AS avg_upfront_incentive_inr,
    ROUND(incentivized_ride_share_pct, 1) AS incentivized_rides_pct,
    ROUND(avg_driver_net_inr_per_total_km, 2) AS driver_inr_per_total_km,
    ROUND(peripheral_completion_rate_pct, 1) AS peripheral_completion_pct,
    ROUND(fare_compliance_rate_pct, 1) AS fare_compliance_pct
FROM evaluation_runs
WHERE algorithm IN ('baseline_nearest', 'cabwise_batch_hungarian')
ORDER BY scenario_name, condition_code;

-- 4. Direct Answers to the 3 Causal Ablation Questions per Pune Scenario
DROP VIEW IF EXISTS vw_ablation_three_questions;
CREATE VIEW vw_ablation_three_questions AS
WITH
    c1 AS (SELECT * FROM evaluation_runs WHERE algorithm = 'baseline_nearest' AND allow_fallback_incentive = 0),
    c2 AS (SELECT * FROM evaluation_runs WHERE algorithm = 'baseline_nearest' AND allow_fallback_incentive = 1),
    c3 AS (SELECT * FROM evaluation_runs WHERE algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 0),
    c4 AS (SELECT * FROM evaluation_runs WHERE algorithm = 'cabwise_batch_hungarian' AND allow_fallback_incentive = 1)
SELECT
    c1.scenario_name,
    c1.time_period,
    -- Q1: Does preference matching help by itself? (C3 vs C1)
    ROUND(c3.effective_completion_rate_pct - c1.effective_completion_rate_pct, 1) AS q1_matching_completion_gain_pp,
    ROUND(100.0 * (c1.avg_total_empty_km - c3.avg_total_empty_km) / NULLIF(c1.avg_total_empty_km, 0), 1) AS q1_matching_empty_km_saved_pct,
    ROUND(c3.avg_upfront_incentive_inr, 2) AS q1_matching_extra_fare_inr,
    -- Q2: Does the incentive help by itself (Rapido-style)? (C2 vs C1)
    ROUND(c2.effective_completion_rate_pct - c1.effective_completion_rate_pct, 1) AS q2_incentive_completion_gain_pp,
    ROUND(100.0 * (c1.avg_total_empty_km - c2.avg_total_empty_km) / NULLIF(c1.avg_total_empty_km, 0), 1) AS q2_incentive_empty_km_saved_pct,
    ROUND(c2.avg_upfront_incentive_inr, 2) AS q2_rapido_extra_fare_inr,
    ROUND(c2.incentivized_ride_share_pct, 1) AS q2_rapido_rides_paying_extra_pct,
    -- Q3: Does combining both produce additional benefit? (C4 vs C3 & C4 vs C2)
    ROUND(c4.effective_completion_rate_pct - c3.effective_completion_rate_pct, 1) AS q3_combined_gain_over_matching_pp,
    ROUND(c4.peripheral_completion_rate_pct - c3.peripheral_completion_rate_pct, 1) AS q3_peripheral_gain_over_matching_pp,
    ROUND(c4.effective_completion_rate_pct - c2.effective_completion_rate_pct, 1) AS q3_combined_gain_over_rapido_pp,
    ROUND(100.0 * (c2.avg_total_empty_km - c4.avg_total_empty_km) / NULLIF(c2.avg_total_empty_km, 0), 1) AS q3_empty_km_saved_vs_rapido_pct,
    ROUND(c2.avg_upfront_incentive_inr - c4.avg_upfront_incentive_inr, 2) AS q3_extra_fare_saved_vs_rapido_inr,
    ROUND(c4.avg_upfront_incentive_inr, 2) AS q3_c4_extra_fare_inr,
    ROUND(c4.incentivized_ride_share_pct, 1) AS q3_c4_rides_paying_extra_pct
FROM c1
JOIN c2 ON c1.scenario_name = c2.scenario_name
JOIN c3 ON c1.scenario_name = c3.scenario_name
JOIN c4 ON c1.scenario_name = c4.scenario_name;

-- 5. Destination Service Equity & Underservedness Analysis
DROP VIEW IF EXISTS vw_destination_service_equity;
CREATE VIEW vw_destination_service_equity AS
SELECT
    l.name AS destination_locality,
    l.zone,
    l.locality_type,
    er.algorithm,
    COUNT(ma.assignment_id) AS total_requests,
    SUM(CASE WHEN ma.status = 'completed' THEN 1 ELSE 0 END) AS completed_trips,
    SUM(CASE WHEN ma.status = 'cancelled_by_driver' THEN 1 ELSE 0 END) AS cancelled_trips,
    SUM(CASE WHEN ma.status = 'unmatched' THEN 1 ELSE 0 END) AS unmatched_trips,
    ROUND(100.0 * SUM(CASE WHEN ma.status = 'completed' THEN 1 ELSE 0 END) / COUNT(ma.assignment_id), 1) AS completion_rate_pct,
    ROUND(AVG(CASE WHEN ma.status != 'unmatched' THEN ma.pickup_eta_min END), 2) AS avg_eta_min,
    ROUND(AVG(CASE WHEN ma.status != 'unmatched' THEN ma.estimated_empty_return_km END), 2) AS avg_empty_return_km,
    ROUND(AVG(CASE WHEN ma.status != 'unmatched' THEN ma.preference_compatibility_score * 100.0 END), 1) AS avg_compat_pct,
    ROUND(AVG(CASE WHEN ma.status != 'unmatched' THEN ma.upfront_fallback_incentive_inr END), 1) AS avg_upfront_flex_inr
FROM match_assignments ma
JOIN ride_requests rr ON ma.run_id = rr.run_id AND ma.request_id = rr.request_id
JOIN evaluation_runs er ON ma.run_id = er.run_id
JOIN localities l ON rr.dropoff_locality_id = l.locality_id
WHERE (er.algorithm = 'baseline_nearest' AND er.allow_fallback_incentive = 0)
   OR (er.algorithm IN ('cabwise_greedy', 'cabwise_batch_hungarian') AND er.allow_fallback_incentive = 1)
GROUP BY l.name, l.zone, l.locality_type, er.algorithm
ORDER BY l.locality_type DESC, completion_rate_pct ASC;

-- 6. Corridor-Level Performance (Origin Zone -> Destination Zone)
DROP VIEW IF EXISTS vw_corridor_performance;
CREATE VIEW vw_corridor_performance AS
SELECT
    o.zone AS origin_zone,
    d.zone AS destination_zone,
    er.algorithm,
    COUNT(*) AS trips,
    ROUND(100.0 * SUM(CASE WHEN ma.status = 'completed' THEN 1 ELSE 0 END) / COUNT(*), 1) AS completion_rate_pct,
    ROUND(AVG(ma.total_empty_km), 2) AS avg_empty_km,
    ROUND(AVG(ma.preference_compatibility_score * 100.0), 1) AS avg_pref_compat_pct,
    ROUND(AVG(ma.driver_net_inr_per_total_km), 2) AS avg_driver_inr_per_total_km
FROM match_assignments ma
JOIN ride_requests rr ON ma.run_id = rr.run_id AND ma.request_id = rr.request_id
JOIN evaluation_runs er ON ma.run_id = er.run_id
JOIN localities o ON rr.pickup_locality_id = o.locality_id
JOIN localities d ON rr.dropoff_locality_id = d.locality_id
WHERE (er.algorithm = 'baseline_nearest' AND er.allow_fallback_incentive = 0)
   OR (er.algorithm IN ('cabwise_greedy', 'cabwise_batch_hungarian') AND er.allow_fallback_incentive = 1)
GROUP BY o.zone, d.zone, er.algorithm
HAVING COUNT(*) >= 5
ORDER BY trips DESC;

-- 7. Fare Transparency & Regulatory Compliance Audit (Maharashtra Aggregator Rules 2026)
DROP VIEW IF EXISTS vw_fare_compliance_audit;
CREATE VIEW vw_fare_compliance_audit AS
SELECT
    rr.vehicle_category,
    ft.display_name,
    er.algorithm,
    er.allow_fallback_incentive AS incentive_on,
    COUNT(*) AS matched_trips,
    ROUND(AVG(ma.rta_base_fare_inr), 1) AS avg_rta_base_inr,
    ROUND(AVG(ma.quoted_fare_inr), 1) AS avg_quoted_fare_inr,
    ROUND(AVG(ma.fare_multiplier), 3) AS avg_multiplier,
    ROUND(MAX(ma.fare_multiplier), 3) AS max_multiplier_observed,
    ROUND(AVG(ma.upfront_fallback_incentive_inr), 1) AS avg_upfront_flex_inr,
    ROUND(100.0 * AVG(ma.driver_net_payout_inr / NULLIF(ma.quoted_fare_inr, 0)), 1) AS avg_driver_share_pct,
    ROUND(100.0 * SUM(ma.is_fare_compliant) / COUNT(*), 1) AS compliance_rate_pct
FROM match_assignments ma
JOIN ride_requests rr ON ma.run_id = rr.run_id AND ma.request_id = rr.request_id
JOIN evaluation_runs er ON ma.run_id = er.run_id
JOIN fare_tariffs ft ON rr.vehicle_category = ft.vehicle_category
WHERE ma.status != 'unmatched'
GROUP BY rr.vehicle_category, ft.display_name, er.algorithm, er.allow_fallback_incentive
ORDER BY rr.vehicle_category, er.algorithm, er.allow_fallback_incentive;

-- 8. Driver Economics by Preference Alignment Tier
DROP VIEW IF EXISTS vw_driver_economics_by_alignment;
CREATE VIEW vw_driver_economics_by_alignment AS
WITH tiered AS (
    SELECT
        er.algorithm,
        CASE
            WHEN ma.preference_compatibility_score >= 0.75 THEN '1. High Alignment (>=75%)'
            WHEN ma.preference_compatibility_score >= 0.45 THEN '2. Moderate Alignment (45-74%)'
            ELSE '3. Low Alignment (<45%)'
        END AS alignment_tier,
        ma.status,
        ma.total_empty_km,
        ma.driver_net_payout_inr,
        ma.driver_net_inr_per_total_km,
        ma.pickup_eta_min
    FROM match_assignments ma
    JOIN evaluation_runs er ON ma.run_id = er.run_id
    WHERE ma.status != 'unmatched'
      AND (
          (er.algorithm = 'baseline_nearest' AND er.allow_fallback_incentive = 0)
          OR (er.algorithm IN ('cabwise_greedy', 'cabwise_batch_hungarian') AND er.allow_fallback_incentive = 1)
      )
)
SELECT
    algorithm,
    alignment_tier,
    COUNT(*) AS assignments,
    ROUND(100.0 * SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) / COUNT(*), 1) AS completion_rate_pct,
    ROUND(AVG(total_empty_km), 2) AS avg_empty_km,
    ROUND(AVG(driver_net_payout_inr), 1) AS avg_net_payout_inr,
    ROUND(AVG(driver_net_inr_per_total_km), 2) AS avg_inr_per_total_km,
    ROUND(AVG(pickup_eta_min), 2) AS avg_eta_min
FROM tiered
GROUP BY algorithm, alignment_tier
ORDER BY algorithm, alignment_tier;
