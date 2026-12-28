#!/usr/bin/env python3
"""Run CabWise CLI evaluation report directly from SQLite analytical views and trade-off sweep."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabwise.config import DB_PATH
from cabwise.database import CabWiseDB
from cabwise.geo import PuneGeoGraph
from cabwise.simulator import get_pune_scenarios, run_tradeoff_sweep


def main() -> None:
    db = CabWiseDB(DB_PATH)
    geo = PuneGeoGraph()

    print("=" * 100)
    print("CABWISE EVALUATION REPORT — 2x2 FACTORIAL ABLATION & SQL ANALYTICS (PUNE SCENARIOS)")
    print("=" * 100)

    print("\n1) 2x2 Factorial Ablation (C1: Nearest OFF | C2: Nearest ON [Rapido-style] | C3: Hungarian OFF | C4: Hungarian ON):")
    ab_df = db.query_df(
        """
        SELECT scenario_name, condition_code, condition_label, effective_completion_pct,
               avg_total_empty_km, avg_pickup_wait_min, avg_pref_compat_pct,
               avg_passenger_fare_inr, avg_upfront_incentive_inr, incentivized_rides_pct,
               peripheral_completion_pct
        FROM vw_factorial_ablation;
        """
    )
    print(ab_df.to_string(index=False))

    print("\n2) Direct Answers to the 3 Causal Questions (Q1 Matching Alone | Q2 Incentive Alone | Q3 Combined):")
    q3_df = db.query_df("SELECT * FROM vw_ablation_three_questions;")
    print(q3_df.to_string(index=False))

    print("\n3) Fare Compliance & Regulatory Audit (Maharashtra Aggregator Rules 2026):")
    fare_df = db.query_df("SELECT * FROM vw_fare_compliance_audit;")
    print(fare_df.to_string(index=False))

    print("\n4) Peripheral Destination Service Equity (Katraj, Kondhwa, Wagholi, Hinjawadi Ph3):")
    eq_df = db.query_df(
        """
        SELECT destination_locality, algorithm, total_requests, completion_rate_pct,
               avg_eta_min, avg_empty_return_km, avg_compat_pct, avg_upfront_flex_inr
        FROM vw_destination_service_equity
        WHERE locality_type = 'peripheral'
        ORDER BY destination_locality, algorithm;
        """
    )
    print(eq_df.to_string(index=False))

    print("\n5) Trade-Off Sensitivity Sweep (Late-Night Transit — Soft+Fallback vs. Strict Driver Veto):")
    sweep_df = run_tradeoff_sweep(get_pune_scenarios()["late_night_transit"], geo, supply_ratio=0.95)
    print(sweep_df.to_string(index=False))


if __name__ == "__main__":
    main()
