"""Integration tests for Pune scenario simulation, 2x2 factorial ablation and trade-off sweep."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cabwise.geo import PuneGeoGraph
from cabwise.simulator import (
    get_pune_scenarios,
    run_factorial_ablation,
    run_scenario_comparison,
    run_tradeoff_sweep,
    summarize_ablation_answers,
)


def test_factorial_ablation_isolates_matching_and_incentive() -> None:
    """Verify 2x2 ablation cleanly separates C1, C2 (Rapido-style), C3 (Match only) and C4 (Combined)."""
    geo = PuneGeoGraph()
    scen = get_pune_scenarios()["late_night_transit"]
    out = run_factorial_ablation(
        scen, geo, preference_alpha=0.72, seed=42, num_requests_override=70, num_drivers_override=90
    )
    assert set(out.keys()) == {"C1", "C2", "C3", "C4"}
    c1, c2, c3, c4 = (out[k][0] for k in ("C1", "C2", "C3", "C4"))
    ans = summarize_ablation_answers(out)

    # Q1: Matching alone (C3 vs C1) cuts empty km & boosts completion at ₹0 extra incentive
    assert c3.avg_total_empty_km < c1.avg_total_empty_km
    assert c3.effective_completion_rate_pct > c1.effective_completion_rate_pct
    assert c3.avg_upfront_incentive_inr == 0.0

    # Q2: Incentive alone / Rapido-style (C2 vs C1) does NOT reduce empty km and charges riders extra
    assert c2.avg_total_empty_km == c1.avg_total_empty_km
    assert c2.avg_upfront_incentive_inr > 0.0
    assert c2.effective_completion_rate_pct >= c1.effective_completion_rate_pct

    # Q3: Combined (C4) saves riders money & empty km vs Rapido-style C2 and stays >= C3 on completions
    assert c4.effective_completion_rate_pct >= c3.effective_completion_rate_pct
    assert c4.avg_upfront_incentive_inr < c2.avg_upfront_incentive_inr
    assert c4.avg_total_empty_km < c2.avg_total_empty_km
    assert ans["q3_combined_synergy"]["incentive_saved_vs_c2_inr"] > 0.0


def test_cabwise_improves_empty_km_and_completion_over_baseline() -> None:
    geo = PuneGeoGraph()
    scen = get_pune_scenarios()["morning_it_commute"]
    outputs = run_scenario_comparison(
        scen, geo, preference_alpha=0.72, seed=42, num_requests_override=60, num_drivers_override=95
    )
    base = outputs["baseline_nearest"][0]
    cw = outputs["cabwise_batch_hungarian"][0]

    assert cw.avg_total_empty_km < base.avg_total_empty_km
    assert cw.avg_preference_compatibility_pct > base.avg_preference_compatibility_pct
    assert cw.effective_completion_rate_pct > base.effective_completion_rate_pct
    assert cw.fare_compliance_rate_pct == 100.0


def test_tradeoff_sweep_reveals_strict_veto_service_desert_tradeoff() -> None:
    geo = PuneGeoGraph()
    scen = get_pune_scenarios()["late_night_transit"]
    df = run_tradeoff_sweep(scen, geo, seed=42, supply_ratio=0.95)
    assert len(df) >= 8
    strict_rows = df[df["policy"].str.contains("Strict Driver Veto")]
    soft_rows = df[df["policy"].str.contains("CabWise") & (df["preference_alpha"] == 0.72)]
    assert len(strict_rows) > 0 and len(soft_rows) > 0
    # Under tight late-night supply, strict driver veto leaves more rides unmatched than CabWise soft+fallback
    assert strict_rows["unmatched_rate_pct"].max() >= soft_rows["unmatched_rate_pct"].iloc[0]
