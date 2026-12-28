#!/usr/bin/env python3
"""Build & refresh CabWise Pune geospatial cache and SQLite database."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabwise.config import DB_PATH, ROAD_MATRIX_PATH
from cabwise.database import CabWiseDB
from cabwise.geo import PuneGeoGraph, load_localities, load_road_matrix
from cabwise.simulator import (
    get_pune_scenarios,
    run_factorial_ablation,
    run_scenario_comparison,
)


def main() -> None:
    print("[1/3] Loading 24 Pune localities and cached OpenStreetMap road matrix...")
    localities = load_localities()
    matrix = load_road_matrix(localities, cache_path=ROAD_MATRIX_PATH, fetch_if_missing=True)
    geo = PuneGeoGraph(localities=localities, road_matrix=matrix)
    print(f"      Loaded {len(localities)} localities, {len(localities) ** 2} road pairs (source: {geo.data_source_summary()}).")

    print(f"[2/3] Rebuilding SQLite database at {DB_PATH} ...")
    if DB_PATH.exists():
        DB_PATH.unlink()
    db = CabWiseDB(DB_PATH)
    db.initialize(geo)
    print("      Initialized all 7 relational tables and 8 analytical SQL views.")

    print("[3/3] Running 2x2 Factorial Ablation (C1..C4) + Greedy across 4 Pune scenarios...")
    scenarios = get_pune_scenarios()
    for idx, (scen_id, scen) in enumerate(scenarios.items()):
        seed = 42 + idx * 17
        # 1) Save all 4 factorial conditions (C1: Nearest OFF, C2: Nearest ON / Rapido-style,
        #    C3: Hungarian OFF, C4: Hungarian ON / CabWise Full)
        ablation = run_factorial_ablation(
            scenario=scen,
            geo=geo,
            preference_alpha=0.72,
            seed=seed,
        )
        for _code, (metrics, drivers, requests, results) in ablation.items():
            db.save_evaluation_run(metrics, drivers, requests, results)

        # 2) Also save CabWise Greedy (incentive ON) for the Greedy vs. Hungarian comparison
        greedy_out = run_scenario_comparison(
            scenario=scen,
            geo=geo,
            preference_alpha=0.72,
            allow_fallback_incentive=True,
            seed=seed,
        )["cabwise_greedy"]
        db.save_evaluation_run(*greedy_out)

        c1, c2, c3, c4 = (ablation[k][0] for k in ("C1", "C2", "C3", "C4"))
        print(
            f"      {scen_id:20s} | Completion: C1={c1.effective_completion_rate_pct:4.1f}%  "
            f"C2(Rapido)={c2.effective_completion_rate_pct:4.1f}% (+₹{c2.avg_upfront_incentive_inr:4.1f})  "
            f"C3(MatchOnly)={c3.effective_completion_rate_pct:4.1f}% (+₹0.0)  "
            f"C4(Combined)={c4.effective_completion_rate_pct:4.1f}% (+₹{c4.avg_upfront_incentive_inr:4.1f})"
        )

    print("Done! CabWise database is ready with full 2x2 factorial ablation.")


if __name__ == "__main__":
    main()
