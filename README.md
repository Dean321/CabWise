<p align="center">
  <img src="assets/cabwise_logo.png" alt="CabWise — Smarter Matches, Fairer Fares, Happier Rides" width="420"/>
</p>

# CabWise: A Driver-Preference-Aware Ride Matching and Fare Transparency System

**CabWise** is a decision-support and optimization capstone prototype designed to address recurring ride cancellations, empty-return deadhead travel and off-app fare disputes in Pune's app-based cab and auto-rickshaw ecosystem.

---

## 1. Problem Context (Pune)

App-based ride platforms predominantly dispatch rides using **nearest-available-driver (proximity-first)** matching. In Pune's strongly directional commuter geography (e.g., *Kothrud → Hinjawadi Phase 1/3*, *Swargate → Kharadi*, *Pune Railway Station → Katraj*, *Baner → Pune Airport*), proximity-only dispatch frequently pairs passengers with drivers who do not want to travel in that direction due to high **empty-return (deadhead) fuel loss**. This leads to repeated destination inquiries, cancellations, off-app cash demands and disputes over gaps between app fares and Pune Regional Transport Authority (RTA) tariffs — as documented in *The Indian Express* (Apr 10, 2026) and *The Times of India* (Jun 21, Aug 7, Aug 26, 2026).

---

## 2. System Architecture

```mermaid
flowchart LR
    OSM["OpenStreetMap / OSRM<br/>24 Pune Localities (576 pairs)"] --> GEO["PuneGeoGraph<br/>(src/cabwise/geo.py)"]
    RTA["Pune RTA & MH Aggregator<br/>Rules 2026 Tariffs"] --> FARE["Transparent Fare Engine<br/>(src/cabwise/fare_engine.py)"]
    SIM["Pune Scenario Simulator &<br/>2x2 Factorial Ablation"] --> MATCH["Matching & Optimization Engine<br/>Baseline · Greedy · Hungarian"]
    GEO --> MATCH
    FARE --> MATCH
    MATCH --> DB[("SQLite Database<br/>data/cabwise.db · 7 Tables · 8 Views")]
    DB --> UI["Interactive Streamlit App<br/>(app.py — 5 Pages)"]
```

### Core Modules & Final Deliverables
| Component | Path | Responsibility |
|---|---|---|
| **Geospatial Engine** | `src/cabwise/geo.py` | 24 real Pune/PCMC localities, cached 576-pair OSRM OpenStreetMap driving matrix (`data/pune_road_matrix.json`), compass bearing alignment and traffic-adjusted ETA. |
| **Fare Transparency Engine** | `src/cabwise/fare_engine.py` | Verified Pune RTA metered base/per-km rates (Auto, Mini, Sedan and SUV), 25% night surcharge (00:00–05:00), Maharashtra Aggregator Rules (2026) 3 km cab floor, strict `[0.75×, 1.50×]` legal band, `≥ 80%` driver share and upfront fallback return-assist when no compatible driver is nearby. |
| **Matching & Optimization** | `src/cabwise/matching.py` | Five dynamic driver preferences (preferred destination/direction, operating locality, open-to-any, end-of-shift return hub and max pickup km) evaluated across **Baseline (Nearest)**, **CabWise Sequential (Greedy)** and **CabWise Global Batch (`scipy.optimize.linear_sum_assignment` Hungarian algorithm)**. |
| **SQLite + SQL Views** | `sql/schema.sql`, `sql/analytics_views.sql`, `src/cabwise/database.py` | 7 normalized relational tables + 8 analytical SQL views (`vw_algorithm_comparison`, `vw_cabwise_vs_baseline_delta`, `vw_factorial_ablation`, `vw_ablation_three_questions`, `vw_destination_service_equity`, `vw_corridor_performance`, `vw_fare_compliance_audit`, `vw_driver_economics_by_alignment`). |
| **Simulator & Ablation Lab** | `src/cabwise/simulator.py` | 4 Pune scenarios (Morning IT Commute, Evening Return Rush, Late-Night Transit & Airport and Midday Balanced), 4 interactive flagship demos, controlled 2×2 factorial ablation (`C1–C4`) and preference-weight (`α`) + strict-veto destination equity sweeps. |
| **Streamlit Application** | `app.py` | 5-page interactive decision-support dashboard with live 2D Folium/OpenStreetMap Pune maps, editable driver preferences, RTA fare calculator, 2×2 factorial ablation lab and Pareto equity frontier. |
| **Capstone Presentation** | `docs/CabWise_Capstone_Presentation.pptx` | Editable 12-slide widescreen deck built live from `data/cabwise.db` via `scripts/build_presentation.py`, featuring speaker notes, ER schema (`docs/cabwise_sql_schema.png`) and high-DPI evaluation charts. |

---

## 3. Verified Regulatory Basis (Pune RTA & Maharashtra Aggregator Rules, 2026)

| Vehicle Category | Pune RTA Base (1.5 km) | Per-km Rate | Aggregator Min Dist | Night Surcharge (00:00–05:00) | Legal Fare Band | Min Driver Payout |
|---|---:|---:|---:|---:|---:|---:|
| **Auto-Rickshaw** | ₹30 | ₹20/km | 1.5 km | +25% | 0.75× – 1.50× | ≥ 80% |
| **Mini / Hatchback Cab (AC)** | ₹37 | ₹21/km | 3.0 km | +25% | 0.75× – 1.50× | ≥ 80% |
| **Sedan / Cool Cab (AC)** | ₹39 | ₹25/km | 3.0 km | +25% | 0.75× – 1.50× | ≥ 80% |
| **SUV / MUV Cab (AC)** | ₹50 | ₹30/km | 3.0 km | +25% | 0.75× – 1.50× | ≥ 80% |

*When no destination-compatible driver is available, CabWise computes a fuel-grounded upfront return-assist paid **100% to the driver**, strictly clamped so the final fare never exceeds `1.50×` the official RTA baseline.*

---

## 4. Key Benchmark & 2×2 Factorial Ablation Results

### Cross-Scenario Benchmark (Baseline Nearest vs. CabWise Batch Hungarian)
| Pune Scenario | Empty km (Base → CabWise) | Empty km Saved | Completion Rate (Base → CabWise) | Pickup Wait (Base → CabWise) | Driver Net ₹ / Total km | Fare Compliance |
|---|---:|---:|---:|---:|---:|---:|
| **Morning IT Commute** | 6.84 → 4.38 km | **−36.0%** | 52.1% → **83.6%** (+31.4 pp) | 6.24 → 7.74 min (+1.50) | ₹13.87 → **₹15.14** (+9.2%) | **100%** |
| **Evening Return Rush** | 6.91 → 4.66 km | **−32.6%** | 50.7% → **78.6%** (+27.9 pp) | 7.38 → 8.85 min (+1.47) | ₹15.07 → **₹16.57** (+10.0%) | **100%** |
| **Late-Night Transit & Airport** | 9.42 → 5.77 km | **−38.7%** | 49.1% → **79.1%** (+30.0 pp) | 4.39 → 5.33 min (+0.94) | ₹15.17 → **₹17.45** (+15.0%) | **100%** |
| **Midday Citywide Balanced** | 6.47 → 4.42 km | **−31.7%** | 56.9% → **86.9%** (+30.0 pp) | 5.65 → 6.67 min (+1.02) | ₹13.78 → **₹14.96** (+8.6%) | **100%** |

### 2×2 Factorial Ablation (Isolating Matching vs. Rapido-Style User Incentives)
- **Preference matching alone (`C3 vs. C1`):** Delivers `+29.4 pp` effective completion and `−34.8%` empty km at `₹0` extra rider fare.
- **Rapido-style incentive alone (`C2 vs. C1`):** Lifts completion only `+6.9 pp`, saves `0.0%` empty km and charges `42.2%` of riders an average `+₹35.1/ride`.
- **Combined CabWise (`C4`):** Uses surgical fallback on only `3.1%` of rides (`+₹2.7/ride` avg), beating Rapido-style `C2` by `+22.9 pp` completion while saving riders `₹32.4/ride` and cutting empty km by `34.8%`.

### Destination Service Equity Insight
- **Optimal Sweet Spot (`α ≈ 0.45–0.72`):** Captures 30%+ empty-km reduction and ~30 pp effective completion improvement at a modest ~1.0–1.5 min pickup wait trade-off.
- **Hard Driver Veto Creates Service Deserts:** Under tight late-night supply (`0.95×`), strict preference filtering leaves `26.4%` of riders unmatched and starves outer suburbs (*Katraj, Kondhwa, Wagholi and Hinjawadi Phase 3*). CabWise's **soft preference scoring + legally capped upfront fallback return-assist** preserves peripheral accessibility without off-app bargaining.

---

## 5. Quickstart

```bash
# 1. Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Build/refresh Pune OSRM road cache and SQLite database
python scripts/build_pune_data.py

# 3. Run CLI evaluation benchmarks
python scripts/run_benchmarks.py

# 4. Run automated unit & integration tests
pytest -v

# 5. Launch the interactive Streamlit application
./run.sh
```

---

## 6. Data Transparency Statement

- **Real Geographic Data:** All 24 Pune locality coordinates and 576 driving distances/durations are sourced from OpenStreetMap via OSRM (`data/pune_road_matrix.json`, with documented urban circuity fallback if offline).
- **Verified Regulatory Constraints:** Fare tables encode official Pune RTA revised tariffs and Maharashtra Motor Vehicle Aggregator Rules (2026).
- **Simulated Operational Data:** Driver availability, preference profiles, passenger request waves and acceptance probabilities are explicitly simulated for controlled, paired algorithmic evaluation.
