"""SQLite persistence and SQL analytics layer for CabWise."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from cabwise.config import DB_PATH, SQL_DIR
from cabwise.fare_engine import PUNE_RTA_TARIFFS
from cabwise.geo import PuneGeoGraph
from cabwise.models import Driver, MatchResult, RideRequest, SimulationMetrics


class CabWiseDB:
    """Manages CabWise SQLite database initialization, writes and analytical SQL views."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def initialize(self, geo: PuneGeoGraph) -> None:
        """Create tables and analytical views, then seed Pune localities, road matrix and RTA tariffs."""
        schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
        views_sql = (SQL_DIR / "analytics_views.sql").read_text(encoding="utf-8")

        with self.connect() as conn:
            conn.executescript(schema_sql)
            conn.executescript(views_sql)

            # Seed localities
            conn.executemany(
                """
                INSERT OR REPLACE INTO localities (
                    locality_id, name, landmark, zone, locality_type, lat, lon,
                    return_demand_morning, return_demand_midday,
                    return_demand_evening, return_demand_night,
                    avg_pickup_demand_weight, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        loc.locality_id,
                        loc.name,
                        loc.landmark,
                        loc.zone,
                        loc.locality_type,
                        loc.lat,
                        loc.lon,
                        loc.return_demand["morning"],
                        loc.return_demand["midday"],
                        loc.return_demand["evening"],
                        loc.return_demand["night"],
                        loc.avg_pickup_demand_weight,
                        loc.notes,
                    )
                    for loc in geo.localities.values()
                ],
            )

            # Seed road_matrix
            road_rows = [
                (
                    seg.origin_id,
                    seg.dest_id,
                    seg.road_distance_km,
                    seg.base_duration_min,
                    seg.haversine_km,
                    seg.circuity_factor,
                    seg.bearing_deg,
                    seg.data_source,
                )
                for row in geo.road_matrix.values()
                for seg in row.values()
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO road_matrix (
                    origin_id, dest_id, road_distance_km, base_duration_min,
                    haversine_km, circuity_factor, bearing_deg, data_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                road_rows,
            )

            # Seed verified Pune RTA + MH Aggregator Rules 2026 tariffs
            conn.executemany(
                """
                INSERT OR REPLACE INTO fare_tariffs (
                    vehicle_category, display_name, rta_base_fare_inr, rta_base_distance_km,
                    aggregator_min_distance_km, per_km_rate_inr, waiting_per_min_inr,
                    night_surcharge_pct, legal_min_multiplier, legal_max_multiplier,
                    driver_min_share_pct, fuel_cost_per_km_inr, regulatory_reference
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        t.vehicle_category,
                        t.display_name,
                        t.rta_base_fare_inr,
                        t.rta_base_distance_km,
                        t.aggregator_min_distance_km,
                        t.per_km_rate_inr,
                        t.waiting_per_min_inr,
                        t.night_surcharge_pct,
                        t.legal_min_multiplier,
                        t.legal_max_multiplier,
                        t.driver_min_share_pct,
                        t.fuel_cost_per_km_inr,
                        t.regulatory_reference,
                    )
                    for t in PUNE_RTA_TARIFFS.values()
                ],
            )

    def clear_evaluation_data(self) -> None:
        """Clear prior benchmark runs before a fresh rebuild."""
        with self.connect() as conn:
            conn.execute("DELETE FROM match_assignments;")
            conn.execute("DELETE FROM ride_requests;")
            conn.execute("DELETE FROM drivers;")
            conn.execute("DELETE FROM evaluation_runs;")

    def save_evaluation_run(
        self,
        metrics: SimulationMetrics,
        drivers: List[Driver],
        requests: List[RideRequest],
        results: List[MatchResult],
    ) -> None:
        """Persist a full evaluation run (summary + drivers + requests + match assignments)."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self.connect() as conn:
            # Remove prior run with identical run_id if re-run
            conn.execute("DELETE FROM match_assignments WHERE run_id = ?;", (metrics.run_id,))
            conn.execute("DELETE FROM ride_requests WHERE run_id = ?;", (metrics.run_id,))
            conn.execute("DELETE FROM drivers WHERE run_id = ?;", (metrics.run_id,))
            conn.execute("DELETE FROM evaluation_runs WHERE run_id = ?;", (metrics.run_id,))

            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, scenario_name, time_period, algorithm, preference_weight,
                    allow_fallback_incentive, num_requests, num_drivers, matched_requests,
                    completed_requests, cancelled_requests, unmatched_requests,
                    initial_match_rate_pct, effective_completion_rate_pct, cancellation_rate_pct,
                    avg_pickup_wait_min, p90_pickup_wait_min, avg_pickup_distance_km,
                    avg_empty_return_km, avg_total_empty_km, total_empty_km,
                    avg_preference_compatibility_pct, high_compatibility_share_pct,
                    avg_driver_net_inr_per_total_km, avg_passenger_fare_inr,
                    avg_upfront_incentive_inr, incentivized_ride_share_pct,
                    fare_compliance_rate_pct, peripheral_completion_rate_pct, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.run_id,
                    metrics.scenario_name,
                    metrics.time_period,
                    metrics.algorithm,
                    metrics.preference_weight,
                    1 if metrics.allow_fallback_incentive else 0,
                    metrics.num_requests,
                    metrics.num_drivers,
                    metrics.matched_requests,
                    metrics.completed_requests,
                    metrics.cancelled_requests,
                    metrics.unmatched_requests,
                    metrics.initial_match_rate_pct,
                    metrics.effective_completion_rate_pct,
                    metrics.cancellation_rate_pct,
                    metrics.avg_pickup_wait_min,
                    metrics.p90_pickup_wait_min,
                    metrics.avg_pickup_distance_km,
                    metrics.avg_empty_return_km,
                    metrics.avg_total_empty_km,
                    metrics.total_empty_km,
                    metrics.avg_preference_compatibility_pct,
                    metrics.high_compatibility_share_pct,
                    metrics.avg_driver_net_inr_per_total_km,
                    metrics.avg_passenger_fare_inr,
                    metrics.avg_upfront_incentive_inr,
                    metrics.incentivized_ride_share_pct,
                    metrics.fare_compliance_rate_pct,
                    metrics.peripheral_completion_rate_pct,
                    now_iso,
                ),
            )

            conn.executemany(
                """
                INSERT INTO drivers (
                    driver_id, run_id, driver_name, vehicle_category, current_locality_id,
                    preferred_operating_locality_id, preferred_destination_ids, preferred_zones,
                    open_to_any_destination, end_of_shift_active, shift_return_locality_id,
                    minutes_to_shift_end, max_pickup_km, rating
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.driver_id,
                        metrics.run_id,
                        d.driver_name,
                        d.vehicle_category,
                        d.current_locality_id,
                        d.preferred_operating_locality_id,
                        ",".join(d.preferred_destination_ids),
                        ",".join(d.preferred_zones),
                        1 if d.open_to_any_destination else 0,
                        1 if d.end_of_shift_active else 0,
                        d.shift_return_locality_id,
                        d.minutes_to_shift_end,
                        d.max_pickup_km,
                        d.rating,
                    )
                    for d in drivers
                ],
            )

            # Map request_id -> standard RTA base fare from results if present
            fare_map: Dict[str, float] = {}
            for r in results:
                if r.selected:
                    fare_map[r.request.request_id] = r.selected.fare_breakdown.rta_standard_fare_inr

            conn.executemany(
                """
                INSERT INTO ride_requests (
                    request_id, run_id, pickup_locality_id, dropoff_locality_id,
                    vehicle_category, request_hour, trip_distance_km, trip_duration_min,
                    is_peripheral_dest, rta_base_fare_inr
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        req.request_id,
                        metrics.run_id,
                        req.pickup_locality_id,
                        req.dropoff_locality_id,
                        req.vehicle_category,
                        req.request_hour,
                        req.trip_distance_km,
                        req.trip_duration_min,
                        1 if req.is_peripheral_dest else 0,
                        fare_map.get(req.request_id, 0.0),
                    )
                    for req in requests
                ],
            )

            assignment_rows = []
            for res in results:
                sel = res.selected
                if sel is None:
                    assignment_rows.append(
                        (
                            metrics.run_id,
                            res.request.request_id,
                            None,
                            res.algorithm,
                            res.status,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            1,
                            res.note,
                        )
                    )
                else:
                    fb = sel.fare_breakdown
                    assignment_rows.append(
                        (
                            metrics.run_id,
                            res.request.request_id,
                            sel.driver.driver_id,
                            res.algorithm,
                            res.status,
                            sel.pickup_distance_km,
                            sel.pickup_eta_min,
                            sel.estimated_empty_return_km,
                            sel.total_empty_km,
                            sel.preference_compatibility_score,
                            sel.composite_score,
                            sel.driver_acceptance_prob,
                            fb.final_quoted_fare_inr,
                            fb.rta_standard_fare_inr,
                            fb.effective_multiplier,
                            fb.upfront_fallback_incentive_inr,
                            fb.driver_net_payout_inr,
                            sel.driver_net_inr_per_total_km,
                            1 if fb.is_compliant else 0,
                            "; ".join(sel.match_reasons[:3]),
                        )
                    )

            conn.executemany(
                """
                INSERT INTO match_assignments (
                    run_id, request_id, driver_id, algorithm, status,
                    pickup_distance_km, pickup_eta_min, estimated_empty_return_km,
                    total_empty_km, preference_compatibility_score, composite_match_score,
                    driver_acceptance_prob, quoted_fare_inr, rta_base_fare_inr,
                    fare_multiplier, upfront_fallback_incentive_inr,
                    driver_net_payout_inr, driver_net_inr_per_total_km,
                    is_fare_compliant, match_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                assignment_rows,
            )

    def query_df(self, sql: str) -> pd.DataFrame:
        """Run a read-only SQL SELECT/WITH query and return a DataFrame."""
        stripped = sql.strip().lstrip(";").strip().upper()
        if not (stripped.startswith("SELECT") or stripped.startswith("WITH") or stripped.startswith("PRAGMA")):
            raise ValueError("Only read-only SELECT / WITH / PRAGMA queries are permitted.")
        forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "ATTACH ", "DETACH ")
        if any(tok in stripped for tok in forbidden):
            raise ValueError("Write or DDL SQL statements are blocked in the read-only explorer.")

        # Open in SQLite read-only URI mode when DB exists
        uri = f"file:{self.db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            return pd.read_sql_query(sql, conn)

    def list_tables_and_views(self) -> pd.DataFrame:
        return self.query_df(
            """
            SELECT type, name
            FROM sqlite_master
            WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'
            ORDER BY type, name;
            """
        )
