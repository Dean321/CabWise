"""Central configuration for CabWise."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"

DB_PATH = DATA_DIR / "cabwise.db"
LOCALITIES_PATH = DATA_DIR / "pune_localities.json"
ROAD_MATRIX_PATH = DATA_DIR / "pune_road_matrix.json"

# Pune time-of-day operational profiles
TIME_PERIODS = {
    "morning": {
        "label": "Morning Peak (08:00–11:00)",
        "hours": [8, 9, 10],
        "congestion_multiplier": 1.42,
        "base_demand_multiplier": 1.05,
        "is_night": False,
    },
    "midday": {
        "label": "Midday Balanced (12:00–16:00)",
        "hours": [12, 13, 14, 15],
        "congestion_multiplier": 1.15,
        "base_demand_multiplier": 1.00,
        "is_night": False,
    },
    "evening": {
        "label": "Evening Return Rush (17:30–21:00)",
        "hours": [18, 19, 20],
        "congestion_multiplier": 1.55,
        "base_demand_multiplier": 1.10,
        "is_night": False,
    },
    "night": {
        "label": "Late Night / Early Airport (00:00–04:30)",
        "hours": [0, 1, 2, 3, 4],
        "congestion_multiplier": 0.90,
        "base_demand_multiplier": 1.00,
        "is_night": True,
    },
}

DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class MatchWeights:
    """Multi-objective scoring weights for CabWise preference-aware matching.

    All weights sum to 1.0. Higher preference_alpha shifts weight from pure pickup
    proximity toward driver destination compatibility, deadhead reduction and
    operating-zone alignment.
    """

    pickup_proximity: float = 0.28
    destination_compatibility: float = 0.36
    empty_km_efficiency: float = 0.24
    operating_zone_alignment: float = 0.12

    @classmethod
    def from_preference_alpha(cls, alpha: float) -> "MatchWeights":
        """Build normalized weights from a single preference-priority knob alpha in [0, 1].

        alpha = 0.0 -> 100% pickup proximity (baseline-equivalent ordering)
        alpha = 0.72 -> balanced CabWise default
        alpha = 1.0 -> 100% driver preference & empty-km minimization
        """
        alpha = max(0.0, min(1.0, float(alpha)))
        proximity = 1.0 - alpha
        # Split preference budget 50% destination/direction, 33% empty-km, 17% operating-zone
        return cls(
            pickup_proximity=round(proximity, 4),
            destination_compatibility=round(alpha * 0.50, 4),
            empty_km_efficiency=round(alpha * 0.33, 4),
            operating_zone_alignment=round(alpha * 0.17, 4),
        )
