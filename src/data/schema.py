"""Canonical schemas and data dictionary definitions for raw and processed F1 tables."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: str
    unit: str
    source: str
    availability: str  # pre_race | in_race | post_race | static
    description: str


LAPS_SCHEMA: List[ColumnSpec] = [
    ColumnSpec("season", "int64", "year", "OpenF1 sessions", "static", "Championship season year"),
    ColumnSpec("session_key", "int64", "id", "OpenF1 sessions", "static", "Unique OpenF1 session identifier"),
    ColumnSpec("meeting_key", "int64", "id", "OpenF1 sessions", "static", "Unique OpenF1 Grand Prix meeting identifier"),
    ColumnSpec("circuit_short_name", "string", "text", "OpenF1 sessions", "static", "Circuit short name (e.g. Lusail)"),
    ColumnSpec("country_name", "string", "text", "OpenF1 sessions", "static", "Host country name"),
    ColumnSpec("session_name", "string", "text", "OpenF1 sessions", "static", "Session label (Practice 1, Qualifying, Race)"),
    ColumnSpec("driver_number", "int64", "car_no", "OpenF1 laps/drivers", "static", "Car racing number"),
    ColumnSpec("driver_code", "string", "code", "OpenF1 drivers", "static", "Three-letter driver acronym (e.g. VER, NOR)"),
    ColumnSpec("team_name", "string", "text", "OpenF1 drivers", "static", "Constructor / team name"),
    ColumnSpec("lap_number", "int64", "lap", "OpenF1 laps", "in_race", "1-indexed race/session lap number"),
    ColumnSpec("date_start", "datetime64[ns, UTC]", "UTC timestamp", "OpenF1 laps", "in_race", "UTC timestamp when lap started"),
    ColumnSpec("lap_duration", "float64", "seconds", "OpenF1 laps", "in_race", "Total lap time in seconds"),
    ColumnSpec("duration_sector_1", "float64", "seconds", "OpenF1 laps", "in_race", "Sector 1 time in seconds"),
    ColumnSpec("duration_sector_2", "float64", "seconds", "OpenF1 laps", "in_race", "Sector 2 time in seconds"),
    ColumnSpec("duration_sector_3", "float64", "seconds", "OpenF1 laps", "in_race", "Sector 3 time in seconds"),
    ColumnSpec("is_pit_out_lap", "bool", "flag", "OpenF1 laps", "in_race", "True if driver exited pit lane at start of this lap"),
    ColumnSpec("i1_speed", "float64", "km/h", "OpenF1 laps", "in_race", "Intermediate 1 speed trap"),
    ColumnSpec("i2_speed", "float64", "km/h", "OpenF1 laps", "in_race", "Intermediate 2 speed trap"),
    ColumnSpec("st_speed", "float64", "km/h", "OpenF1 laps", "in_race", "Main straight speed trap"),
    ColumnSpec("stint_number", "float64", "count", "OpenF1 stints", "in_race", "1-indexed stint number for driver in session"),
    ColumnSpec("compound", "string", "category", "OpenF1 stints", "in_race", "Tyre compound (SOFT, MEDIUM, HARD, INTERMEDIATE, WET)"),
    ColumnSpec("tyre_age_at_start", "float64", "laps", "OpenF1 stints", "in_race", "Prior laps on this tyre set before stint started"),
    ColumnSpec("tyre_age", "float64", "laps", "Derived (tyre_age_at_start + lap_in_stint)", "in_race", "Cumulative laps on tyre set at this lap"),
    ColumnSpec("air_temperature", "float64", "degC", "OpenF1 weather", "in_race", "Nearest prior air temperature"),
    ColumnSpec("track_temperature", "float64", "degC", "OpenF1 weather", "in_race", "Nearest prior track surface temperature"),
    ColumnSpec("humidity", "float64", "%", "OpenF1 weather", "in_race", "Nearest prior relative humidity"),
    ColumnSpec("rainfall", "float64", "0/1", "OpenF1 weather", "in_race", "Rainfall indicator (0 dry, 1 rain)"),
    ColumnSpec("wind_speed", "float64", "m/s", "OpenF1 weather", "in_race", "Wind speed"),
    ColumnSpec("track_status", "string", "category", "OpenF1 race_control", "in_race", "Active track condition (GREEN, YELLOW, VSC, SC, RED)"),
    ColumnSpec("is_pit_in_lap", "bool", "flag", "OpenF1 pit", "in_race", "True if a pit stop occurred on this lap"),
    ColumnSpec("pit_duration", "float64", "seconds", "OpenF1 pit", "in_race", "Total pit-lane time from entry to exit"),
    ColumnSpec("stop_duration", "float64", "seconds", "OpenF1 pit", "in_race", "Stationary pit-box tyre change duration"),
    ColumnSpec("position_at_lap_start", "float64", "rank", "OpenF1 position", "in_race", "Driver running position just before lap"),
]


REQUIRED_RAW_ENDPOINTS: Dict[str, List[str]] = {
    "sessions": ["session_key", "meeting_key", "year", "session_name", "circuit_short_name"],
    "laps": ["session_key", "driver_number", "lap_number"],
    "stints": ["session_key", "driver_number", "stint_number", "compound"],
    "pit": ["session_key", "driver_number", "lap_number"],
    "weather": ["session_key", "date", "track_temperature", "air_temperature"],
    "race_control": ["session_key", "date", "message"],
    "drivers": ["session_key", "driver_number", "name_acronym"],
}


def schema_to_markdown() -> str:
    """Render LAPS_SCHEMA as a reproducible Markdown data dictionary."""
    lines = [
        "# F1 Strategy Optimizer — Canonical Data Dictionary",
        "",
        "| Column | Dtype | Unit | Source | Availability | Description |",
        "|---|---|---|---|---|---|",
    ]
    for c in LAPS_SCHEMA:
        lines.append(f"| `{c.name}` | `{c.dtype}` | {c.unit} | {c.source} | `{c.availability}` | {c.description} |")
    lines.append("")
    return "\n".join(lines)
