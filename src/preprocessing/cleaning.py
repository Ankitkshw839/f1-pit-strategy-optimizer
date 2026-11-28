"""Causal raw-to-interim/processed cleaning pipeline (never modifies raw files)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.preprocessing.missing_values import compute_missing_profile
from src.preprocessing.outlier_detection import classify_lap_conditions
from src.preprocessing.tyre_stints import attach_stints_to_laps
from src.utils.config import load_all_configs
from src.utils.logging import get_logger

logger = get_logger("cleaning")


def _parse_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="ISO8601", utc=True, errors="coerce")


def _derive_track_status_per_lap(laps: pd.DataFrame, rc: pd.DataFrame) -> pd.Series:
    """Determine active track status (GREEN, YELLOW, VSC, SC, RED) strictly prior to/at lap start."""
    status = pd.Series("GREEN", index=laps.index, dtype="object")
    if rc.empty or "date" not in rc.columns:
        return status

    rc_clean = rc.copy()
    rc_clean["rc_dt"] = _parse_utc(rc_clean["date"])
    rc_clean = rc_clean.dropna(subset=["rc_dt"]).sort_values("rc_dt")

    def _msg_to_state(row: pd.Series) -> str | None:
        cat = str(row.get("category", "")).upper()
        flag = str(row.get("flag", "")).upper().strip()
        msg = str(row.get("message", "")).upper()
        if "CHEQUERED" in flag or "CHEQUERED" in msg:
            return None
        if flag == "RED" or msg.startswith("RED FLAG") or "RED FLAG -" in msg:
            return "RED"
        if "SAFETY CAR" in cat or "SAFETYCAR" in cat or "SAFETY CAR DEPLOYED" in msg:
            if "VIRTUAL" in msg or "VSC" in msg:
                return "VSC"
            if "IN THIS LAP" in msg or "ENDING" in msg:
                return "GREEN"
            if "DEPLOYED" in msg:
                return "SC"
            return None
        if "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:
            return "VSC"
        if "VSC ENDING" in msg or "VIRTUAL SAFETY CAR ENDING" in msg or flag == "GREEN" or "TRACK CLEAR" in msg:
            return "GREEN"
        if flag in ("YELLOW", "DOUBLE YELLOW") or "YELLOW" in flag:
            return "YELLOW"
        if flag == "CLEAR":
            return "GREEN"
        return None

    rc_clean["state"] = rc_clean.apply(_msg_to_state, axis=1)
    rc_events = rc_clean.dropna(subset=["state"])
    if rc_events.empty:
        return status

    # Per session backward asof join
    laps_tmp = laps[["session_key", "lap_dt"]].copy()
    laps_tmp["_orig_idx"] = laps_tmp.index
    laps_tmp = laps_tmp.dropna(subset=["lap_dt"]).sort_values("lap_dt")

    merged_parts = []
    for sk, grp in laps_tmp.groupby("session_key"):
        rc_sk = rc_events[rc_events["session_key"] == sk][["rc_dt", "state"]].sort_values("rc_dt")
        if rc_sk.empty:
            grp = grp.copy()
            grp["state"] = "GREEN"
            merged_parts.append(grp)
        else:
            m = pd.merge_asof(grp, rc_sk, left_on="lap_dt", right_on="rc_dt", direction="backward")
            m["state"] = m["state"].fillna("GREEN")
            merged_parts.append(m)

    if merged_parts:
        joined = pd.concat(merged_parts, ignore_index=True).set_index("_orig_idx")["state"]
        status.loc[joined.index] = joined
    return status


def _attach_causal_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach nearest prior weather observation (direction='backward') per session to prevent future leakage."""
    out = laps.copy()
    w_cols = ["air_temperature", "track_temperature", "humidity", "pressure", "rainfall", "wind_speed"]
    for c in w_cols:
        out[c] = np.nan

    if weather.empty or "date" not in weather.columns:
        return out

    w = weather.copy()
    w["w_dt"] = _parse_utc(w["date"])
    w = w.dropna(subset=["w_dt"]).sort_values("w_dt")

    laps_dt = out[["session_key", "lap_dt"]].copy()
    laps_dt["_orig_idx"] = laps_dt.index
    laps_dt = laps_dt.dropna(subset=["lap_dt"]).sort_values("lap_dt")

    parts = []
    for sk, grp in laps_dt.groupby("session_key"):
        w_sk = w[w["session_key"] == sk][["w_dt"] + [c for c in w_cols if c in w.columns]].sort_values("w_dt")
        if w_sk.empty:
            parts.append(grp)
        else:
            m = pd.merge_asof(grp, w_sk, left_on="lap_dt", right_on="w_dt", direction="backward")
            parts.append(m)

    if parts:
        joined = pd.concat(parts, ignore_index=True).set_index("_orig_idx")
        for c in w_cols:
            if c in joined.columns:
                out.loc[joined.index, c] = joined[c]
    return out


def _attach_causal_positions(laps: pd.DataFrame, positions: pd.DataFrame) -> pd.Series:
    """Attach driver position at or just before lap start (strictly backward)."""
    pos_series = pd.Series(np.nan, index=laps.index, dtype="float64")
    if positions.empty or "date" not in positions.columns:
        return pos_series

    p = positions.copy()
    p["p_dt"] = _parse_utc(p["date"])
    p = p.dropna(subset=["p_dt", "position"]).sort_values("p_dt")

    laps_dt = laps[["session_key", "driver_number", "lap_dt"]].copy()
    laps_dt["_orig_idx"] = laps_dt.index
    laps_dt = laps_dt.dropna(subset=["lap_dt"]).sort_values("lap_dt")

    parts = []
    for (sk, dn), grp in laps_dt.groupby(["session_key", "driver_number"]):
        p_sub = p[(p["session_key"] == sk) & (p["driver_number"] == dn)][["p_dt", "position"]].sort_values("p_dt")
        if p_sub.empty:
            continue
        m = pd.merge_asof(grp, p_sub, left_on="lap_dt", right_on="p_dt", direction="backward")
        parts.append(m)

    if parts:
        joined = pd.concat(parts, ignore_index=True).set_index("_orig_idx")["position"]
        pos_series.loc[joined.index] = joined
    return pos_series


def run_cleaning_and_audit() -> dict[str, Any]:
    """Read immutable raw Parquet tables, clean/audit, and write processed Parquet + audit report."""
    cfgs = load_all_configs()
    raw_pq = Path(cfgs["project"]["paths"]["raw_data"]) / "parquet"
    proc_dir = Path(cfgs["project"]["paths"]["processed_data"])
    reports_dir = Path(cfgs["project"]["paths"]["artifacts_reports"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    laps_raw = pd.read_parquet(raw_pq / "openf1_laps.parquet")
    stints_raw = pd.read_parquet(raw_pq / "openf1_stints.parquet")
    pit_raw = pd.read_parquet(raw_pq / "openf1_pit.parquet")
    weather_raw = pd.read_parquet(raw_pq / "openf1_weather.parquet")
    rc_raw = pd.read_parquet(raw_pq / "openf1_race_control.parquet")
    drivers_raw = pd.read_parquet(raw_pq / "openf1_drivers.parquet")
    sessions_raw = pd.read_parquet(raw_pq / "openf1_sessions.parquet")
    results_raw = pd.read_parquet(raw_pq / "openf1_results.parquet")
    pos_raw = pd.read_parquet(raw_pq / "openf1_positions.parquet")
    jol_results = pd.read_parquet(raw_pq / "jolpica_results.parquet")
    jol_quali = pd.read_parquet(raw_pq / "jolpica_qualifying.parquet")
    jol_pitstops = pd.read_parquet(raw_pq / "jolpica_pitstops.parquet")

    audit_stats: dict[str, Any] = {
        "raw_laps_rows": int(len(laps_raw)),
        "raw_sessions_rows": int(len(sessions_raw)),
        "raw_stints_rows": int(len(stints_raw)),
        "raw_pit_rows": int(len(pit_raw)),
    }

    # 1. Deduplicate drivers per session
    drv = drivers_raw.drop_duplicates(subset=["session_key", "driver_number"], keep="last").copy()
    drv = drv.rename(columns={"name_acronym": "driver_code"})

    # 2. Deduplicate raw laps by (session_key, driver_number, lap_number)
    dup_laps = int(laps_raw.duplicated(subset=["session_key", "driver_number", "lap_number"]).sum())
    audit_stats["duplicate_laps_removed"] = dup_laps
    laps = laps_raw.drop_duplicates(subset=["session_key", "driver_number", "lap_number"], keep="last").copy()

    # Invalid lap numbers (< 1)
    invalid_lap_num = int((laps["lap_number"] < 1).sum())
    audit_stats["invalid_lap_numbers_removed"] = invalid_lap_num
    laps = laps[laps["lap_number"] >= 1].copy()

    # 3. Parse timestamps & attach driver info
    laps["lap_dt"] = _parse_utc(laps["date_start"])
    audit_stats["invalid_timestamps"] = int(laps["lap_dt"].isna().sum())

    laps = laps.merge(
        drv[["session_key", "driver_number", "driver_code", "team_name", "full_name"]],
        on=["session_key", "driver_number"],
        how="left",
    )

    # 4. Attach stints (compound, stint_number, tyre_age)
    laps = attach_stints_to_laps(laps, stints_raw)

    # 5. Attach pit-in events
    pit_clean = pit_raw.drop_duplicates(subset=["session_key", "driver_number", "lap_number"], keep="last").copy()
    pit_clean["is_pit_in_lap"] = True
    laps = laps.merge(
        pit_clean[["session_key", "driver_number", "lap_number", "is_pit_in_lap", "pit_duration", "stop_duration", "lane_duration"]],
        on=["session_key", "driver_number", "lap_number"],
        how="left",
    )
    laps["is_pit_in_lap"] = laps["is_pit_in_lap"].fillna(False).astype(bool)

    # 6. Causal weather, track status, and position at lap start
    laps = _attach_causal_weather(laps, weather_raw)
    laps["track_status"] = _derive_track_status_per_lap(laps, rc_raw)
    laps["position_at_lap_start"] = _attach_causal_positions(laps, pos_raw)

    # 7. Attach pre-race qualifying & grid info from Jolpica (strictly pre-race!)
    # Match via (season, driver_code, country/circuit approximation)
    if not jol_results.empty and not jol_quali.empty:
        jol_pre = jol_results[["season", "round", "circuit_id", "country" if "country" in jol_results.columns else "race_name", "driver_code", "grid", "constructor_id"]].copy()
        jol_q = jol_quali[["season", "round", "driver_code", "quali_position"]].drop_duplicates(subset=["season", "round", "driver_code"])
        jol_pre = jol_pre.merge(jol_q, on=["season", "round", "driver_code"], how="left")
        # Map session_key -> (season, round) using date matching against sessions
        sess_races = sessions_raw[sessions_raw["session_name"] == "Race"][["session_key", "season", "date_start", "country_name", "circuit_short_name"]].drop_duplicates("session_key")
        sess_races["race_date"] = sess_races["date_start"].astype(str).str[:10]
        jol_sched = pd.read_parquet(raw_pq / "jolpica_schedules.parquet")
        sess_map = sess_races.merge(
            jol_sched[["season", "round", "date", "circuit_id"]],
            left_on=["season", "race_date"],
            right_on=["season", "date"],
            how="left",
        )
        laps = laps.merge(sess_map[["session_key", "round", "circuit_id"]].drop_duplicates("session_key"), on="session_key", how="left")
        laps = laps.merge(
            jol_pre[["season", "round", "driver_code", "grid", "quali_position"]].drop_duplicates(["season", "round", "driver_code"]),
            on=["season", "round", "driver_code"],
            how="left",
        )
        laps = laps.rename(columns={"grid": "grid_position"})

    # 8. Classify lap conditions without blind deletion
    laps = classify_lap_conditions(laps)

    # Sort chronologically by season, date_start_session, session_key, driver_number, lap_number
    laps = laps.sort_values(["season", "date_start_session", "session_key", "driver_number", "lap_number"]).reset_index(drop=True)

    # Build race-level summary table (with SC/VSC/Red-Flag/Rain indicators for Safety Car modeling)
    race_laps = laps[laps["session_name"] == "Race"].copy()
    race_summary = _build_race_summary(race_laps, rc_raw, pit_clean, weather_raw, sessions_raw, results_raw)

    # Save processed datasets
    laps.to_parquet(proc_dir / "laps_cleaned.parquet", index=False)
    pit_clean.to_parquet(proc_dir / "pit_stops_cleaned.parquet", index=False)
    stints_raw.drop_duplicates(subset=["session_key", "driver_number", "stint_number"]).to_parquet(
        proc_dir / "stints_cleaned.parquet", index=False
    )
    race_summary.to_parquet(proc_dir / "race_summary.parquet", index=False)
    jol_pitstops.to_parquet(proc_dir / "jolpica_pitstops.parquet", index=False)
    jol_results.to_parquet(proc_dir / "jolpica_results.parquet", index=False)

    # Build data quality audit stats & report
    missing_prof = compute_missing_profile(laps)
    class_counts = laps["pace_classification"].value_counts().to_dict()
    audit_stats["processed_laps_rows"] = int(len(laps))
    audit_stats["clean_green_dry_race_laps"] = int(race_laps["is_clean_green_dry"].sum())
    audit_stats["race_sessions_count"] = int(race_summary["session_key"].nunique()) if not race_summary.empty else 0
    audit_stats["classification_counts"] = {str(k): int(v) for k, v in class_counts.items()}
    audit_stats["season_coverage"] = race_laps.groupby("season")["session_key"].nunique().to_dict()
    audit_stats["circuit_coverage"] = race_laps.groupby("circuit_short_name")["session_key"].nunique().to_dict()
    audit_stats["compound_coverage"] = race_laps["compound"].value_counts().to_dict()

    _write_quality_report(reports_dir / "02_data_quality_audit.md", audit_stats, missing_prof, race_summary)
    logger.info("Cleaning complete: %d laps -> %d clean green dry race laps across %d races",
                len(laps), audit_stats["clean_green_dry_race_laps"], audit_stats["race_sessions_count"])
    return audit_stats


def _build_race_summary(
    race_laps: pd.DataFrame,
    rc_raw: pd.DataFrame,
    pit_clean: pd.DataFrame,
    weather_raw: pd.DataFrame,
    sessions_raw: pd.DataFrame,
    results_raw: pd.DataFrame,
) -> pd.DataFrame:
    if race_laps.empty:
        return pd.DataFrame()

    rows = []
    for sk, grp in race_laps.groupby("session_key"):
        rc_sk = rc_raw[rc_raw["session_key"] == sk] if not rc_raw.empty else pd.DataFrame()
        msgs = rc_sk["message"].astype(str).str.upper() if not rc_sk.empty else pd.Series([], dtype=str)
        cats = rc_sk["category"].astype(str).str.upper() if not rc_sk.empty else pd.Series([], dtype=str)
        flags = rc_sk["flag"].astype(str).str.upper() if not rc_sk.empty else pd.Series([], dtype=str)

        has_sc = bool(msgs.str.contains(r"\bSAFETY CAR DEPLOYED\b", regex=True).any())
        has_vsc = bool(msgs.str.contains(r"\b(?:VIRTUAL SAFETY CAR|VSC) DEPLOYED\b", regex=True).any())
        has_red = bool((flags == "RED").any() or msgs.str.contains(r"\bRED FLAG\b", regex=True).any() & ~msgs.str.contains("CHEQUERED").all())
        # Strict Red Flag check: exact RED flag or message starting with RED FLAG / RACE SUSPENDED
        has_red = bool((flags == "RED").any() or msgs.str.contains(r"^(?:RED FLAG|SESSION SUSPENDED)", regex=True).any())
        has_rain = bool((grp["rainfall"].fillna(0) > 0).any() or grp["compound"].isin(["INTERMEDIATE", "WET"]).any())

        pit_sk = pit_clean[pit_clean["session_key"] == sk] if not pit_clean.empty else pd.DataFrame()
        valid_pit = pit_sk[(pit_sk["pit_duration"].notna()) & (pit_sk["pit_duration"] > 10) & (pit_sk["pit_duration"] < 60)] if not pit_sk.empty else pd.DataFrame()

        rows.append({
            "season": int(grp["season"].iloc[0]),
            "session_key": int(sk),
            "date_start_session": str(grp["date_start_session"].iloc[0]),
            "country_name": str(grp["country_name"].iloc[0]),
            "circuit_short_name": str(grp["circuit_short_name"].iloc[0]),
            "total_race_laps_max": int(grp["lap_number"].max()),
            "drivers_started": int(grp["driver_number"].nunique()),
            "total_lap_rows": int(len(grp)),
            "had_safety_car": has_sc,
            "had_vsc": has_vsc,
            "had_red_flag": has_red,
            "had_rain": has_rain,
            "mean_track_temp": float(grp["track_temperature"].mean()) if grp["track_temperature"].notna().any() else np.nan,
            "mean_air_temp": float(grp["air_temperature"].mean()) if grp["air_temperature"].notna().any() else np.nan,
            "median_pit_lane_duration": float(valid_pit["pit_duration"].median()) if not valid_pit.empty else np.nan,
            "median_stop_duration": float(valid_pit["stop_duration"].dropna().median()) if (not valid_pit.empty and valid_pit["stop_duration"].notna().any()) else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["season", "date_start_session"]).reset_index(drop=True)


def _write_quality_report(path: Path, stats: dict[str, Any], missing_prof: pd.DataFrame, race_summary: pd.DataFrame) -> None:
    lines = [
        "# 2. Data-Quality Audit Report",
        "",
        "## Summary Metrics",
        "",
        f"- **Raw downloaded lap records:** {stats['raw_laps_rows']:,}",
        f"- **Duplicate (session, driver, lap) records removed:** {stats['duplicate_laps_removed']:,} ({100.0 * stats['duplicate_laps_removed'] / max(stats['raw_laps_rows'], 1):.3f}%)",
        f"- **Invalid lap numbers (< 1) removed:** {stats['invalid_lap_numbers_removed']:,}",
        f"- **Invalid/missing lap start timestamps:** {stats['invalid_timestamps']:,}",
        f"- **Processed lap records retained (all sessions):** {stats['processed_laps_rows']:,}",
        f"- **Clean green-flag dry race pace laps:** {stats['clean_green_dry_race_laps']:,}",
        f"- **Valid Race sessions:** {stats['race_sessions_count']}",
        "",
        "## Lap Condition Classification (Non-Destructive)",
        "",
        "| Classification | Count | Share (%) |",
        "|---|---|---|",
    ]
    total_laps = max(stats["processed_laps_rows"], 1)
    for k, v in sorted(stats["classification_counts"].items(), key=lambda x: -x[1]):
        lines.append(f"| `{k}` | {v:,} | {100.0 * v / total_laps:.2f}% |")

    lines += [
        "",
        "## Season Coverage (Race Sessions)",
        "",
        "| Season | Race Sessions |",
        "|---|---|",
    ]
    for s, c in sorted(stats["season_coverage"].items()):
        lines.append(f"| {s} | {c} |")

    lines += [
        "",
        "## Compound Coverage (All Processed Laps)",
        "",
        "| Compound | Lap Count |",
        "|---|---|",
    ]
    for comp, c in sorted(stats["compound_coverage"].items(), key=lambda x: -x[1]):
        lines.append(f"| `{comp}` | {c:,} |")

    lines += [
        "",
        "## Missing Value Profile (Top 15 Columns)",
        "",
        "| Column | Missing Count | Missing % |",
        "|---|---|---|",
    ]
    for row in missing_prof.head(15).itertuples(index=False):
        lines.append(f"| `{row.column}` | {row.missing_count:,} | {row.missing_pct:.2f}% |")

    path.write_text("\n".join(lines), encoding="utf-8")
