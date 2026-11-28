"""End-to-end dataset acquisition orchestrator for OpenF1 (2023-2026), Jolpica-F1 (2018-2026), and Qatar 2026."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd

from src.data.cache_manager import CacheManager
from src.data.fastf1_loader import FastF1Loader
from src.data.historical_loader import JolpicaClient
from src.data.openf1_loader import OpenF1Client
from src.data.qatar_loader import Qatar2026Loader
from src.data.schema import schema_to_markdown
from src.utils.config import ensure_project_dirs, load_all_configs
from src.utils.logging import get_logger


def _flatten_openf1_sessions(sessions: list[dict[str, Any]], year: int) -> list[dict[str, Any]]:
    rows = []
    for s in sessions:
        s_copy = dict(s)
        s_copy["season"] = int(s.get("year", year))
        rows.append(s_copy)
    return rows


def run_acquisition(
    openf1_years: list[int] | None = None,
    jolpica_years: list[int] | None = None,
    cutoff_utc: datetime | None = None,
) -> dict[str, Any]:
    """Download and cache all historical and target-event data into D:/F1-Pit-Strategy-Optimizer/data/raw."""
    cfgs = load_all_configs()
    ensure_project_dirs(cfgs["project"])
    logger = get_logger("download", cfgs["project"]["logging"]["log_file"])

    raw_dir = Path(cfgs["project"]["paths"]["raw_data"])
    meta_dir = Path(cfgs["project"]["paths"]["metadata"])
    reports_dir = Path(cfgs["project"]["paths"]["artifacts_reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Save reproducible data dictionary
    dict_path = meta_dir / "data_dictionary.md"
    dict_path.write_text(schema_to_markdown(), encoding="utf-8")

    cache = CacheManager(raw_dir / "api_cache", meta_dir)
    of1_cfg = cfgs["data_sources"]["openf1"]
    jol_cfg = cfgs["data_sources"]["jolpica"]

    openf1 = OpenF1Client(
        base_url=of1_cfg["base_url"],
        cache=cache,
        timeout_seconds=of1_cfg["timeout_seconds"],
        max_retries=of1_cfg["max_retries"],
        rate_limit_delay=of1_cfg["rate_limit_delay_seconds"],
    )
    jolpica = JolpicaClient(
        base_url=jol_cfg["base_url"],
        cache=cache,
        timeout_seconds=jol_cfg["timeout_seconds"],
        max_retries=jol_cfg["max_retries"],
        rate_limit_delay=jol_cfg["rate_limit_delay_seconds"],
    )
    ff1 = FastF1Loader(cfgs["project"]["paths"]["fastf1_cache"])

    now_utc = cutoff_utc or datetime.now(timezone.utc)
    o_years = openf1_years or of1_cfg["available_years"]
    j_years = jolpica_years or jol_cfg["historical_years"]

    # 1. OpenF1 Race sessions (2023-2026) + Lusail historical Practice/Qualifying
    all_sessions: list[dict[str, Any]] = []
    all_laps: list[pd.DataFrame] = []
    all_stints: list[pd.DataFrame] = []
    all_pit: list[pd.DataFrame] = []
    all_weather: list[pd.DataFrame] = []
    all_rc: list[pd.DataFrame] = []
    all_drivers: list[pd.DataFrame] = []
    all_results: list[pd.DataFrame] = []
    all_positions: list[pd.DataFrame] = []

    downloaded_count = 0
    cached_count = 0
    skipped_future = 0
    empty_sessions: list[dict[str, Any]] = []

    for yr in o_years:
        sessions = openf1.get_sessions(yr)
        all_sessions.extend(_flatten_openf1_sessions(sessions, yr))
        # Select Race sessions, plus Lusail Qualifying/Practice for Qatar context
        target_sessions = [
            s for s in sessions
            if s.get("session_name") == "Race"
            or (
                "lusail" in str(s.get("circuit_short_name", "")).lower()
                and s.get("session_name") in ("Qualifying", "Practice 1", "Practice 2", "Practice 3", "Sprint")
            )
        ]
        logger.info("OpenF1 %d: %d total sessions, %d target sessions", yr, len(sessions), len(target_sessions))

        for s in target_sessions:
            sk = int(s["session_key"])
            if not openf1.is_session_completed(s, now_utc=now_utc):
                skipped_future += 1
                logger.info("Skipping future/incomplete session sk=%s (%s %s)", sk, yr, s.get("country_name"))
                continue

            bundle = openf1.fetch_session_bundle(sk)
            for ep, st in bundle["statuses"].items():
                if st == "downloaded":
                    downloaded_count += 1
                elif st == "cached":
                    cached_count += 1

            laps = bundle["data"].get("laps", [])
            if not laps:
                empty_sessions.append({
                    "season": yr,
                    "session_key": sk,
                    "country_name": s.get("country_name"),
                    "circuit_short_name": s.get("circuit_short_name"),
                    "session_name": s.get("session_name"),
                })
                continue

            meta_cols = {
                "season": yr,
                "session_key": sk,
                "meeting_key": s.get("meeting_key"),
                "country_name": s.get("country_name"),
                "circuit_short_name": s.get("circuit_short_name"),
                "session_name": s.get("session_name"),
                "date_start_session": s.get("date_start"),
            }

            def _to_df(key: str) -> pd.DataFrame:
                rows = bundle["data"].get(key, [])
                if not rows:
                    return pd.DataFrame()
                df = pd.DataFrame(rows)
                for k, v in meta_cols.items():
                    if k not in df.columns:
                        df[k] = v
                return df

            for container, key in [
                (all_laps, "laps"),
                (all_stints, "stints"),
                (all_pit, "pit"),
                (all_weather, "weather"),
                (all_rc, "race_control"),
                (all_drivers, "drivers"),
                (all_results, "session_result"),
                (all_positions, "position"),
            ]:
                df_part = _to_df(key)
                if not df_part.empty:
                    container.append(df_part)

    # Save consolidated raw Parquet tables (immutable raw layer)
    raw_parquet_dir = raw_dir / "parquet"
    raw_parquet_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "openf1_sessions": pd.DataFrame(all_sessions),
        "openf1_laps": pd.concat(all_laps, ignore_index=True) if all_laps else pd.DataFrame(),
        "openf1_stints": pd.concat(all_stints, ignore_index=True) if all_stints else pd.DataFrame(),
        "openf1_pit": pd.concat(all_pit, ignore_index=True) if all_pit else pd.DataFrame(),
        "openf1_weather": pd.concat(all_weather, ignore_index=True) if all_weather else pd.DataFrame(),
        "openf1_race_control": pd.concat(all_rc, ignore_index=True) if all_rc else pd.DataFrame(),
        "openf1_drivers": pd.concat(all_drivers, ignore_index=True) if all_drivers else pd.DataFrame(),
        "openf1_results": pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame(),
        "openf1_positions": pd.concat(all_positions, ignore_index=True) if all_positions else pd.DataFrame(),
    }
    for name, df in tables.items():
        # Convert nested list/dict or mixed-type object columns (e.g. Qualifying duration=[q1,q2,q3]) to string for clean Parquet
        for col in df.columns:
            if df[col].dtype == "object":
                non_null = df[col].dropna()
                if not non_null.empty and (
                    non_null.map(lambda x: isinstance(x, (list, dict))).any()
                    or non_null.map(type).nunique() > 1
                ):
                    df[col] = df[col].astype(str)
        df.to_parquet(raw_parquet_dir / f"{name}.parquet", index=False)

    # 2. Jolpica-F1 historical records (2018-2026 schedules, results, qualifying, pit stops)
    jol_schedules: list[dict[str, Any]] = []
    jol_results: list[dict[str, Any]] = []
    jol_qualifying: list[dict[str, Any]] = []
    jol_pitstops: list[dict[str, Any]] = []

    for yr in j_years:
        sched = jolpica.get_schedule(yr)
        for r in sched:
            jol_schedules.append({
                "season": yr,
                "round": int(r["round"]),
                "race_name": r["raceName"],
                "circuit_id": r["Circuit"]["circuitId"],
                "circuit_name": r["Circuit"]["circuitName"],
                "country": r["Circuit"]["Location"]["country"],
                "date": r["date"],
            })
        res_races = jolpica.fetch_paginated_races(yr, "results")
        for r in res_races:
            rnd = int(r["round"])
            cid = r["Circuit"]["circuitId"]
            for row in r.get("Results", []):
                jol_results.append({
                    "season": yr,
                    "round": rnd,
                    "circuit_id": cid,
                    "race_name": r["raceName"],
                    "date": r["date"],
                    "driver_number": row.get("number"),
                    "driver_code": row["Driver"].get("code"),
                    "driver_id": row["Driver"]["driverId"],
                    "constructor_id": row["Constructor"]["constructorId"],
                    "constructor_name": row["Constructor"]["name"],
                    "grid": int(row.get("grid", 0)),
                    "position": int(row.get("position", 0)),
                    "status": row.get("status"),
                    "laps": int(row.get("laps", 0)),
                })
        quali_races = jolpica.fetch_paginated_races(yr, "qualifying")
        for r in quali_races:
            rnd = int(r["round"])
            cid = r["Circuit"]["circuitId"]
            for row in r.get("QualifyingResults", []):
                jol_qualifying.append({
                    "season": yr,
                    "round": rnd,
                    "circuit_id": cid,
                    "driver_code": row["Driver"].get("code"),
                    "driver_id": row["Driver"]["driverId"],
                    "constructor_id": row["Constructor"]["constructorId"],
                    "quali_position": int(row.get("position", 0)),
                    "q1": row.get("Q1"),
                    "q2": row.get("Q2"),
                    "q3": row.get("Q3"),
                })
        # Fetch Jolpica pit stops for 2021-2026 (including 2021 Qatar & 2022 supplementary era)
        if yr >= 2021:
            for r in res_races:
                rnd = int(r["round"])
                ps = jolpica.get_round_pitstops(yr, rnd)
                for p in ps:
                    jol_pitstops.append({
                        "season": yr,
                        "round": rnd,
                        "circuit_id": r["Circuit"]["circuitId"],
                        "driver_id": p["driverId"],
                        "lap": int(p["lap"]),
                        "stop": int(p["stop"]),
                        "duration_str": p["duration"],
                    })

    pd.DataFrame(jol_schedules).to_parquet(raw_parquet_dir / "jolpica_schedules.parquet", index=False)
    pd.DataFrame(jol_results).to_parquet(raw_parquet_dir / "jolpica_results.parquet", index=False)
    pd.DataFrame(jol_qualifying).to_parquet(raw_parquet_dir / "jolpica_qualifying.parquet", index=False)
    pd.DataFrame(jol_pitstops).to_parquet(raw_parquet_dir / "jolpica_pitstops.parquet", index=False)

    # 3. Qatar 2026 availability-aware ingest
    qatar_loader = Qatar2026Loader(openf1, cache, cfgs["qatar_2026"])
    qatar_report = qatar_loader.ingest_available_sessions(recheck_missing=True, decision_cutoff_utc=now_utc)

    # 4. FastF1 auth check & schedule verification
    ff1_status = {
        "has_credentials": ff1.has_f1_credentials(),
        "fastf1_2026_events": int(len(ff1.get_event_schedule(2026))),
    }

    summary = {
        "acquired_at_utc": now_utc.isoformat(),
        "openf1_api_calls_downloaded": downloaded_count,
        "openf1_api_calls_cached": cached_count,
        "openf1_skipped_future": skipped_future,
        "openf1_empty_sessions": empty_sessions,
        "table_row_counts": {k: int(len(v)) for k, v in tables.items()},
        "jolpica_row_counts": {
            "schedules": len(jol_schedules),
            "results": len(jol_results),
            "qualifying": len(jol_qualifying),
            "pitstops": len(jol_pitstops),
        },
        "qatar_2026_availability": qatar_report,
        "fastf1_status": ff1_status,
    }
    cache.update_manifest("download_manifest.json", summary)
    _write_acquisition_report(reports_dir / "01_dataset_acquisition_report.md", summary)
    logger.info("Acquisition complete: %s", summary["table_row_counts"])
    return summary


def _write_acquisition_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# 1. Dataset Acquisition Report",
        "",
        f"- **Timestamp (UTC):** {summary['acquired_at_utc']}",
        f"- **FastF1 Authenticated:** `{summary['fastf1_status']['has_credentials']}` "
        f"(2026 schedule verified: {summary['fastf1_status']['fastf1_2026_events']} events). "
        "Note: FastF1 3.9+ live-timing archives require F1 account credentials (`F1_USERNAME`/`F1_PASSWORD`), "
        "so OpenF1 API + Jolpica-F1 serve as the primary unauthenticated data backbone.",
        f"- **OpenF1 Requests:** {summary['openf1_api_calls_downloaded']} downloaded, "
        f"{summary['openf1_api_calls_cached']} served from cache, "
        f"{summary['openf1_skipped_future']} future sessions skipped.",
        "",
        "## OpenF1 Raw Table Counts (2023–2026)",
        "",
        "| Table | Row Count |",
        "|---|---|",
    ]
    for k, v in summary["table_row_counts"].items():
        lines.append(f"| `{k}` | {v:,} |")
    lines += [
        "",
        "## Jolpica-F1 Historical Table Counts (2018–2026)",
        "",
        "| Table | Row Count |",
        "|---|---|",
    ]
    for k, v in summary["jolpica_row_counts"].items():
        lines.append(f"| `jolpica_{k}` | {v:,} |")
    lines += [
        "",
        "## Empty / Anomalous OpenF1 Sessions Detected",
        "",
    ]
    if summary["openf1_empty_sessions"]:
        for es in summary["openf1_empty_sessions"]:
            lines.append(f"- Season {es['season']} | sk={es['session_key']} | {es['country_name']} ({es['circuit_short_name']}) | {es['session_name']}")
    else:
        lines.append("- None")
    lines += [
        "",
        "## 2026 Qatar GP Weekend Availability",
        "",
        "| Session | Session Key | Status | Drivers | Laps | Stints | Weather | Race Control |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, info in summary["qatar_2026_availability"]["sessions"].items():
        lines.append(
            f"| {label} | {info['session_key']} | `{info['status']}` | "
            f"{info.get('drivers_count', 0)} | {info.get('laps_count', 0)} | "
            f"{info.get('stints_count', 0)} | {info.get('weather_count', 0)} | {info.get('race_control_count', 0)} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
