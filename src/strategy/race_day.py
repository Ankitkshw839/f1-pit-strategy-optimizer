"""Source-independent race-day execution mode with latency visibility and undercut/overcut evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol
import numpy as np
import pandas as pd

from src.data.openf1_loader import OpenF1Client
from src.strategy.constraints import EventConstraints, StrategyPlan, TyreSet
from src.strategy.optimizer import optimize_strategies
from src.strategy.race_simulator import RaceContext, precompute_degradation_lookup, simulate_single_race


@dataclass
class RaceDaySnapshot:
    """Strictly time-bounded race state at decision lap."""
    source_name: str
    freshness_mode: str  # LIVE | DELAYED | SIMULATED_REPLAY | OFFLINE_CACHED
    data_age_seconds: float | None
    current_lap: int
    driver_code: str
    team_name: str
    current_compound: str
    current_tyre_age: int
    completed_stops: int
    used_compounds: set[str]
    recent_green_laps: list[float]
    track_status: str
    track_temp: float
    air_temp: float
    gap_ahead_sec: float | None = None
    gap_behind_sec: float | None = None
    error_message: str | None = None


class RaceTimingProvider(Protocol):
    def fetch_race_snapshot(self, session_key: int, driver_number: int, max_lap: int | None = None) -> RaceDaySnapshot: ...


class OpenF1RaceDayProvider:
    """Retrieves latest available OpenF1 timing without ever exposing future laps."""

    def __init__(self, client: OpenF1Client, circuit_name: str = "Lusail") -> None:
        self.client = client
        self.circuit_name = circuit_name

    def fetch_race_snapshot(self, session_key: int, driver_number: int, max_lap: int | None = None) -> RaceDaySnapshot:
        bundle = self.client.fetch_session_bundle(
            session_key,
            endpoints=["laps", "stints", "pit", "weather", "drivers"],
            force_refresh=True,
        )
        laps = pd.DataFrame(bundle["data"].get("laps", []))
        if laps.empty:
            return RaceDaySnapshot(
                source_name="OpenF1",
                freshness_mode="OFFLINE_CACHED",
                data_age_seconds=None,
                current_lap=1,
                driver_code="UNK",
                team_name="UNK",
                current_compound="MEDIUM",
                current_tyre_age=0,
                completed_stops=0,
                used_compounds=set(),
                recent_green_laps=[],
                track_status="GREEN",
                track_temp=28.0,
                air_temp=24.0,
                error_message="Race session timing not yet published or unreachable on OpenF1.",
            )

        drv_laps = laps[laps["driver_number"] == driver_number].sort_values("lap_number")
        if max_lap is not None:
            drv_laps = drv_laps[drv_laps["lap_number"] <= max_lap]

        cur_lap = int(drv_laps["lap_number"].max()) if not drv_laps.empty else 1
        stints = pd.DataFrame(bundle["data"].get("stints", []))
        drv_stints = stints[(stints["driver_number"] == driver_number) & (stints["lap_start"] <= cur_lap)].sort_values("stint_number") if not stints.empty else pd.DataFrame()
        cur_comp = str(drv_stints["compound"].iloc[-1]) if not drv_stints.empty else "MEDIUM"
        if not drv_stints.empty:
            st_start = int(drv_stints["lap_start"].iloc[-1])
            prior = int(drv_stints["tyre_age_at_start"].iloc[-1] or 0)
            cur_age = prior + (cur_lap - st_start + 1)
            used_comps = set(drv_stints["compound"].astype(str).tolist())
            completed_stops = max(0, len(drv_stints) - 1)
        else:
            cur_age = cur_lap
            used_comps = {cur_comp}
            completed_stops = 0

        recent_laps = drv_laps["lap_duration"].dropna().tail(5).astype(float).tolist()
        w = pd.DataFrame(bundle["data"].get("weather", []))
        tt = float(w["track_temperature"].iloc[-1]) if not w.empty else 28.0
        at = float(w["air_temperature"].iloc[-1]) if not w.empty else 24.0

        drv_df = pd.DataFrame(bundle["data"].get("drivers", []))
        d_row = drv_df[drv_df["driver_number"] == driver_number] if not drv_df.empty else pd.DataFrame()
        d_code = str(d_row["name_acronym"].iloc[0]) if not d_row.empty else str(driver_number)
        t_name = str(d_row["team_name"].iloc[0]) if not d_row.empty else "Unknown"

        age_s = None
        if not drv_laps.empty and "date_start" in drv_laps.columns:
            last_ts = pd.to_datetime(drv_laps["date_start"].iloc[-1], utc=True, errors="coerce")
            if pd.notna(last_ts):
                age_s = max(0.0, (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds())

        freshness = "LIVE" if (age_s is not None and age_s < 120) else "DELAYED"
        return RaceDaySnapshot(
            source_name="OpenF1",
            freshness_mode=freshness,
            data_age_seconds=age_s,
            current_lap=cur_lap,
            driver_code=d_code,
            team_name=t_name,
            current_compound=cur_comp,
            current_tyre_age=cur_age,
            completed_stops=completed_stops,
            used_compounds=used_comps,
            recent_green_laps=recent_laps,
            track_status="GREEN",
            track_temp=tt,
            air_temp=at,
        )


def evaluate_race_day_decision(
    snapshot: RaceDaySnapshot,
    ctx: RaceContext,
    constraints: EventConstraints,
    remaining_sets: list[TyreSet],
    deg_model: Any,
    uncertainty_bundle: dict[str, Any],
    n_sims: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """At decision lap, compare pitting immediately vs waiting and identify undercut/SC opportunities."""
    next_lap = snapshot.current_lap + 1
    if next_lap >= constraints.race_distance_laps:
        return {"status": "FINAL_LAP", "message": "Race nearly finished; stay out."}

    # Re-optimize remaining race from next_lap onwards
    opt = optimize_strategies(
        ctx=ctx,
        constraints=constraints,
        available_sets=remaining_sets,
        deg_model=deg_model,
        uncertainty_bundle=uncertainty_bundle,
        stop_counts=(0, 1, 2, 3),
        pit_lap_step=2,
        n_sims=n_sims,
        top_k_mc=25,
        seed=seed,
        start_lap=next_lap,
        current_stint_compound=snapshot.current_compound,
        current_stint_prior_laps=snapshot.current_tyre_age,
        already_completed_stops=snapshot.completed_stops,
        already_used_compounds=snapshot.used_compounds,
    )
    rankings = opt["rankings"]
    best = opt["best_strategy"]

    # Compare pitting immediately (at next_lap) vs best stay-out plan
    pit_now_rows = rankings[rankings["pit_laps"].str.startswith(f"[{next_lap}") | rankings["pit_laps"].str.startswith(f"[{next_lap + 1}")]
    stay_out_rows = rankings[~rankings.index.isin(pit_now_rows.index)]

    pit_now_time = float(pit_now_rows["mean_time_s"].min()) if not pit_now_rows.empty else float(best["mean_time_s"] + 4.0)
    stay_out_time = float(stay_out_rows["mean_time_s"].min()) if not stay_out_rows.empty else float(best["mean_time_s"])
    delta_pit_now_vs_wait = pit_now_time - stay_out_time

    # Undercut potential: fresh-tyre pace gain over 2 laps vs pit-in/out loss
    deg_lookup = opt["deg_lookup"]
    cur_deg = deg_lookup.get(snapshot.current_compound, deg_lookup["MEDIUM"])
    age_idx = min(snapshot.current_tyre_age, len(cur_deg) - 1)
    fresh_hard_gain_per_lap = float(cur_deg[age_idx]) - 0.35
    undercut_2lap_gain = 2.0 * max(0.0, fresh_hard_gain_per_lap)

    return {
        "freshness_mode": snapshot.freshness_mode,
        "data_age_seconds": snapshot.data_age_seconds,
        "decision_lap": snapshot.current_lap,
        "best_overall_strategy": best["label"],
        "best_next_pit_lap": eval(best["pit_laps"])[0] if eval(best["pit_laps"]) else None,
        "best_next_compound": best["compounds"].split(" -> ")[1] if " -> " in best["compounds"] else snapshot.current_compound,
        "expected_loss_pitting_now_vs_waiting_s": round(delta_pit_now_vs_wait, 2),
        "undercut_2lap_pace_gain_s": round(undercut_2lap_gain, 2),
        "sc_pit_discount_saving_s": round(ctx.green_pit_loss_sec - ctx.sc_pit_loss_sec, 2),
        "rankings": rankings,
    }
