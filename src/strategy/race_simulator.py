"""Lap-by-lap race physics & ML-driven strategy simulator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd

from src.features.feature_pipeline import DEGRADATION_FEATURE_COLS
from src.strategy.constraints import StrategyPlan, TyreSet


@dataclass(frozen=True)
class RaceContext:
    """Confirmed and modeled parameters for a driver's race simulation."""
    event_name: str
    circuit_name: str
    driver_code: str
    team_name: str
    total_laps: int
    base_fuel_corrected_pace_sec: float  # Pace on fresh medium tyre with empty fuel reference
    green_pit_loss_sec: float
    sc_pit_loss_sec: float
    vsc_pit_loss_sec: float
    pit_loss_std_sec: float
    track_temp_start: float
    track_temp_end: float
    air_temp: float
    humidity: float
    sc_prob: float
    vsc_prob: float
    rain_prob: float = 0.01
    is_2026_gen: int = 1
    fuel_burn_sec_per_lap: float = 0.055
    compound_base_offsets_sec: dict[str, float] | None = None  # Relative to MEDIUM (e.g. SOFT=-0.55, MEDIUM=0.0, HARD=+0.45)


def precompute_degradation_lookup(
    deg_model: Any,
    ctx: RaceContext,
    max_age: int = 40,
    track_temp_override: float | None = None,
    within_stint_priors: dict[str, dict[str, float]] | None = None,
) -> dict[str, np.ndarray]:
    """Precompute predicted degradation (sec) blending ML temperature/circuit modulation with within-stint wear physics."""
    softness = {"HARD": 1.0, "MEDIUM": 2.0, "SOFT": 3.0}
    tt = track_temp_override if track_temp_override is not None else 0.5 * (ctx.track_temp_start + ctx.track_temp_end)
    rows = []
    for comp in ("HARD", "MEDIUM", "SOFT"):
        for age in range(max_age + 1):
            rows.append({
                "circuit_key_name": ctx.circuit_name,
                "is_2026_gen": ctx.is_2026_gen,
                "driver_code_clean": ctx.driver_code,
                "team_name_clean": ctx.team_name,
                "compound": comp,
                "compound_softness": softness[comp],
                "tyre_age_clean": float(age),
                "tyre_age_sq": float(age ** 2),
                "tyre_age_log1p": float(np.log1p(age)),
                "lap_in_stint_clean": float(age + 1),
                "stint_number_clean": 1.0,
                "is_used_tyre_at_stint_start": 0,
                "lap_number": float(min(age + 1, ctx.total_laps)),
                "race_progress": float(min((age + 1) / max(ctx.total_laps, 1), 1.0)),
                "fuel_remaining_proxy": float(max(1.0 - (age + 1) / max(ctx.total_laps, 1), 0.0)),
                "track_temp_clean": float(tt),
                "air_temp_clean": float(ctx.air_temp),
                "humidity_clean": float(ctx.humidity),
                "track_air_temp_diff": float(tt - ctx.air_temp),
            })
    df = pd.DataFrame(rows)
    try:
        preds = np.asarray(deg_model.predict(df[DEGRADATION_FEATURE_COLS]), dtype=float)
    except Exception:
        # Fallback if unpickled model has minor sklearn minor-version transformer attribute differences
        preds = None

    priors = within_stint_priors or {
        "HARD": {"linear_slope_sec_per_lap": 0.048, "quad_cliff_coeff": 0.0012, "cliff_onset_age": 26.0},
        "MEDIUM": {"linear_slope_sec_per_lap": 0.072, "quad_cliff_coeff": 0.0028, "cliff_onset_age": 18.0},
        "SOFT": {"linear_slope_sec_per_lap": 0.120, "quad_cliff_coeff": 0.0085, "cliff_onset_age": 11.0},
    }
    # Lusail high-speed lateral loads accelerate Soft/Medium thermal degradation (confirmed in Lusail within-stint slopes)
    is_lusail = "lusail" in ctx.circuit_name.lower()
    circ_comp_mult = {"HARD": 1.0, "MEDIUM": 1.12 if is_lusail else 1.0, "SOFT": 1.38 if is_lusail else 1.0}
    # Temperature multiplier: hotter track accelerates thermal degradation modestly
    temp_factor = float(np.clip(1.0 + 0.012 * (tt - 28.0), 0.85, 1.35))

    lookup: dict[str, np.ndarray] = {}
    idx = 0
    ages = np.arange(max_age + 1, dtype=float)
    for comp in ("HARD", "MEDIUM", "SOFT"):
        p = priors[comp]
        excess = np.maximum(0.0, ages - p["cliff_onset_age"])
        phys_arr = temp_factor * circ_comp_mult[comp] * (p["linear_slope_sec_per_lap"] * ages + p["quad_cliff_coeff"] * (excess ** 2))
        if preds is not None and len(preds) >= idx + max_age + 1:
            ml_arr = preds[idx : idx + max_age + 1].copy()
            ml_rel = np.maximum.accumulate(np.maximum(ml_arr - ml_arr[0], 0.0))
            blended = 0.25 * ml_rel + 0.75 * phys_arr
        else:
            blended = phys_arr
        lookup[comp] = np.maximum.accumulate(np.maximum(blended, 0.0))
        idx += max_age + 1
    return lookup


def simulate_single_race(
    strategy: StrategyPlan,
    ctx: RaceContext,
    deg_lookup: dict[str, np.ndarray],
    available_sets_map: dict[str, TyreSet],
    lap_noise_draws: np.ndarray,
    pit_noise_draws: np.ndarray,
    sc_laps_mask: np.ndarray | None = None,
    vsc_laps_mask: np.ndarray | None = None,
    rain_laps_mask: np.ndarray | None = None,
    start_lap: int = 1,
    traffic_penalty_sec: float = 0.0,
) -> float:
    """Simulate cumulative race time (seconds) from start_lap to ctx.total_laps."""
    comp_offsets = ctx.compound_base_offsets_sec or {"SOFT": -0.34, "MEDIUM": 0.0, "HARD": 0.28}
    total_time = 0.0
    lap_cursor = start_lap

    for stint_idx, (comp, slen) in enumerate(zip(strategy.compounds, strategy.stint_lengths)):
        set_id = strategy.assigned_set_ids[stint_idx] if stint_idx < len(strategy.assigned_set_ids) else None
        prior_age = available_sets_map[set_id].prior_mileage_laps if (set_id and set_id in available_sets_map) else 0
        comp_offset = comp_offsets.get(comp, 0.0)
        deg_arr = deg_lookup.get(comp, deg_lookup["MEDIUM"])

        for k in range(slen):
            race_lap = lap_cursor
            tyre_age = min(prior_age + k, len(deg_arr) - 1)
            fuel_penalty = ctx.fuel_burn_sec_per_lap * (ctx.total_laps - race_lap)
            base_lap = ctx.base_fuel_corrected_pace_sec + comp_offset + deg_arr[tyre_age] + fuel_penalty

            # Lap 1 standing start / cold tyre launch penalty
            if race_lap == 1:
                base_lap += 3.8

            # Apply SC / VSC / Rain effects
            is_sc = bool(sc_laps_mask is not None and sc_laps_mask[race_lap - 1])
            is_vsc = bool(vsc_laps_mask is not None and vsc_laps_mask[race_lap - 1])
            is_rain = bool(rain_laps_mask is not None and rain_laps_mask[race_lap - 1])

            if is_sc:
                lap_t = base_lap * 1.38
            elif is_vsc:
                lap_t = base_lap * 1.24
            else:
                lap_t = base_lap + float(lap_noise_draws[race_lap - 1])
                if is_rain:
                    lap_t += 4.5

            total_time += lap_t
            lap_cursor += 1

        # Add pit-stop net loss at end of stint (except final stint)
        if stint_idx < len(strategy.stint_lengths) - 1:
            pit_lap = strategy.pit_laps[stint_idx]
            is_sc_pit = bool(sc_laps_mask is not None and sc_laps_mask[pit_lap - 1])
            is_vsc_pit = bool(vsc_laps_mask is not None and vsc_laps_mask[pit_lap - 1])
            if is_sc_pit:
                pit_loss = ctx.sc_pit_loss_sec
            elif is_vsc_pit:
                pit_loss = ctx.vsc_pit_loss_sec
            else:
                pit_loss = ctx.green_pit_loss_sec
            total_time += max(6.0, pit_loss + float(pit_noise_draws[stint_idx]))

    return float(total_time + traffic_penalty_sec)
