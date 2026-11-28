"""Monte Carlo race simulation engine using Common Random Numbers (CRN) and calibrated uncertainty."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd

from src.models.uncertainty import sample_calibrated_residuals
from src.strategy.constraints import StrategyPlan, TyreSet
from src.strategy.race_simulator import RaceContext, precompute_degradation_lookup, simulate_single_race


@dataclass
class MonteCarloScenarioBank:
    """Pre-sampled stochastic race scenarios shared across strategies (Common Random Numbers)."""
    n_sims: int
    total_laps: int
    lap_noise: np.ndarray        # (n_sims, total_laps)
    pit_noise: np.ndarray        # (n_sims, 5)
    sc_masks: np.ndarray         # (n_sims, total_laps) bool
    vsc_masks: np.ndarray        # (n_sims, total_laps) bool
    rain_masks: np.ndarray       # (n_sims, total_laps) bool
    scenario_labels: np.ndarray  # (n_sims,) str: NONE | EARLY_SC | MID_SC | LATE_SC | VSC
    track_temps: np.ndarray      # (n_sims,) float


def generate_scenario_bank(
    ctx: RaceContext,
    uncertainty_bundle: dict[str, Any],
    n_sims: int = 1000,
    seed: int = 42,
    start_lap: int = 1,
    forced_scenario: str | None = None,
) -> MonteCarloScenarioBank:
    """Generate n_sims correlated race scenarios for fair CRN strategy evaluation."""
    rng = np.random.default_rng(seed)
    L = ctx.total_laps

    # Sample calibrated residuals (with slight lap-to-lap AR(1) driver rhythm correlation)
    raw_res = sample_calibrated_residuals(uncertainty_bundle, "MEDIUM", size=n_sims * L, rng=rng).reshape(n_sims, L)
    # Blend 25% driver/session pace offset + 75% lap residual
    session_pace_jitter = rng.normal(0.0, 0.18, size=(n_sims, 1))
    lap_noise = session_pace_jitter + 0.85 * raw_res

    pit_noise = rng.normal(0.0, max(ctx.pit_loss_std_sec, 0.4), size=(n_sims, 5))
    track_temps = rng.normal(0.5 * (ctx.track_temp_start + ctx.track_temp_end), 1.8, size=n_sims)

    sc_masks = np.zeros((n_sims, L), dtype=bool)
    vsc_masks = np.zeros((n_sims, L), dtype=bool)
    rain_masks = np.zeros((n_sims, L), dtype=bool)
    labels = np.full(n_sims, "NONE", dtype=object)

    for i in range(n_sims):
        if forced_scenario == "NONE":
            continue
        elif forced_scenario == "EARLY_SC":
            s_lap = int(rng.integers(max(start_lap, 4), max(start_lap + 2, min(18, L - 5))))
            dur = int(rng.integers(3, 6))
            sc_masks[i, s_lap - 1 : min(L, s_lap - 1 + dur)] = True
            labels[i] = "EARLY_SC"
        elif forced_scenario == "MID_SC":
            s_lap = int(rng.integers(max(start_lap, 19), max(start_lap + 2, min(39, L - 5))))
            dur = int(rng.integers(3, 6))
            sc_masks[i, s_lap - 1 : min(L, s_lap - 1 + dur)] = True
            labels[i] = "MID_SC"
        elif forced_scenario == "LATE_SC":
            s_lap = int(rng.integers(max(start_lap, 40), max(start_lap + 2, L - 3)))
            dur = int(rng.integers(3, 5))
            sc_masks[i, s_lap - 1 : min(L, s_lap - 1 + dur)] = True
            labels[i] = "LATE_SC"
        elif forced_scenario == "VSC":
            s_lap = int(rng.integers(max(start_lap, 5), max(start_lap + 2, L - 3)))
            dur = int(rng.integers(2, 5))
            vsc_masks[i, s_lap - 1 : min(L, s_lap - 1 + dur)] = True
            labels[i] = "VSC"
        else:
            # Natural probabilistic sampling from SafetyCarModel probabilities
            u_sc = rng.random()
            if u_sc < ctx.sc_prob and L - start_lap >= 6:
                s_lap = int(rng.integers(max(start_lap, 3), L - 3))
                dur = int(rng.integers(3, 7))
                sc_masks[i, s_lap - 1 : min(L, s_lap - 1 + dur)] = True
                if s_lap <= L * 0.33:
                    labels[i] = "EARLY_SC"
                elif s_lap <= L * 0.68:
                    labels[i] = "MID_SC"
                else:
                    labels[i] = "LATE_SC"
            elif u_sc < min(0.95, ctx.sc_prob + ctx.vsc_prob) and L - start_lap >= 5:
                s_lap = int(rng.integers(max(start_lap, 3), L - 2))
                dur = int(rng.integers(2, 5))
                vsc_masks[i, s_lap - 1 : min(L, s_lap - 1 + dur)] = True
                labels[i] = "VSC"

        if rng.random() < ctx.rain_prob and L - start_lap >= 6:
            r_start = int(rng.integers(max(start_lap, 5), L - 3))
            r_dur = int(rng.integers(4, 12))
            rain_masks[i, r_start - 1 : min(L, r_start - 1 + r_dur)] = True

    return MonteCarloScenarioBank(
        n_sims=n_sims,
        total_laps=L,
        lap_noise=lap_noise,
        pit_noise=pit_noise,
        sc_masks=sc_masks,
        vsc_masks=vsc_masks,
        rain_masks=rain_masks,
        scenario_labels=labels,
        track_temps=track_temps,
    )


def evaluate_strategy_mc(
    strategy: StrategyPlan,
    ctx: RaceContext,
    deg_lookup: dict[str, np.ndarray],
    available_sets_map: dict[str, TyreSet],
    bank: MonteCarloScenarioBank,
    start_lap: int = 1,
    traffic_penalty_sec: float = 0.0,
) -> np.ndarray:
    """Evaluate a strategy across all n_sims scenarios using vectorized-ready loop."""
    times = np.empty(bank.n_sims, dtype=float)
    for i in range(bank.n_sims):
        times[i] = simulate_single_race(
            strategy=strategy,
            ctx=ctx,
            deg_lookup=deg_lookup,
            available_sets_map=available_sets_map,
            lap_noise_draws=bank.lap_noise[i],
            pit_noise_draws=bank.pit_noise[i],
            sc_laps_mask=bank.sc_masks[i],
            vsc_laps_mask=bank.vsc_masks[i],
            rain_laps_mask=bank.rain_masks[i],
            start_lap=start_lap,
            traffic_penalty_sec=traffic_penalty_sec,
        )
    return times
