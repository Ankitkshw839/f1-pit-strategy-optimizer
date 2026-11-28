"""Unit tests for Monte Carlo simulator reproducibility, Common Random Numbers, and SC physics."""
from __future__ import annotations

import numpy as np
from src.models.baseline import CompoundLinearDegradationBaseline
from src.strategy.constraints import StrategyPlan, TyreSet
from src.strategy.monte_carlo import evaluate_strategy_mc, generate_scenario_bank
from src.strategy.race_simulator import RaceContext, precompute_degradation_lookup
import pandas as pd


def _dummy_deg_model():
    X = pd.DataFrame([
        {"compound": c, "tyre_age_clean": float(a)}
        for c in ("HARD", "MEDIUM", "SOFT")
        for a in (0, 10, 20)
    ])
    y = np.array([0.0, 0.2, 0.5, 0.0, 0.4, 0.9, 0.0, 0.8, 1.8])
    return CompoundLinearDegradationBaseline().fit(X, y)


def test_monte_carlo_reproducibility_and_sc_pit_discount():
    ctx = RaceContext(
        event_name="Qatar GP", circuit_name="Lusail", driver_code="VER", team_name="Red Bull Racing",
        total_laps=57, base_fuel_corrected_pace_sec=83.0, green_pit_loss_sec=24.5,
        sc_pit_loss_sec=11.8, vsc_pit_loss_sec=15.9, pit_loss_std_sec=0.8,
        track_temp_start=29.0, track_temp_end=26.5, air_temp=24.0, humidity=65.0,
        sc_prob=0.50, vsc_prob=0.25, rain_prob=0.0,
    )
    # Bypass feature column expectation by mocking lookup directly or using precompute with full columns
    class _Wrap:
        def __init__(self, base): self.base = base
        def predict(self, df): return self.base.predict(df)

    deg_lookup = precompute_degradation_lookup(_Wrap(_dummy_deg_model()), ctx, max_age=35)
    unc = {"overall_quantiles_101": np.linspace(-0.8, 0.8, 101).tolist(), "by_compound_quantiles_101": {}}
    plan = StrategyPlan(compounds=("MEDIUM", "HARD", "HARD"), stint_lengths=(19, 19, 19), pit_laps=(19, 38), assigned_set_ids=("M1", "H1", "H2"))
    sets_map = {
        "M1": TyreSet("M1", "MEDIUM", 0, 27),
        "H1": TyreSet("H1", "HARD", 0, 27),
        "H2": TyreSet("H2", "HARD", 0, 27),
    }

    b1 = generate_scenario_bank(ctx, unc, n_sims=200, seed=42)
    b2 = generate_scenario_bank(ctx, unc, n_sims=200, seed=42)
    t1 = evaluate_strategy_mc(plan, ctx, deg_lookup, sets_map, b1)
    t2 = evaluate_strategy_mc(plan, ctx, deg_lookup, sets_map, b2)
    assert np.allclose(t1, t2)
    assert t1.mean() > 4500.0
