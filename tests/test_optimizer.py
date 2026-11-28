"""Unit tests for constrained strategy optimizer."""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.models.baseline import CompoundLinearDegradationBaseline
from src.strategy.constraints import TyreSet, build_qatar_2026_constraints, validate_strategy
from src.strategy.optimizer import optimize_strategies
from src.strategy.race_simulator import RaceContext
from src.utils.config import load_yaml


def test_optimizer_never_outputs_illegal_qatar_strategy():
    cfg = load_yaml("D:/F1-Pit-Strategy-Optimizer/configs/qatar_2026.yaml")
    constraints = build_qatar_2026_constraints(cfg)
    sets = [
        TyreSet("H1", "HARD", 0, 27),
        TyreSet("H2", "HARD", 0, 27),
        TyreSet("M1", "MEDIUM", 0, 27),
        TyreSet("M2", "MEDIUM", 0, 27),
        TyreSet("S1", "SOFT", 3, 27),
        TyreSet("S2", "SOFT", 3, 27),
    ]
    X = pd.DataFrame([{"compound": c, "tyre_age_clean": float(a)} for c in ("HARD", "MEDIUM", "SOFT") for a in (0, 10, 20)])
    y = np.array([0.0, 0.2, 0.5, 0.0, 0.4, 0.9, 0.0, 0.8, 1.8])
    deg = CompoundLinearDegradationBaseline().fit(X, y)
    ctx = RaceContext(
        event_name="2026 Qatar Grand Prix", circuit_name="Lusail", driver_code="NOR", team_name="McLaren",
        total_laps=57, base_fuel_corrected_pace_sec=83.2, green_pit_loss_sec=24.5,
        sc_pit_loss_sec=11.8, vsc_pit_loss_sec=15.9, pit_loss_std_sec=0.8,
        track_temp_start=29.0, track_temp_end=26.5, air_temp=24.0, humidity=65.0,
        sc_prob=0.50, vsc_prob=0.25,
    )
    unc = {"overall_quantiles_101": np.linspace(-0.7, 0.7, 101).tolist(), "by_compound_quantiles_101": {}}
    res = optimize_strategies(ctx, constraints, sets, deg, unc, stop_counts=(1, 2, 3), pit_lap_step=3, n_sims=100, top_k_mc=12, seed=42)
    assert res["rankings"]["n_stops"].min() >= 2
    assert res["best_strategy"]["n_stops"] >= 2
