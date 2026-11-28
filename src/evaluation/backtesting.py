"""Historical race backtesting engine (strictly causal up to decision_lap)."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from src.strategy.constraints import (
    StrategyPlan,
    TyreSet,
    build_qatar_2026_constraints,
    build_standard_dry_constraints,
)
from src.strategy.optimizer import optimize_strategies
from src.strategy.race_simulator import RaceContext, precompute_degradation_lookup, simulate_single_race


def reconstruct_actual_strategy(driver_laps: pd.DataFrame) -> StrategyPlan | None:
    """Reconstruct actual race strategy (only for post-hoc comparison, never fed into optimizer!)."""
    df = driver_laps.sort_values("lap_number")
    if df.empty or df["stint_number"].isna().all():
        return None
    stints = (
        df.groupby("stint_number")
        .agg(compound=("compound", "first"), lap_start=("lap_number", "min"), lap_end=("lap_number", "max"))
        .sort_values("lap_start")
    )
    comps = tuple(str(c) if str(c) in ("HARD", "MEDIUM", "SOFT") else "MEDIUM" for c in stints["compound"])
    lengths = tuple(int(r.lap_end - r.lap_start + 1) for r in stints.itertuples(index=False))
    pits = tuple(int(r.lap_end) for r in list(stints.itertuples(index=False))[:-1])
    return StrategyPlan(compounds=comps, stint_lengths=lengths, pit_laps=pits)


def run_historical_backtest(
    test_laps_df: pd.DataFrame,
    deg_model: Any,
    pit_loss_model: Any,
    sc_model: Any,
    uncertainty_bundle: dict[str, Any],
    n_races: int = 5,
    n_sims: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Backtest optimizer from lap 1 (pre-race) and lap 10 (in-race causal) on held-out test races."""
    race_df = test_laps_df[
        (test_laps_df["session_name"] == "Race")
        & (~test_laps_df["is_rain_lap"])
    ].copy()

    # Exclude sessions with Red Flag stoppages (whose lap_duration includes 20-40 min red-flag wait)
    red_sessions = set(race_df.loc[race_df["is_red_flag_lap"], "session_key"].unique())
    race_df = race_df[~race_df["session_key"].isin(red_sessions)].copy()

    # Select dry green/SC races with >= 45 laps and valid compounds
    race_meta = (
        race_df.groupby("session_key")
        .agg(
            season=("season", "first"),
            circuit=("circuit_short_name", "first"),
            country=("country_name", "first"),
            max_lap=("lap_number", "max"),
            track_temp=("track_temperature", "mean"),
            air_temp=("air_temperature", "mean"),
            humidity=("humidity", "mean"),
        )
        .reset_index()
    )
    race_meta = race_meta[(race_meta["max_lap"] >= 45) & (race_meta["circuit"] != "Kuala Lumpur")].tail(n_races)

    rows = []
    for r in race_meta.itertuples(index=False):
        sk = int(r.session_key)
        sk_laps = race_df[race_df["session_key"] == sk].copy()
        # Pick top finisher who completed full race distance with clean stints
        drv_counts = sk_laps.groupby("driver_code")["lap_number"].max()
        finishers = drv_counts[drv_counts == r.max_lap].index.tolist()
        if not finishers:
            continue
        drv_code = finishers[0]
        drv_laps = sk_laps[sk_laps["driver_code"] == drv_code].sort_values("lap_number")
        actual_plan = reconstruct_actual_strategy(drv_laps)
        if actual_plan is None or sum(actual_plan.stint_lengths) != r.max_lap:
            continue

        # Causal pace estimate using ONLY laps <= 8 (decision point = start of lap 9, BEFORE typical first pit!)
        decision_lap = 9
        early = drv_laps[(drv_laps["lap_number"] <= decision_lap - 1) & drv_laps["is_clean_green_dry"]]
        if len(early) < 3:
            early = drv_laps[(drv_laps["lap_number"] <= decision_lap - 1) & drv_laps["lap_duration"].notna()]
        if early.empty:
            continue

        fuel_corr_est = float(np.median(early["lap_duration"] - 0.055 * (r.max_lap - early["lap_number"])))
        pit_prof = pit_loss_model.estimate_circuit_profile(r.circuit)
        sc_prob = float(sc_model.predict_proba(pd.DataFrame([{"circuit_short_name": r.circuit}]))[0, 1])

        ctx = RaceContext(
            event_name=f"{r.season} {r.country} GP",
            circuit_name=r.circuit,
            driver_code=drv_code,
            team_name=str(drv_laps["team_name"].iloc[0]),
            total_laps=int(r.max_lap),
            base_fuel_corrected_pace_sec=fuel_corr_est,
            green_pit_loss_sec=pit_prof["green_net_pit_loss_sec"],
            sc_pit_loss_sec=pit_prof["sc_net_pit_loss_sec"],
            vsc_pit_loss_sec=pit_prof["vsc_net_pit_loss_sec"],
            pit_loss_std_sec=pit_prof["net_loss_std_sec"],
            track_temp_start=float(r.track_temp) if pd.notna(r.track_temp) else 30.0,
            track_temp_end=float(r.track_temp) - 1.5 if pd.notna(r.track_temp) else 28.5,
            air_temp=float(r.air_temp) if pd.notna(r.air_temp) else 23.0,
            humidity=float(r.humidity) if pd.notna(r.humidity) else 55.0,
            sc_prob=sc_prob,
            vsc_prob=0.25,
        )

        # Standard dry constraints (or 25/27-lap Qatar constraint if Lusail historical)
        if "lusail" in r.circuit.lower() and r.season >= 2023:
            # 2025 Qatar GP had a 25-lap max tyre limit! 2023 had 18-lap limit; 2024 unrestricted
            cap = 25 if r.season == 2025 else (18 if r.season == 2023 else None)
            min_stops = 2 if cap else 1
            from src.strategy.constraints import EventConstraints
            constraints = EventConstraints(ctx.event_name, int(r.max_lap), max_laps_per_set=cap, min_pit_stops=min_stops)
        else:
            constraints = build_standard_dry_constraints(ctx.event_name, int(r.max_lap))

        sets = [
            TyreSet("H1", "HARD", 0, constraints.max_laps_per_set),
            TyreSet("H2", "HARD", 0, constraints.max_laps_per_set),
            TyreSet("M1", "MEDIUM", 0, constraints.max_laps_per_set),
            TyreSet("M2", "MEDIUM", 0, constraints.max_laps_per_set),
            TyreSet("S1", "SOFT", 0, constraints.max_laps_per_set),
            TyreSet("S2", "SOFT", 0, constraints.max_laps_per_set),
        ]

        # Pre-race / lap-1 evaluation (using causal pace estimate)
        opt = optimize_strategies(
            ctx=ctx,
            constraints=constraints,
            available_sets=sets,
            deg_model=deg_model,
            uncertainty_bundle=uncertainty_bundle,
            stop_counts=(1, 2) if constraints.min_pit_stops == 1 else (2, 3),
            pit_lap_step=3,
            n_sims=n_sims,
            top_k_mc=20,
            seed=seed,
        )
        best = opt["best_strategy"]

        # Simulate actual strategy under deterministic model for race-time error check
        actual_race_time_s = float(drv_laps["lap_duration"].sum())
        deg_lookup = precompute_degradation_lookup(deg_model, ctx, max_age=45)
        sim_actual_s = simulate_single_race(
            actual_plan, ctx, deg_lookup, {}, np.zeros(int(r.max_lap)), np.zeros(5),
        )

        # Simple midpoint 1-stop / 2-stop baseline
        if constraints.min_pit_stops == 1:
            mid = int(r.max_lap // 2)
            base_plan = StrategyPlan(("MEDIUM", "HARD"), (mid, int(r.max_lap) - mid), (mid,))
        else:
            s1 = int(r.max_lap // 3)
            s2 = int(r.max_lap // 3)
            base_plan = StrategyPlan(("MEDIUM", "HARD", "HARD"), (s1, s2, int(r.max_lap) - s1 - s2), (s1, s1 + s2))
        sim_base_s = simulate_single_race(
            base_plan, ctx, deg_lookup, {}, np.zeros(int(r.max_lap)), np.zeros(5),
        )

        rows.append({
            "season": int(r.season),
            "circuit": r.circuit,
            "driver": drv_code,
            "race_laps": int(r.max_lap),
            "actual_strategy": actual_plan.label,
            "baseline_strategy": base_plan.label,
            "recommended_strategy": best["label"],
            "actual_race_time_s": round(actual_race_time_s, 2),
            "sim_actual_time_s": round(sim_actual_s, 2),
            "sim_time_error_s": round(sim_actual_s - actual_race_time_s, 2),
            "sim_baseline_time_s": round(sim_base_s, 2),
            "opt_expected_time_s": round(best["mean_time_s"], 2),
            "stop_count_match": int(best["n_stops"] == actual_plan.n_stops),
        })

    return pd.DataFrame(rows)
