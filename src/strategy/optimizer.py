"""Constrained race-strategy optimizer comparing search methods and risk-aware objectives."""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd

from src.strategy.constraints import EventConstraints, StrategyPlan, TyreSet
from src.strategy.monte_carlo import (
    MonteCarloScenarioBank,
    evaluate_strategy_mc,
    generate_scenario_bank,
)
from src.strategy.race_simulator import RaceContext, precompute_degradation_lookup
from src.strategy.strategy_generator import generate_feasible_strategies


def _fast_deterministic_screen(
    strategies: list[StrategyPlan],
    ctx: RaceContext,
    deg_lookup: dict[str, np.ndarray],
    available_sets_map: dict[str, TyreSet],
    start_lap: int = 1,
) -> list[tuple[StrategyPlan, float]]:
    """Fast deterministic ranking across all feasible strategies to shortlist top candidates for full MC."""
    zeros_lap = np.zeros(ctx.total_laps, dtype=bool)
    zeros_noise = np.zeros(ctx.total_laps, dtype=float)
    zeros_pit = np.zeros(5, dtype=float)
    from src.strategy.race_simulator import simulate_single_race
    scored = []
    for s in strategies:
        # Traffic heuristic: 3-stop adds slightly more traffic exposure after extra stop
        traffic = max(0, s.n_stops - 1) * 0.25
        t = simulate_single_race(
            s, ctx, deg_lookup, available_sets_map,
            zeros_noise, zeros_pit, zeros_lap, zeros_lap, zeros_lap,
            start_lap=start_lap, traffic_penalty_sec=traffic,
        )
        scored.append((s, t))
    scored.sort(key=lambda x: x[1])
    return scored


def optimize_strategies(
    ctx: RaceContext,
    constraints: EventConstraints,
    available_sets: list[TyreSet],
    deg_model: Any,
    uncertainty_bundle: dict[str, Any],
    stop_counts: tuple[int, ...] = (2, 3),
    pit_lap_step: int = 2,
    n_sims: int = 1000,
    top_k_mc: int = 35,
    risk_lambda: float = 0.25,
    seed: int = 42,
    start_lap: int = 1,
    current_stint_compound: str | None = None,
    current_stint_prior_laps: int = 0,
    already_completed_stops: int = 0,
    already_used_compounds: set[str] | None = None,
) -> dict[str, Any]:
    """Generate, validate, screen, and Monte-Carlo rank feasible race strategies."""
    t0 = time.perf_counter()
    feasible = generate_feasible_strategies(
        constraints=constraints,
        available_sets=available_sets,
        stop_counts=stop_counts,
        pit_lap_step=pit_lap_step,
        start_lap=start_lap,
        current_stint_compound=current_stint_compound,
        current_stint_prior_laps=current_stint_prior_laps,
        already_completed_stops=already_completed_stops,
        already_used_compounds=already_used_compounds,
    )
    if not feasible:
        raise ValueError(f"Zero feasible strategies found under constraints for {ctx.event_name}")

    sets_map = {s.set_id: s for s in available_sets}
    if current_stint_compound is not None:
        sets_map["CURRENT_MOUNTED"] = TyreSet(
            set_id="CURRENT_MOUNTED",
            compound=current_stint_compound,
            prior_mileage_laps=current_stint_prior_laps,
            max_permitted_laps=constraints.max_laps_per_set,
        )

    deg_lookup = precompute_degradation_lookup(deg_model, ctx, max_age=40)
    screened = _fast_deterministic_screen(feasible, ctx, deg_lookup, sets_map, start_lap=start_lap)

    # Ensure diversity across stop counts and compound sequences in MC shortlist
    shortlist: list[StrategyPlan] = []
    seen_families: dict[tuple[int, tuple[str, ...]], int] = {}
    for plan, _ in screened:
        fam = (plan.n_stops, plan.compounds)
        cnt = seen_families.get(fam, 0)
        if cnt < 4 or len(shortlist) < min(15, top_k_mc):
            shortlist.append(plan)
            seen_families[fam] = cnt + 1
        if len(shortlist) >= top_k_mc:
            break

    bank = generate_scenario_bank(ctx, uncertainty_bundle, n_sims=n_sims, seed=seed, start_lap=start_lap)
    sim_matrix = np.vstack([
        evaluate_strategy_mc(
            s, ctx, deg_lookup, sets_map, bank, start_lap=start_lap,
            traffic_penalty_sec=max(0, s.n_stops - 1) * 0.25,
        )
        for s in shortlist
    ])  # shape (K, n_sims)

    best_idx = int(np.argmin(sim_matrix.mean(axis=1)))
    best_times = sim_matrix[best_idx]
    second_idx = int(np.argsort(sim_matrix.mean(axis=1))[1]) if len(shortlist) > 1 else best_idx
    second_times = sim_matrix[second_idx]

    rows = []
    for idx, s in enumerate(shortlist):
        arr = sim_matrix[idx]
        mean_t = float(np.mean(arr))
        std_t = float(np.std(arr))
        p05 = float(np.quantile(arr, 0.05))
        p50 = float(np.quantile(arr, 0.50))
        p90 = float(np.quantile(arr, 0.90))
        p95 = float(np.quantile(arr, 0.95))
        worst = float(np.max(arr))
        risk_adj = mean_t + risk_lambda * std_t
        comp_ref = second_times if idx == best_idx else best_times
        win_prob_vs_ref = float(np.mean(arr < comp_ref))
        rows.append({
            "rank": 0,
            "label": s.label,
            "n_stops": s.n_stops,
            "compounds": " -> ".join(s.compounds),
            "pit_laps": str(list(s.pit_laps)),
            "stint_lengths": str(list(s.stint_lengths)),
            "assigned_sets": str(list(s.assigned_set_ids)),
            "mean_time_s": mean_t,
            "median_time_s": p50,
            "std_time_s": std_t,
            "p05_time_s": p05,
            "p90_time_s": p90,
            "p95_time_s": p95,
            "worst_case_s": worst,
            "risk_adjusted_s": risk_adj,
            "win_prob_vs_best_alt": win_prob_vs_ref,
            "plan_obj": s,
        })

    res_df = pd.DataFrame(rows).sort_values("mean_time_s").reset_index(drop=True)
    res_df["rank"] = np.arange(1, len(res_df) + 1)
    best_mean = float(res_df.loc[0, "mean_time_s"])
    res_df["delta_to_best_s"] = res_df["mean_time_s"] - best_mean

    # Pick conservative (min p90) and aggressive (min p05)
    conservative_row = res_df.sort_values("p90_time_s").iloc[0]
    aggressive_row = res_df.sort_values("p05_time_s").iloc[0]

    # Scenario sensitivity for top 3 strategies across forced SC scenarios
    top3 = shortlist_top = [r["plan_obj"] for _, r in res_df.head(3).iterrows()]
    sc_rows = []
    for scen in ("NONE", "EARLY_SC", "MID_SC", "LATE_SC", "VSC"):
        sbank = generate_scenario_bank(ctx, uncertainty_bundle, n_sims=max(250, n_sims // 4), seed=seed + 99, start_lap=start_lap, forced_scenario=scen)
        for s in shortlist_top:
            times = evaluate_strategy_mc(s, ctx, deg_lookup, sets_map, sbank, start_lap=start_lap)
            sc_rows.append({
                "scenario": scen,
                "strategy": s.label,
                "mean_time_s": float(np.mean(times)),
                "p90_time_s": float(np.quantile(times, 0.90)),
            })
    sc_df = pd.DataFrame(sc_rows)

    return {
        "n_feasible_generated": len(feasible),
        "n_mc_evaluated": len(shortlist),
        "n_sims": n_sims,
        "runtime_sec": time.perf_counter() - t0,
        "rankings": res_df.drop(columns=["plan_obj"]),
        "best_strategy": res_df.iloc[0].to_dict(),
        "second_best_strategy": res_df.iloc[1].to_dict() if len(res_df) > 1 else res_df.iloc[0].to_dict(),
        "conservative_strategy": conservative_row.to_dict(),
        "aggressive_strategy": aggressive_row.to_dict(),
        "sim_matrix": sim_matrix,
        "shortlist_labels": [s.label for s in shortlist],
        "scenario_sensitivity": sc_df,
        "deg_lookup": deg_lookup,
    }
