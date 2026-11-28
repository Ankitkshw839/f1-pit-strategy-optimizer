"""CLI entry point for Race-Day Live/Delayed Execution Mode (causal replay or live OpenF1)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cache_manager import CacheManager
from src.data.openf1_loader import OpenF1Client
from src.models.model_registry import ModelRegistry
from src.strategy.constraints import TyreSet, build_qatar_2026_constraints
from src.strategy.race_day import OpenF1RaceDayProvider, RaceDaySnapshot, evaluate_race_day_decision
from src.strategy.race_simulator import RaceContext
from src.utils.config import load_all_configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Race-Day Mode decision update")
    parser.add_argument("--session-key", type=int, default=11428, help="OpenF1 session key (default 11428 = 2026 Qatar Race)")
    parser.add_argument("--driver-number", type=int, default=1, help="Car racing number")
    parser.add_argument("--replay-lap", type=int, default=14, help="Simulated causal cutoff lap when race not yet live")
    args = parser.parse_args()

    cfgs = load_all_configs()
    proj = cfgs["project"]
    q_cfg = cfgs["qatar_2026"]

    cache = CacheManager(Path(proj["paths"]["raw_data"]) / "api_cache", Path(proj["paths"]["metadata"]))
    of1 = OpenF1Client(cfgs["data_sources"]["openf1"]["base_url"], cache)
    provider = OpenF1RaceDayProvider(of1)
    snap = provider.fetch_race_snapshot(args.session_key, args.driver_number, max_lap=args.replay_lap)

    if snap.error_message:
        print(f"[{snap.freshness_mode}] {snap.error_message} -> Running simulated Lap {args.replay_lap} Qatar GP decision point.")
        snap = RaceDaySnapshot(
            source_name="Simulated Causal Replay (Pre-Race Qatar 2026)",
            freshness_mode="SIMULATED_REPLAY",
            data_age_seconds=None,
            current_lap=args.replay_lap,
            driver_code="VER",
            team_name="Red Bull Racing",
            current_compound="MEDIUM",
            current_tyre_age=args.replay_lap,
            completed_stops=0,
            used_compounds={"MEDIUM"},
            recent_green_laps=[85.2, 85.4, 85.5],
            track_status="GREEN",
            track_temp=28.5,
            air_temp=24.0,
        )

    registry = ModelRegistry(proj["paths"]["artifacts_models"])
    deg_model, _ = registry.load_model("degradation_winner")
    pit_model, _ = registry.load_model("pit_loss_winner")
    sc_model, _ = registry.load_model("safety_car_winner")
    unc_bundle, _ = registry.load_model("uncertainty_bundle")

    pit_prof = pit_model.estimate_circuit_profile("Lusail")
    sc_prob = float(sc_model.predict_proba(pd.DataFrame([{"circuit_short_name": "Lusail"}]))[0, 1])

    ctx = RaceContext(
        event_name="2026 Qatar Grand Prix", circuit_name="Lusail",
        driver_code=snap.driver_code, team_name=snap.team_name, total_laps=57,
        base_fuel_corrected_pace_sec=83.2,
        green_pit_loss_sec=pit_prof["green_net_pit_loss_sec"],
        sc_pit_loss_sec=pit_prof["sc_net_pit_loss_sec"],
        vsc_pit_loss_sec=pit_prof["vsc_net_pit_loss_sec"],
        pit_loss_std_sec=pit_prof["net_loss_std_sec"],
        track_temp_start=snap.track_temp, track_temp_end=snap.track_temp - 2.0,
        air_temp=snap.air_temp, humidity=65.0, sc_prob=sc_prob, vsc_prob=0.25,
    )
    constraints = build_qatar_2026_constraints(q_cfg)
    remaining_sets = [
        TyreSet("H1", "HARD", 0, 27),
        TyreSet("H2", "HARD", 5, 27),
        TyreSet("M2", "MEDIUM", 0, 27),
        TyreSet("S1", "SOFT", 4, 27),
    ]
    decision = evaluate_race_day_decision(snap, ctx, constraints, remaining_sets, deg_model, unc_bundle, n_sims=1000)
    print(f"\n=== RACE-DAY DECISION UPDATE (Lap {snap.current_lap}, Mode={decision['freshness_mode']}) ===")
    for k, v in decision.items():
        if k != "rankings":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
