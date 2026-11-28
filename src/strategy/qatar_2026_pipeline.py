"""2026 Qatar Grand Prix pre-race analysis pipeline with strict separation of facts, estimates, and unknowns."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.data.cache_manager import CacheManager
from src.data.openf1_loader import OpenF1Client
from src.data.qatar_loader import Qatar2026Loader
from src.models.model_registry import ModelRegistry
from src.strategy.constraints import TyreSet, build_qatar_2026_constraints
from src.strategy.optimizer import optimize_strategies
from src.strategy.race_simulator import RaceContext
from src.strategy.recommendations import format_recommendation_summary
from src.utils.config import load_all_configs
from src.utils.logging import get_logger

logger = get_logger("qatar_2026_pipeline")


def _extract_qatar_weekend_telemetry(qatar_loader: Qatar2026Loader) -> dict[str, Any]:
    """Summarize confirmed FP1/FP2/FP3/Qualifying laps, compounds, and weather from available Qatar 2026 sessions."""
    avail_report = qatar_loader.ingest_available_sessions(recheck_missing=False)
    all_laps = []
    all_stints = []
    all_weather = []
    drivers_df = pd.DataFrame()

    for label in ("FP1", "FP2", "FP3", "Qualifying"):
        info = avail_report["sessions"].get(label, {})
        if info.get("status") != "available":
            continue
        frames = qatar_loader.load_session_frames(label)
        if not frames["laps"].empty:
            l_df = frames["laps"].copy()
            l_df["session_label"] = label
            all_laps.append(l_df)
        if not frames["stints"].empty:
            s_df = frames["stints"].copy()
            s_df["session_label"] = label
            all_stints.append(s_df)
        if not frames["weather"].empty:
            w_df = frames["weather"].copy()
            w_df["session_label"] = label
            all_weather.append(w_df)
        if not frames["drivers"].empty and drivers_df.empty:
            drivers_df = frames["drivers"].copy()

    laps_df = pd.concat(all_laps, ignore_index=True) if all_laps else pd.DataFrame()
    stints_df = pd.concat(all_stints, ignore_index=True) if all_stints else pd.DataFrame()
    weather_df = pd.concat(all_weather, ignore_index=True) if all_weather else pd.DataFrame()

    return {
        "availability": avail_report,
        "drivers": drivers_df,
        "laps": laps_df,
        "stints": stints_df,
        "weather": weather_df,
    }


def build_tyre_availability_scenarios(max_laps: int = 27) -> dict[str, list[TyreSet]]:
    """Construct explicit tyre-set scenarios because exact set serial numbers are not in public OpenF1 stints."""
    return {
        "Scenario_A_Optimal_Preservation": [
            TyreSet("H1", "HARD", 0, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("H2", "HARD", 0, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M1", "MEDIUM", 0, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M2", "MEDIUM", 0, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S1", "SOFT", 3, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S2", "SOFT", 4, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
        ],
        "Scenario_B_Realistic_Practice_Mileage": [
            TyreSet("H1", "HARD", 0, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("H2", "HARD", 5, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M1", "MEDIUM", 8, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M2", "MEDIUM", 0, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S1", "SOFT", 4, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S2", "SOFT", 6, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
        ],
        "Scenario_C_Heavy_Used_Allocation": [
            TyreSet("H1", "HARD", 6, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("H2", "HARD", 4, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M1", "MEDIUM", 9, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M2", "MEDIUM", 7, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S1", "SOFT", 6, max_laps, mileage_source="SCENARIO_ASSUMPTION"),
        ],
    }


def run_qatar_2026_analysis(n_sims: int = 10000, max_drivers: int = 10) -> dict[str, Any]:
    """Execute full 2026 Qatar GP pre-race optimization across top drivers and tyre scenarios."""
    cfgs = load_all_configs()
    q_cfg = cfgs["qatar_2026"]
    proj_cfg = cfgs["project"]
    sim_cfg = cfgs["simulation"]

    raw_dir = Path(proj_cfg["paths"]["raw_data"])
    proc_dir = Path(proj_cfg["paths"]["processed_data"])
    meta_dir = Path(proj_cfg["paths"]["metadata"])
    models_dir = Path(proj_cfg["paths"]["artifacts_models"])
    reports_dir = Path(proj_cfg["paths"]["artifacts_reports"])
    metrics_dir = Path(proj_cfg["paths"]["artifacts_metrics"])

    cache = CacheManager(raw_dir / "api_cache", meta_dir)
    of1 = OpenF1Client(cfgs["data_sources"]["openf1"]["base_url"], cache)
    qloader = Qatar2026Loader(of1, cache, q_cfg)
    weekend = _extract_qatar_weekend_telemetry(qloader)

    registry = ModelRegistry(models_dir)
    deg_model, deg_meta = registry.load_model("degradation_winner")
    pit_model, _ = registry.load_model("pit_loss_winner")
    sc_model, _ = registry.load_model("safety_car_winner")
    unc_bundle, _ = registry.load_model("uncertainty_bundle")

    # Estimate Lusail pit loss and SC probability from historical Lusail + global model
    pit_prof = pit_model.estimate_circuit_profile(
        "Lusail",
        sc_discount=sim_cfg["simulation"]["safety_car_pit_discount_ratio"],
        vsc_discount=sim_cfg["simulation"]["vsc_pit_discount_ratio"],
    )
    sc_prob = float(sc_model.predict_proba(pd.DataFrame([{"circuit_short_name": "Lusail"}]))[0, 1])

    # Load 2026 historical season pace to calibrate driver relative base pace
    laps_clean = pd.read_parquet(proc_dir / "laps_cleaned.parquet")
    laps_2026 = laps_clean[(laps_clean["season"] == 2026) & (laps_clean["session_name"] == "Race") & laps_clean["is_clean_green_dry"]]

    # Observed Qatar 2026 FP1/FP2 weather & driver pace
    w_df = weekend["weather"]
    fp2_w = w_df[w_df["session_label"] == "FP2"] if not w_df.empty and "session_label" in w_df.columns else w_df
    obs_track_t = float(fp2_w["track_temperature"].mean()) if not fp2_w.empty else q_cfg["weather_prior"]["track_temp_c_start_mean"]
    obs_air_t = float(fp2_w["air_temperature"].mean()) if not fp2_w.empty else q_cfg["weather_prior"]["air_temp_c_mean"]
    obs_hum = float(fp2_w["humidity"].mean()) if not fp2_w.empty else q_cfg["weather_prior"]["humidity_pct_mean"]

    # Historical Lusail 2025 median fuel-corrected race pace anchor + 2026 FP2 representative long-run anchor
    lusail_hist = laps_clean[
        (laps_clean["circuit_short_name"] == "Lusail")
        & (laps_clean["session_name"] == "Race")
        & laps_clean["is_clean_green_dry"]
    ]
    lusail_anchor = float(lusail_hist["lap_duration"].median()) - 2.0 if not lusail_hist.empty else 84.5

    q_laps = weekend["laps"]
    q_stints = weekend["stints"]
    drv_tbl = weekend["drivers"].drop_duplicates("driver_number") if not weekend["drivers"].empty else pd.DataFrame()

    # Compute 2026 season relative race pace per driver across completed 2026 races (unbiased by FP run plans)
    season_rel_pace: dict[str, float] = {}
    if not laps_2026.empty:
        sess_med = laps_2026.groupby("session_key")["lap_duration"].transform("median")
        l26 = laps_2026.assign(_delta=laps_2026["lap_duration"] - sess_med)
        season_rel_pace = l26.groupby("driver_code")["_delta"].median().to_dict()

    # Compute confirmed FP1+FP2 tyre mileage per (driver_number, compound)
    fp_compound_laps: dict[tuple[int, str], int] = {}
    if not q_stints.empty:
        qs = q_stints.dropna(subset=["lap_start", "lap_end"]).copy()
        qs["laps_run"] = (qs["lap_end"] - qs["lap_start"] + 1).clip(lower=0).astype(int)
        for (dn, comp), val in qs.groupby(["driver_number", "compound"])["laps_run"].sum().items():
            fp_compound_laps[(int(dn), str(comp))] = int(val)

    if not q_laps.empty and not drv_tbl.empty:
        clean_q = q_laps[q_laps["lap_duration"].notna() & (q_laps["lap_duration"] > 75.0) & (q_laps["lap_duration"] < 105.0)]
        drv_pace = (
            clean_q.groupby("driver_number")["lap_duration"]
            .min()
            .reset_index()
            .merge(drv_tbl[["driver_number", "name_acronym", "team_name", "full_name"]], on="driver_number", how="left")
        )
        med_fp_best = float(drv_pace["lap_duration"].median())
        drv_pace["fp_delta"] = drv_pace["lap_duration"] - med_fp_best
        drv_pace["season_delta"] = drv_pace["name_acronym"].map(season_rel_pace).fillna(drv_pace["fp_delta"])
        # Blend 60% 2026 race pace + 40% Qatar FP1/FP2 best pace
        drv_pace["rel_pace_offset_s"] = (0.60 * drv_pace["season_delta"] + 0.40 * drv_pace["fp_delta"]).clip(-1.2, 2.2)
        drv_pace = drv_pace.sort_values("rel_pace_offset_s")
    else:
        drv_pace = pd.DataFrame([
            {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing", "rel_pace_offset_s": -0.25},
            {"driver_number": 4, "name_acronym": "NOR", "team_name": "McLaren", "rel_pace_offset_s": -0.30},
            {"driver_number": 81, "name_acronym": "PIA", "team_name": "McLaren", "rel_pace_offset_s": -0.20},
            {"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari", "rel_pace_offset_s": -0.15},
            {"driver_number": 63, "name_acronym": "RUS", "team_name": "Mercedes", "rel_pace_offset_s": -0.10},
        ])

    constraints = build_qatar_2026_constraints(q_cfg)
    scenarios = build_tyre_availability_scenarios(constraints.max_laps_per_set or 27)
    available_sessions = [k for k, v in weekend["availability"]["sessions"].items() if v.get("status") == "available"]
    pending_sessions = [k for k, v in weekend["availability"]["sessions"].items() if v.get("status") != "available"]

    confirmed_facts = [
        f"Event: 2026 Qatar Grand Prix, Lusail International Circuit, 57 laps (2026-11-29 16:00 UTC).",
        f"Pirelli/FIA regulation: C1 Hard, C2 Medium, C3 Soft; mandatory 27 cumulative laps maximum per tyre set across all sessions.",
        f"Mandatory minimum 2 pit stops and minimum 2 distinct dry compounds in dry conditions.",
        f"Pit lane speed limit: {q_cfg['event']['pit_lane_speed_limit_kmh']} km/h.",
        f"Ingested 2026 Qatar weekend sessions: {available_sessions}. Pending/not yet completed: {pending_sessions}.",
        f"Observed FP2 evening conditions: track={obs_track_t:.1f} degC, air={obs_air_t:.1f} degC, humidity={obs_hum:.0f}%.",
    ]
    assumptions = [
        f"Forecast dry race (rain_prob={q_cfg['weather_prior']['rain_probability']:.2f}) with track cooling {obs_track_t:.1f} -> {obs_track_t - 2.5:.1f} degC.",
        f"Pit-loss baseline from historical Lusail races: green={pit_prof['green_net_pit_loss_sec']:.2f}s, VSC={pit_prof['vsc_net_pit_loss_sec']:.2f}s, SC={pit_prof['sc_net_pit_loss_sec']:.2f}s.",
        "Individual physical tyre-set serial histories are represented across 3 explicit availability scenarios (A, B, C).",
    ]
    unknowns = [
        "FP3 and Qualifying results/stints (scheduled later on 2026-11-28 UTC).",
        "Exact team-by-team new vs scrubbed tyre-set allocation remaining before race start.",
        "2026-regulation Lusail specific race-stint thermal degradation (only 2026 FP1/FP2 and non-Lusail 2026 races observed so far).",
    ]

    selected_drivers = drv_pace.head(max_drivers)
    driver_summaries = []
    scenario_rows = []

    for drv_row in selected_drivers.itertuples(index=False):
        dcode = str(drv_row.name_acronym)
        tname = str(drv_row.team_name)
        base_pace = lusail_anchor + float(drv_row.rel_pace_offset_s)

        ctx = RaceContext(
            event_name="2026 Qatar Grand Prix",
            circuit_name="Lusail",
            driver_code=dcode,
            team_name=tname,
            total_laps=57,
            base_fuel_corrected_pace_sec=base_pace,
            green_pit_loss_sec=pit_prof["green_net_pit_loss_sec"],
            sc_pit_loss_sec=pit_prof["sc_net_pit_loss_sec"],
            vsc_pit_loss_sec=pit_prof["vsc_net_pit_loss_sec"],
            pit_loss_std_sec=pit_prof["net_loss_std_sec"],
            track_temp_start=obs_track_t,
            track_temp_end=obs_track_t - 2.5,
            air_temp=obs_air_t,
            humidity=obs_hum,
            sc_prob=sc_prob,
            vsc_prob=0.25,
            rain_prob=float(q_cfg["weather_prior"]["rain_probability"]),
            is_2026_gen=1,
        )

        # Driver-specific Scenario B integrating observed FP1+FP2 Hard/Medium usage
        dn_int = int(drv_row.driver_number)
        fp_hard_used = fp_compound_laps.get((dn_int, "HARD"), 0)
        fp_med_used = fp_compound_laps.get((dn_int, "MEDIUM"), 0)
        drv_sets_b = [
            TyreSet("H1", "HARD", 0, 27, mileage_source="CONFIRMED" if fp_hard_used == 0 else "SCENARIO_ASSUMPTION"),
            TyreSet("H2", "HARD", min(8, fp_hard_used // 2) if fp_hard_used > 0 else 0, 27, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M1", "MEDIUM", 8 if fp_med_used > 12 else 4, 27, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("M2", "MEDIUM", 0 if fp_med_used < 24 else 4, 27, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S1", "SOFT", 4, 27, mileage_source="SCENARIO_ASSUMPTION"),
            TyreSet("S2", "SOFT", 6, 27, mileage_source="SCENARIO_ASSUMPTION"),
        ]

        # Primary Scenario B (Driver-adapted Practice Mileage)
        opt_b = optimize_strategies(
            ctx=ctx,
            constraints=constraints,
            available_sets=drv_sets_b,
            deg_model=deg_model,
            uncertainty_bundle=unc_bundle,
            stop_counts=(2, 3),
            pit_lap_step=2,
            n_sims=n_sims,
            top_k_mc=30,
            seed=42,
        )
        rec = format_recommendation_summary(opt_b, ctx, confirmed_facts, assumptions, unknowns)
        driver_summaries.append({
            "driver": dcode,
            "team": tname,
            "rel_pace_offset_s": round(float(drv_row.rel_pace_offset_s), 3),
            "recommended_strategy": rec["best"]["label"],
            "pit_laps": rec["best"]["pit_laps"],
            "compounds": rec["best"]["compounds"],
            "stint_lengths": rec["best"]["stint_lengths"],
            "expected_time_min": rec["expected_race_time_min"],
            "adv_over_2nd_s": rec["expected_advantage_sec"],
            "win_prob_pct": rec["win_probability_pct"],
            "conservative_alt": rec["conservative"]["label"],
            "aggressive_alt": rec["aggressive"]["label"],
            "full_recommendation": rec,
            "rankings_df": opt_b["rankings"],
            "scenario_sensitivity_df": opt_b["scenario_sensitivity"],
            "deg_lookup": opt_b["deg_lookup"],
            "sim_matrix": opt_b["sim_matrix"],
            "shortlist_labels": opt_b["shortlist_labels"],
        })

        # Also compare Scenarios A, B, C for the lead driver (for sensitivity table)
        if len(driver_summaries) <= 3:
            for sc_name, sc_sets in scenarios.items():
                opt_sc = optimize_strategies(
                    ctx=ctx,
                    constraints=constraints,
                    available_sets=sc_sets,
                    deg_model=deg_model,
                    uncertainty_bundle=unc_bundle,
                    stop_counts=(2, 3),
                    pit_lap_step=2,
                    n_sims=min(n_sims, 2000),
                    top_k_mc=24,
                    seed=42,
                )
                b_sc = opt_sc["best_strategy"]
                scenario_rows.append({
                    "driver": dcode,
                    "tyre_scenario": sc_name,
                    "best_strategy": b_sc["label"],
                    "expected_time_min": round(b_sc["mean_time_s"] / 60.0, 3),
                    "p90_time_min": round(b_sc["p90_time_s"] / 60.0, 3),
                    "n_feasible": opt_sc["n_feasible_generated"],
                })

    summary_df = pd.DataFrame([
        {k: v for k, v in d.items() if k not in ("full_recommendation", "rankings_df", "scenario_sensitivity_df", "deg_lookup", "sim_matrix", "shortlist_labels")}
        for d in driver_summaries
    ])
    scenario_df = pd.DataFrame(scenario_rows)
    summary_df.to_csv(metrics_dir / "qatar_2026_driver_recommendations.csv", index=False)
    scenario_df.to_csv(metrics_dir / "qatar_2026_tyre_scenarios.csv", index=False)

    # Save lead driver detailed rankings & scenario sensitivity for dashboard
    if driver_summaries:
        driver_summaries[0]["rankings_df"].to_csv(metrics_dir / "qatar_2026_lead_rankings.csv", index=False)
        driver_summaries[0]["scenario_sensitivity_df"].to_csv(metrics_dir / "qatar_2026_lead_sc_sensitivity.csv", index=False)

    _write_qatar_report(
        reports_dir / "11_qatar_2026_prerace_report.md",
        summary_df,
        scenario_df,
        driver_summaries[0] if driver_summaries else None,
        confirmed_facts,
        assumptions,
        unknowns,
        pit_prof,
        sc_prob,
        n_sims,
    )
    return {
        "summary_df": summary_df,
        "scenario_df": scenario_df,
        "driver_summaries": driver_summaries,
        "confirmed_facts": confirmed_facts,
        "assumptions": assumptions,
        "unknowns": unknowns,
        "pit_profile": pit_prof,
        "sc_prob": sc_prob,
    }


def _write_qatar_report(
    path: Path,
    summary_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    lead: dict[str, Any] | None,
    confirmed: list[str],
    assumptions: list[str],
    unknowns: list[str],
    pit_prof: dict[str, float],
    sc_prob: float,
    n_sims: int,
) -> None:
    from src.evaluation.reports import df_to_markdown
    lines = [
        "# 11. 2026 Qatar Grand Prix Pre-Race Strategy Report",
        "",
        f"- **Monte Carlo Simulations per Strategy:** {n_sims:,} (with Common Random Numbers)",
        f"- **Estimated Lusail Net Pit Loss:** Green={pit_prof['green_net_pit_loss_sec']:.2f}s | VSC={pit_prof['vsc_net_pit_loss_sec']:.2f}s | SC={pit_prof['sc_net_pit_loss_sec']:.2f}s",
        f"- **Calibrated Lusail Safety Car Probability:** {100.0 * sc_prob:.1f}%",
        "",
        "## A. Confirmed Information",
        *[f"- {x}" for x in confirmed],
        "",
        "## B. Model-Derived Estimates & C. Explicit Assumptions",
        *[f"- {x}" for x in assumptions],
        "",
        "## D. Unknown Information & Limitations",
        *[f"- {x}" for x in unknowns],
        "",
        "## Driver Strategy Recommendations (Scenario B: Realistic Practice Mileage)",
        "",
        df_to_markdown(summary_df, float_digits=3),
        "",
        "## Tyre-Set Allocation Scenario Sensitivity (Unknown Set History Mitigation)",
        "",
        df_to_markdown(scenario_df, float_digits=3),
    ]
    if lead:
        lines += [
            "",
            f"## Detailed Recommendation Example ({lead['driver']})",
            "",
            "```",
            lead["full_recommendation"]["formatted_text"],
            "```",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
