"""Structured human-readable and machine-readable race strategy recommendations."""
from __future__ import annotations

from typing import Any
from src.strategy.race_simulator import RaceContext


def format_recommendation_summary(
    opt_result: dict[str, Any],
    ctx: RaceContext,
    confirmed_facts: list[str] | None = None,
    assumptions: list[str] | None = None,
    unknowns: list[str] | None = None,
) -> dict[str, Any]:
    """Generate the structured engineering strategy recommendation report."""
    best = opt_result["best_strategy"]
    second = opt_result["second_best_strategy"]
    cons = opt_result["conservative_strategy"]
    aggr = opt_result["aggressive_strategy"]

    exp_mins = best["mean_time_s"] / 60.0
    adv_s = max(0.0, second["mean_time_s"] - best["mean_time_s"])
    win_pct = 100.0 * best["win_prob_vs_best_alt"]

    pit_str = best["pit_laps"].strip("[]")
    headline = (
        f"Recommended strategy for {ctx.driver_code} ({ctx.event_name}): "
        f"{best['n_stops']}-stop ({best['compounds']}) pitting on lap(s) {pit_str}."
    )
    reasons = [
        f"Predicted tyre degradation across {best['stint_lengths']} stint laps under {ctx.track_temp_start:.1f}->{ctx.track_temp_end:.1f} degC track temperature.",
        f"Estimated net pit-lane loss: {ctx.green_pit_loss_sec:.2f}s (green), {ctx.vsc_pit_loss_sec:.2f}s (VSC), {ctx.sc_pit_loss_sec:.2f}s (SC).",
        f"Tyre-set allocation and cumulative mileage constraints satisfied with assigned sets {best['assigned_sets']}.",
        f"Calibrated Safety Car ({100.0 * ctx.sc_prob:.1f}%) & VSC ({100.0 * ctx.vsc_prob:.1f}%) scenario weighting across {opt_result['n_sims']:,} Monte Carlo races.",
    ]

    text_block = "\n".join([
        headline,
        "",
        f"Expected total race time: {exp_mins:.2f} minutes ({best['mean_time_s']:.2f}s ± {best['std_time_s']:.2f}s).",
        f"Expected advantage over second-best strategy ({second['label']}): {adv_s:.2f} seconds.",
        f"Probability of outperforming second-best strategy: {win_pct:.1f}%.",
        "",
        "Main reasons:",
        *[f"- {r}" for r in reasons],
        "",
        f"Conservative (min P90) alternative: {cons['label']} (P90={cons['p90_time_s'] / 60.0:.2f} min).",
        f"Aggressive (min P05) alternative: {aggr['label']} (P05={aggr['p05_time_s'] / 60.0:.2f} min).",
    ])

    return {
        "driver": ctx.driver_code,
        "event": ctx.event_name,
        "headline": headline,
        "expected_race_time_min": round(exp_mins, 3),
        "expected_advantage_sec": round(adv_s, 3),
        "win_probability_pct": round(win_pct, 2),
        "best": best,
        "second_best": second,
        "conservative": cons,
        "aggressive": aggr,
        "reasons": reasons,
        "confirmed_information": confirmed_facts or [],
        "assumptions": assumptions or [],
        "unknown_information": unknowns or [],
        "formatted_text": text_block,
    }
