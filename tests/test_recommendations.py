"""Unit tests for recommendation formatting and API-failure graceful handling."""
from __future__ import annotations

from pathlib import Path
from src.data.cache_manager import CacheManager
from src.data.openf1_loader import OpenF1Client
from src.strategy.race_simulator import RaceContext
from src.strategy.recommendations import format_recommendation_summary


def test_recommendation_formatting_and_missing_api_graceful_fallback(tmp_path: Path):
    dummy_opt = {
        "n_sims": 1000,
        "best_strategy": {
            "label": "2-stop (M -> H -> H) @ L[18,38]",
            "n_stops": 2,
            "compounds": "MEDIUM -> HARD -> HARD",
            "pit_laps": "[18, 38]",
            "stint_lengths": "[18, 20, 19]",
            "assigned_sets": "['M1', 'H1', 'H2']",
            "mean_time_s": 5100.0,
            "std_time_s": 14.0,
            "p90_time_s": 5118.0,
            "p05_time_s": 5078.0,
            "win_prob_vs_best_alt": 0.64,
        },
        "second_best_strategy": {"label": "2-stop (H -> M -> H) @ L[20,39]", "mean_time_s": 5104.2},
        "conservative_strategy": {"label": "2-stop (M -> H -> H) @ L[18,38]", "p90_time_s": 5118.0},
        "aggressive_strategy": {"label": "3-stop (S -> M -> M -> H) @ L[12,27,42]", "p05_time_s": 5075.0},
    }
    ctx = RaceContext(
        event_name="2026 Qatar Grand Prix", circuit_name="Lusail", driver_code="VER", team_name="Red Bull Racing",
        total_laps=57, base_fuel_corrected_pace_sec=83.0, green_pit_loss_sec=24.5,
        sc_pit_loss_sec=11.8, vsc_pit_loss_sec=15.9, pit_loss_std_sec=0.8,
        track_temp_start=29.0, track_temp_end=26.5, air_temp=24.0, humidity=65.0,
        sc_prob=0.5, vsc_prob=0.25,
    )
    rec = format_recommendation_summary(dummy_opt, ctx, confirmed_facts=["57 laps"], unknowns=["Exact new/used allocation"])
    assert rec["expected_advantage_sec"] == 4.2
    assert "VER" in rec["formatted_text"]

    # Verify OpenF1Client handles unreachable local port cleanly without crashing
    cache = CacheManager(tmp_path / "cache", tmp_path / "meta")
    client = OpenF1Client("http://127.0.0.1:59999", cache, timeout_seconds=1, max_retries=1, rate_limit_delay=0.0)
    rows, status = client.fetch_endpoint("laps", {"session_key": 1}, "test/laps.json")
    assert rows == []
    assert status == "error"
