"""Unit tests for Qatar 2026 27-lap cumulative limit, mandatory two-stop, and physical tyre accounting."""
from __future__ import annotations

from src.strategy.constraints import (
    EventConstraints,
    StrategyPlan,
    TyreSet,
    build_qatar_2026_constraints,
    validate_strategy,
)
from src.utils.config import load_yaml


def _qatar_sets(used_medium_laps: int = 8) -> list[TyreSet]:
    return [
        TyreSet("H1", "HARD", prior_mileage_laps=0, max_permitted_laps=27),
        TyreSet("H2", "HARD", prior_mileage_laps=0, max_permitted_laps=27),
        TyreSet("M1", "MEDIUM", prior_mileage_laps=used_medium_laps, max_permitted_laps=27),
        TyreSet("M2", "MEDIUM", prior_mileage_laps=0, max_permitted_laps=27),
        TyreSet("S1", "SOFT", prior_mileage_laps=3, max_permitted_laps=27),
    ]


def test_qatar_2026_rejects_illegal_one_stop():
    cfg = load_yaml("D:/F1-Pit-Strategy-Optimizer/configs/qatar_2026.yaml")
    constraints = build_qatar_2026_constraints(cfg)
    assert constraints.race_distance_laps == 57
    assert constraints.max_laps_per_set == 27
    assert constraints.min_pit_stops == 2

    illegal_one_stop = StrategyPlan(compounds=("MEDIUM", "HARD"), stint_lengths=(28, 29), pit_laps=(28,))
    res = validate_strategy(illegal_one_stop, constraints, available_sets=_qatar_sets())
    assert res.is_valid is False
    assert any("mandatory minimum 2" in v for v in res.violations)


def test_qatar_2026_prior_practice_mileage_restricts_stint_length():
    cfg = load_yaml("D:/F1-Pit-Strategy-Optimizer/configs/qatar_2026.yaml")
    constraints = build_qatar_2026_constraints(cfg)
    # Only 1 medium set with 8 prior laps -> max remaining is 19!
    sets = [
        TyreSet("H1", "HARD", prior_mileage_laps=0, max_permitted_laps=27),
        TyreSet("H2", "HARD", prior_mileage_laps=0, max_permitted_laps=27),
        TyreSet("M1", "MEDIUM", prior_mileage_laps=8, max_permitted_laps=27),
    ]
    # Trying to run 21 laps on M1 violates 8 + 21 = 29 > 27!
    bad_plan = StrategyPlan(compounds=("MEDIUM", "HARD", "HARD"), stint_lengths=(21, 18, 18), pit_laps=(21, 39))
    res_bad = validate_strategy(bad_plan, constraints, available_sets=sets)
    assert res_bad.is_valid is False

    # Running 17 laps on M1 (8 + 17 = 25 <= 27) and 20 + 20 on H1, H2 is valid!
    good_plan = StrategyPlan(compounds=("MEDIUM", "HARD", "HARD"), stint_lengths=(17, 20, 20), pit_laps=(17, 37))
    res_good = validate_strategy(good_plan, constraints, available_sets=sets)
    assert res_good.is_valid is True


def test_single_compound_dry_strategy_rejected_and_distance_checked():
    constraints = EventConstraints("Test GP", race_distance_laps=57, max_laps_per_set=27, min_pit_stops=2)
    single_comp = StrategyPlan(compounds=("HARD", "HARD", "HARD"), stint_lengths=(19, 19, 19), pit_laps=(19, 38))
    res = validate_strategy(single_comp, constraints)
    assert res.is_valid is False
    assert any("distinct dry compounds" in v.lower() for v in res.violations)

    wrong_dist = StrategyPlan(compounds=("MEDIUM", "HARD", "HARD"), stint_lengths=(18, 18, 18), pit_laps=(18, 36))
    res2 = validate_strategy(wrong_dist, constraints)
    assert res2.is_valid is False
