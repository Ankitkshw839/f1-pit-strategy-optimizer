"""Feasible race-strategy generator respecting tyre set availability and event regulations."""
from __future__ import annotations

import itertools
from typing import Iterable
from src.strategy.constraints import (
    EventConstraints,
    StrategyPlan,
    TyreSet,
    validate_strategy,
)


def generate_feasible_strategies(
    constraints: EventConstraints,
    available_sets: list[TyreSet],
    stop_counts: Iterable[int] = (1, 2, 3),
    pit_lap_step: int = 2,
    start_lap: int = 1,
    current_stint_compound: str | None = None,
    current_stint_prior_laps: int = 0,
    already_completed_stops: int = 0,
    already_used_compounds: set[str] | None = None,
    min_first_stint_laps: int = 5,
    min_later_stint_laps: int = 6,
) -> list[StrategyPlan]:
    """Enumerate all legal strategies (pit laps + compound sequences) validated by constraints module."""
    remaining_laps = constraints.race_distance_laps - start_lap + 1
    compounds = ["HARD", "MEDIUM", "SOFT"]
    valid_plans: list[StrategyPlan] = []
    seen_keys: set[tuple] = set()

    max_cap = constraints.max_laps_per_set or constraints.race_distance_laps

    for n_stops in stop_counts:
        if already_completed_stops + n_stops < constraints.min_pit_stops:
            continue

        n_stints = n_stops + 1
        # Generate compound sequences
        if current_stint_compound is not None:
            comp_seqs = [
                (current_stint_compound,) + rest
                for rest in itertools.product(compounds, repeat=n_stints - 1)
            ]
        else:
            comp_seqs = list(itertools.product(compounds, repeat=n_stints))

        # Generate stint-length splits using pit_lap_step grid
        if n_stops == 0:
            stint_splits = [(remaining_laps,)]
        elif n_stops == 1:
            stint_splits = [
                (s1, remaining_laps - s1)
                for s1 in range(min_first_stint_laps, min(max_cap - current_stint_prior_laps, remaining_laps - min_later_stint_laps) + 1, pit_lap_step)
            ]
        elif n_stops == 2:
            stint_splits = []
            s1_max = min(max_cap - current_stint_prior_laps, remaining_laps - 2 * min_later_stint_laps)
            for s1 in range(min_first_stint_laps, s1_max + 1, pit_lap_step):
                rem_after_1 = remaining_laps - s1
                s2_max = min(max_cap, rem_after_1 - min_later_stint_laps)
                for s2 in range(min_later_stint_laps, s2_max + 1, pit_lap_step):
                    s3 = rem_after_1 - s2
                    if min_later_stint_laps <= s3 <= max_cap:
                        stint_splits.append((s1, s2, s3))
        elif n_stops == 3:
            # Coarser step on 3-stop to keep combinatorial space clean and fast
            step3 = max(pit_lap_step, 3)
            stint_splits = []
            s1_max = min(max_cap - current_stint_prior_laps, remaining_laps - 3 * min_later_stint_laps)
            for s1 in range(min_first_stint_laps, s1_max + 1, step3):
                for s2 in range(min_later_stint_laps, min(max_cap, remaining_laps - s1 - 2 * min_later_stint_laps) + 1, step3):
                    for s3 in range(min_later_stint_laps, min(max_cap, remaining_laps - s1 - s2 - min_later_stint_laps) + 1, step3):
                        s4 = remaining_laps - s1 - s2 - s3
                        if min_later_stint_laps <= s4 <= max_cap:
                            stint_splits.append((s1, s2, s3, s4))
        else:
            continue

        for comp_seq in comp_seqs:
            for split in stint_splits:
                # Compute pit laps
                pits = []
                cum = start_lap - 1
                for slen in split[:-1]:
                    cum += slen
                    pits.append(cum)
                plan = StrategyPlan(compounds=comp_seq, stint_lengths=split, pit_laps=tuple(pits))

                # For in-race mode (start_lap > 1), current stint tyre is already mounted
                sets_for_check = list(available_sets)
                if current_stint_compound is not None:
                    sets_for_check = [
                        TyreSet(
                            set_id="CURRENT_MOUNTED",
                            compound=current_stint_compound,
                            prior_mileage_laps=current_stint_prior_laps,
                            max_permitted_laps=constraints.max_laps_per_set,
                            is_eligible=True,
                            is_available=True,
                        )
                    ] + [s for s in available_sets if s.set_id != "CURRENT_MOUNTED"]

                val = validate_strategy(
                    plan,
                    constraints,
                    available_sets=sets_for_check,
                    start_lap=start_lap,
                    already_completed_stops=already_completed_stops,
                    already_used_compounds=already_used_compounds,
                )
                if val.is_valid:
                    key = (plan.compounds, plan.stint_lengths)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        valid_plans.append(
                            StrategyPlan(
                                compounds=plan.compounds,
                                stint_lengths=plan.stint_lengths,
                                pit_laps=plan.pit_laps,
                                assigned_set_ids=tuple(s.set_id for s in val.assigned_sets),
                            )
                        )
    return valid_plans
