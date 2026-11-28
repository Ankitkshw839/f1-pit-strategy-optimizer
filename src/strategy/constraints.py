"""Independent sporting & tyre-allocation constraint definitions and validator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TyreSet:
    """Explicit physical tyre-set accounting distinguishing prior mileage, remaining life, and eligibility."""
    set_id: str
    compound: str  # HARD, MEDIUM, SOFT, INTERMEDIATE, WET
    prior_mileage_laps: int = 0
    max_permitted_laps: int | None = None
    is_eligible: bool = True
    is_available: bool = True
    mileage_source: str = "CONFIRMED"  # CONFIRMED | SCENARIO_ASSUMPTION | UNKNOWN

    @property
    def remaining_permitted_laps(self) -> int | None:
        if self.max_permitted_laps is None:
            return None
        return max(0, self.max_permitted_laps - self.prior_mileage_laps)


@dataclass(frozen=True)
class EventConstraints:
    """Event-specific sporting and Pirelli safety regulations."""
    event_name: str
    race_distance_laps: int
    max_laps_per_set: int | None = None
    min_pit_stops: int = 1
    min_distinct_dry_compounds: int = 2
    min_stint_laps: int = 1
    counts_sc_vsc_toward_limit: bool = True
    is_wet_race: bool = False


@dataclass(frozen=True)
class StrategyPlan:
    """Candidate race strategy from start_lap (or lap 1) to checkered flag."""
    compounds: tuple[str, ...]
    stint_lengths: tuple[int, ...]
    pit_laps: tuple[int, ...]
    assigned_set_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_stops(self) -> int:
        return len(self.pit_laps)

    @property
    def label(self) -> str:
        comp_str = " -> ".join(c[0] for c in self.compounds)
        pit_str = ",".join(str(p) for p in self.pit_laps) if self.pit_laps else "0-stop"
        return f"{self.n_stops}-stop ({comp_str}) @ L[{pit_str}]"


@dataclass
class ValidationResult:
    is_valid: bool
    violations: list[str] = field(default_factory=list)
    assigned_sets: tuple[TyreSet, ...] = field(default_factory=tuple)


def allocate_sets_for_strategy(
    strategy: StrategyPlan,
    available_sets: list[TyreSet],
    constraints: EventConstraints,
) -> tuple[bool, list[TyreSet], list[str]]:
    """Greedily match each stint to the best eligible available physical tyre set without double-using sets."""
    pool = [s for s in available_sets if s.is_eligible and s.is_available]
    used_ids: set[str] = set()
    chosen: list[TyreSet] = []
    violations: list[str] = []

    for idx, (comp, slen) in enumerate(zip(strategy.compounds, strategy.stint_lengths)):
        # Candidate sets of this compound not yet used and able to cover slen
        cands = [
            s for s in pool
            if s.set_id not in used_ids
            and s.compound == comp
            and (
                constraints.max_laps_per_set is None
                or (s.prior_mileage_laps + slen <= (s.max_permitted_laps or constraints.max_laps_per_set))
            )
        ]
        if not cands:
            violations.append(
                f"Stint {idx + 1} ({comp}, {slen} laps) has no eligible unused {comp} tyre set within limit ({constraints.max_laps_per_set})"
            )
            return False, [], violations

        # Prefer sets with highest prior mileage that STILL fit slen, saving freshest sets for longest stints
        cands.sort(key=lambda s: (-s.prior_mileage_laps, s.set_id))
        best = cands[0]
        used_ids.add(best.set_id)
        chosen.append(best)

    return True, chosen, violations


def validate_strategy(
    strategy: StrategyPlan,
    constraints: EventConstraints,
    available_sets: list[TyreSet] | None = None,
    start_lap: int = 1,
    already_completed_stops: int = 0,
    already_used_compounds: set[str] | None = None,
) -> ValidationResult:
    """Independently validate a candidate strategy against all active sporting and tyre regulations."""
    violations: list[str] = []
    remaining_laps = constraints.race_distance_laps - start_lap + 1

    if len(strategy.compounds) != len(strategy.stint_lengths):
        violations.append("Mismatch between number of compounds and stint lengths")
    if len(strategy.pit_laps) != max(0, len(strategy.stint_lengths) - 1):
        violations.append("Pit laps count must equal len(stint_lengths) - 1")

    if sum(strategy.stint_lengths) != remaining_laps:
        violations.append(
            f"Stint lengths sum {sum(strategy.stint_lengths)} != remaining race distance {remaining_laps}"
        )

    for i, slen in enumerate(strategy.stint_lengths):
        if slen < constraints.min_stint_laps:
            violations.append(f"Stint {i + 1} length {slen} < minimum {constraints.min_stint_laps}")

    # Verify pit laps align with cumulative stint boundaries and are strictly increasing < race_distance
    cum = start_lap - 1
    expected_pits = []
    for slen in strategy.stint_lengths[:-1]:
        cum += slen
        expected_pits.append(cum)
    if list(strategy.pit_laps) != expected_pits:
        violations.append(f"Pit laps {strategy.pit_laps} inconsistent with stint boundaries {tuple(expected_pits)}")
    for p in strategy.pit_laps:
        if p < start_lap or p >= constraints.race_distance_laps:
            violations.append(f"Pit lap {p} outside valid window [{start_lap}, {constraints.race_distance_laps - 1}]")

    total_stops = already_completed_stops + strategy.n_stops
    if total_stops < constraints.min_pit_stops:
        violations.append(
            f"Total pit stops {total_stops} < mandatory minimum {constraints.min_pit_stops} for {constraints.event_name}"
        )

    if not constraints.is_wet_race:
        used_dry = set(already_used_compounds or set()) | {c for c in strategy.compounds if c in ("HARD", "MEDIUM", "SOFT")}
        if len(used_dry) < constraints.min_distinct_dry_compounds:
            violations.append(
                f"Distinct dry compounds {sorted(used_dry)} < mandatory minimum {constraints.min_distinct_dry_compounds}"
            )

    # Check per-set cumulative lap ceiling even if available_sets is None
    if constraints.max_laps_per_set is not None and available_sets is None:
        for i, slen in enumerate(strategy.stint_lengths):
            if slen > constraints.max_laps_per_set:
                violations.append(
                    f"Stint {i + 1} length {slen} exceeds max permitted laps per set {constraints.max_laps_per_set}"
                )

    assigned: tuple[TyreSet, ...] = ()
    if available_sets is not None and not violations:
        ok, chosen, alloc_v = allocate_sets_for_strategy(strategy, available_sets, constraints)
        if not ok:
            violations.extend(alloc_v)
        else:
            assigned = tuple(chosen)

    return ValidationResult(is_valid=len(violations) == 0, violations=violations, assigned_sets=assigned)


def build_qatar_2026_constraints(qatar_cfg: dict[str, Any]) -> EventConstraints:
    """Construct EventConstraints directly from configs/qatar_2026.yaml."""
    ev = qatar_cfg["event"]
    tr = qatar_cfg["tyre_regulations"]
    return EventConstraints(
        event_name=f"{ev['season']} {ev['name']}",
        race_distance_laps=int(ev["race_distance_laps"]),
        max_laps_per_set=int(tr["max_laps_per_set"]),
        min_pit_stops=int(tr["mandatory_min_pit_stops"]),
        min_distinct_dry_compounds=int(tr["mandatory_distinct_dry_compounds"]),
        min_stint_laps=int(tr["min_stint_laps"]),
        counts_sc_vsc_toward_limit=bool(tr["counts_safety_car_and_vsc_laps"]),
        is_wet_race=False,
    )


def build_standard_dry_constraints(event_name: str, race_distance_laps: int) -> EventConstraints:
    """Standard unrestricted F1 dry race constraints (min 1 pit stop, 2 dry compounds, no lap cap)."""
    return EventConstraints(
        event_name=event_name,
        race_distance_laps=race_distance_laps,
        max_laps_per_set=None,
        min_pit_stops=1,
        min_distinct_dry_compounds=2,
        min_stint_laps=1,
        counts_sc_vsc_toward_limit=True,
        is_wet_race=False,
    )
