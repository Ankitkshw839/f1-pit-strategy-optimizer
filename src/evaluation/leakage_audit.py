"""Automated data-leakage audit suite and feature availability verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.features.feature_pipeline import FEATURE_POLICY, FORBIDDEN_LEAKAGE_COLUMNS


@dataclass
class LeakageAuditResult:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)


def audit_feature_columns(feature_cols: Iterable[str]) -> list[str]:
    """Verify every feature column is registered in FEATURE_POLICY and not in FORBIDDEN_LEAKAGE_COLUMNS."""
    violations: list[str] = []
    for col in feature_cols:
        if col in FORBIDDEN_LEAKAGE_COLUMNS:
            violations.append(f"Forbidden post-race or target column in features: '{col}'")
        elif col not in FEATURE_POLICY:
            violations.append(f"Unregistered feature column lacking availability policy: '{col}'")
    return violations


def audit_split_boundaries(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enforce_chronological: bool = True,
) -> list[str]:
    """Verify zero race-session overlap and strict chronological progression across splits."""
    violations: list[str] = []
    tr_sk = set(train_df["session_key"].dropna().astype(int))
    va_sk = set(val_df["session_key"].dropna().astype(int)) if not val_df.empty else set()
    te_sk = set(test_df["session_key"].dropna().astype(int))

    if tr_sk & va_sk:
        violations.append(f"Train/Val session_key overlap detected: {sorted(tr_sk & va_sk)}")
    if tr_sk & te_sk:
        violations.append(f"Train/Test session_key overlap detected: {sorted(tr_sk & te_sk)}")
    if va_sk & te_sk:
        violations.append(f"Val/Test session_key overlap detected: {sorted(va_sk & te_sk)}")

    if enforce_chronological and "date_start_session" in train_df.columns:
        tr_max = pd.to_datetime(train_df["date_start_session"], utc=True).max()
        te_min = pd.to_datetime(test_df["date_start_session"], utc=True).min()
        if pd.notna(tr_max) and pd.notna(te_min) and tr_max > te_min:
            violations.append(f"Chronological order violated: max(train_date)={tr_max} > min(test_date)={te_min}")
        if not val_df.empty:
            va_min = pd.to_datetime(val_df["date_start_session"], utc=True).min()
            va_max = pd.to_datetime(val_df["date_start_session"], utc=True).max()
            if pd.notna(tr_max) and pd.notna(va_min) and tr_max > va_min:
                violations.append(f"Chronological order violated: max(train_date)={tr_max} > min(val_date)={va_min}")
            if pd.notna(va_max) and pd.notna(te_min) and va_max > te_min:
                violations.append(f"Chronological order violated: max(val_date)={va_max} > min(test_date)={te_min}")
    return violations


def audit_causal_perturbation(
    raw_df: pd.DataFrame,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame],
    feature_cols: list[str],
) -> list[str]:
    """Perturb future lap durations (lap >= k) and verify features at lap < k do NOT change."""
    violations: list[str] = []
    if raw_df.empty:
        return violations

    # Pick first session/driver with at least 6 laps
    counts = raw_df.groupby(["session_key", "driver_number"])["lap_number"].count()
    valid_keys = counts[counts >= 6].index
    if len(valid_keys) == 0:
        return violations

    sk, dn = valid_keys[0]
    sub = raw_df[(raw_df["session_key"] == sk) & (raw_df["driver_number"] == dn)].sort_values("lap_number").copy()
    cutoff_lap = int(sub["lap_number"].iloc[len(sub) // 2])

    base_feats = feature_builder(sub)
    perturbed = sub.copy()
    perturbed.loc[perturbed["lap_number"] >= cutoff_lap, "lap_duration"] += 50.0
    pert_feats = feature_builder(perturbed)

    # All causal features at lap_number <= cutoff_lap (inclusive of cutoff_lap! because lag(1) at lap k only uses < k)
    # Wait: causal_session_pace_ref uses shift(1) too, and target-only column degradation_delta_sec is NOT in feature_cols
    mask = base_feats["lap_number"] <= cutoff_lap
    for col in feature_cols:
        if col not in base_feats.columns:
            continue
        s1 = base_feats.loc[mask, col]
        s2 = pert_feats.loc[mask, col]
        if pd.api.types.is_numeric_dtype(s1):
            diff = np.nanmax(np.abs(s1.fillna(-9999.0).to_numpy() - s2.fillna(-9999.0).to_numpy()))
            if diff > 1e-9:
                violations.append(
                    f"Future-target perturbation at lap>={cutoff_lap} changed causal feature '{col}' at lap<={cutoff_lap} (max_diff={diff})"
                )
        else:
            if not s1.astype(str).equals(s2.astype(str)):
                violations.append(f"Future-target perturbation altered categorical feature '{col}' at lap<={cutoff_lap}")
    return violations


def assert_unfitted_before_split(estimator: BaseEstimator) -> list[str]:
    """Verify a preprocessor or pipeline has NOT been fitted prior to train/test splitting."""
    try:
        check_is_fitted(estimator)
        return [f"Estimator {type(estimator).__name__} is already fitted before train/test split!"]
    except NotFittedError:
        return []


def run_full_leakage_audit(
    feature_cols: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    raw_sample_df: pd.DataFrame,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame],
    unfitted_pipeline: BaseEstimator | None = None,
    enforce_chronological: bool = True,
    report_path: str | Path | None = None,
) -> LeakageAuditResult:
    """Run all automated leakage checks and optionally persist the audit report."""
    col_v = audit_feature_columns(feature_cols)
    split_v = audit_split_boundaries(train_df, val_df, test_df, enforce_chronological=enforce_chronological)
    causal_v = audit_causal_perturbation(raw_sample_df, feature_builder, feature_cols)
    fit_v = assert_unfitted_before_split(unfitted_pipeline) if unfitted_pipeline is not None else []

    all_v = col_v + split_v + causal_v + fit_v
    checks = {
        "feature_policy_compliance": len(col_v) == 0,
        "zero_session_overlap_and_chronological_order": len(split_v) == 0,
        "causal_perturbation_invariance": len(causal_v) == 0,
        "pipeline_unfitted_pre_split": len(fit_v) == 0,
    }
    res = LeakageAuditResult(passed=len(all_v) == 0, checks=checks, violations=all_v)

    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# 3. Leakage Audit Report",
            "",
            f"- **Overall Status:** `{'PASSED' if res.passed else 'FAILED'}`",
            f"- **Audited Feature Count:** {len(feature_cols)}",
            "",
            "## Check Results",
            "",
            "| Check | Status |",
            "|---|---|",
        ]
        for k, ok in checks.items():
            lines.append(f"| `{k}` | `{'PASS' if ok else 'FAIL'}` |")
        lines += ["", "## Violations", ""]
        if all_v:
            for v in all_v:
                lines.append(f"- {v}")
        else:
            lines.append("- None detected.")
        lines += [
            "",
            "## Audited Feature Availability Registry",
            "",
            "| Feature | Source | Availability | Description |",
            "|---|---|---|---|",
        ]
        for c in feature_cols:
            if c in FEATURE_POLICY:
                e = FEATURE_POLICY[c]
                lines.append(f"| `{e.name}` | {e.source} | `{e.availability}` | {e.description} |")
        rp.write_text("\n".join(lines), encoding="utf-8")
    return res
