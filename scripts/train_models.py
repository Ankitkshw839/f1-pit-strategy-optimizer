"""Phase 4-9 pipeline: EDA plots, causal features, leakage audit, model training, explainability, and selection."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.calibration import fit_residual_uncertainty_model
from src.evaluation.leakage_audit import run_full_leakage_audit
from src.evaluation.metrics import compute_regression_metrics
from src.evaluation.reports import df_to_markdown
from src.evaluation.temporal_split import chronological_race_split, season_filtered_split
from src.features.feature_pipeline import (
    DEGRADATION_FEATURE_COLS,
    LAP_TIME_FEATURE_COLS,
    build_feature_table,
)
from src.models.degradation import evaluate_degradation_models, fit_within_stint_compound_priors, predict_compound_degradation_curves
from src.models.lap_time import evaluate_lap_time_models, evaluate_multi_horizon_rollout
from src.models.model_registry import ModelRegistry
from src.models.pit_loss import build_pit_loss_observations, evaluate_pit_loss_models
from src.models.preprocessing_utils import build_tabular_preprocessor
from src.models.safety_car import evaluate_safety_car_models
from src.preprocessing.lap_filtering import filter_for_degradation, filter_for_lap_time_model
from src.utils.config import load_all_configs
from src.utils.logging import get_logger
from src.utils.reproducibility import set_global_seed


def main() -> None:
    cfgs = load_all_configs()
    seed = set_global_seed(cfgs["project"]["project"]["seed"])
    n_jobs = int(cfgs["project"]["project"]["n_jobs"])
    logger = get_logger("train_models", cfgs["project"]["logging"]["log_file"])

    proc_dir = Path(cfgs["project"]["paths"]["processed_data"])
    models_dir = Path(cfgs["project"]["paths"]["artifacts_models"])
    metrics_dir = Path(cfgs["project"]["paths"]["artifacts_metrics"])
    plots_dir = Path(cfgs["project"]["paths"]["artifacts_plots"])
    reports_dir = Path(cfgs["project"]["paths"]["artifacts_reports"])
    for d in (models_dir, metrics_dir, plots_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    laps_raw_clean = pd.read_parquet(proc_dir / "laps_cleaned.parquet")
    race_summary = pd.read_parquet(proc_dir / "race_summary.parquet")

    # 1. Build strictly causal feature table
    logger.info("Building strictly causal feature table on %d laps...", len(laps_raw_clean))
    feat_df = build_feature_table(laps_raw_clean)
    feat_df.to_parquet(proc_dir / "features_laps.parquet", index=False)

    # 2. Prepare task-specific filtered datasets
    deg_df = filter_for_degradation(feat_df)
    deg_df = deg_df[deg_df["degradation_delta_sec"].notna() & (deg_df["degradation_delta_sec"].abs() < 15.0)].copy()
    lt_df = filter_for_lap_time_model(feat_df)

    # 3. Strictly chronological race split (hold out Lusail from primary general training/test or keep chronological)
    # Use chronological split across all races for general model comparison
    deg_split = chronological_race_split(deg_df, val_fraction=0.15, test_fraction=0.20)
    lt_split = chronological_race_split(lt_df, val_fraction=0.15, test_fraction=0.20)

    # 4. Automated Leakage Audit (mandatory gate before model selection!)
    unfitted_pipe = build_tabular_preprocessor(deg_split.train_df[LAP_TIME_FEATURE_COLS], LAP_TIME_FEATURE_COLS, tree_mode=True)
    audit_res = run_full_leakage_audit(
        feature_cols=LAP_TIME_FEATURE_COLS,
        train_df=lt_split.train_df,
        val_df=lt_split.val_df,
        test_df=lt_split.test_df,
        raw_sample_df=laps_raw_clean[laps_raw_clean["session_name"] == "Race"].head(400),
        feature_builder=build_feature_table,
        unfitted_pipeline=unfitted_pipe,
        enforce_chronological=True,
        report_path=reports_dir / "03_leakage_audit.md",
    )
    if not audit_res.passed:
        raise RuntimeError(f"LEAKAGE AUDIT FAILED: {audit_res.violations}")
    logger.info("Leakage audit PASSED cleanly.")

    # 5. Season-aware training experiment (comparing 4 weighting/era regimes on 2026 held-out races!)
    season_rows = []
    recency_w_map = cfgs["data_sources"]["seasons"]["recency_weights"]
    # Evaluate all 4 regimes on latest 2026 H2 races (or second half of 2026)
    s2026 = (
        deg_df[deg_df["season"] == 2026][["session_key", "date_start_session"]]
        .drop_duplicates("session_key")
        .sort_values("date_start_session")
    )
    test_2026_sk = set(s2026.iloc[len(s2026) // 2 :]["session_key"].astype(int)) if len(s2026) >= 4 else set()
    train_2026_early_sk = set(s2026["session_key"].astype(int)) - test_2026_sk

    if test_2026_sk:
        te_26 = deg_df[deg_df["session_key"].isin(test_2026_sk)].copy()
        for exp_name, years, use_weights in [
            ("recent_2024_2025", [2024, 2025], False),
            ("all_2023_2025", [2023, 2024, 2025], False),
            ("recency_weighted_2023_2026_early", [2023, 2024, 2025, 2026], True),
            ("current_gen_2026_early_only", [2026], False),
        ]:
            tr_sub = deg_df[deg_df["season"].isin(years) & (~deg_df["session_key"].isin(test_2026_sk))].copy()
            if tr_sub.empty:
                continue
            sw = tr_sub["season"].map(recency_w_map).fillna(1.0).to_numpy() if use_weights else None
            res_sub, _ = evaluate_degradation_models(tr_sub, tr_sub.tail(200), te_26, sample_weight=sw, seed=seed, n_jobs=n_jobs)
            xgb_row = res_sub[res_sub["model"] == "xgboost"].iloc[0]
            season_rows.append({
                "experiment": exp_name,
                "n_train_laps": len(tr_sub),
                "n_test_2026_laps": len(te_26),
                "xgb_test_mae": xgb_row["test_mae"],
                "xgb_test_rmse": xgb_row["test_rmse"],
                "xgb_test_r2": xgb_row["test_r2"],
            })
    season_exp_df = pd.DataFrame(season_rows)
    season_exp_df.to_csv(metrics_dir / "season_experiments_2026.csv", index=False)

    # 6. Full Tyre Degradation Model Comparison (with recency sample weights on chronological split)
    sw_deg = deg_split.train_df["season"].map(recency_w_map).fillna(1.0).to_numpy()
    deg_results_df, deg_models = evaluate_degradation_models(
        deg_split.train_df, deg_split.val_df, deg_split.test_df, sample_weight=sw_deg, seed=seed, n_jobs=n_jobs
    )
    deg_results_df.to_csv(metrics_dir / "degradation_model_comparison.csv", index=False)
    best_deg_name = str(deg_results_df.iloc[0]["model"])
    best_deg_model = deg_models[best_deg_name]
    logger.info("Winning degradation model: %s (test RMSE=%.4f)", best_deg_name, deg_results_df.iloc[0]["test_rmse"])

    # Generate degradation plots (Lusail & compound curves blending ML with de-confounded within-stint physics)
    within_priors = fit_within_stint_compound_priors(deg_split.train_df)
    curves_lusail = predict_compound_degradation_curves(best_deg_model, circuit_name="Lusail", track_temp=28.0, air_temp=24.0, is_2026_gen=1, max_age=28)
    from src.strategy.race_simulator import RaceContext, precompute_degradation_lookup
    _tmp_ctx = RaceContext("Qatar GP", "Lusail", "VER", "Red Bull Racing", 57, 83.2, 26.9, 12.9, 17.5, 1.5, 28.0, 26.0, 24.0, 65.0, 0.5, 0.25)
    blended_lu = precompute_degradation_lookup(best_deg_model, _tmp_ctx, max_age=28, within_stint_priors=within_priors)
    curves_lusail["predicted_deg_sec"] = curves_lusail.apply(
        lambda r: float(blended_lu[r["compound"]][int(r["tyre_age_clean"])]), axis=1
    )
    curves_lusail.to_csv(metrics_dir / "lusail_degradation_curves.csv", index=False)
    _plot_degradation_curves(deg_df, curves_lusail, plots_dir / "tyre_degradation_curves.png")

    # 7. Lap-Time Prediction Model Comparison + Multi-Horizon Rollout + SHAP Explainability
    sw_lt = lt_split.train_df["season"].map(recency_w_map).fillna(1.0).to_numpy()
    lt_results_df, lt_models = evaluate_lap_time_models(
        lt_split.train_df, lt_split.val_df, lt_split.test_df, sample_weight=sw_lt, seed=seed, n_jobs=n_jobs
    )
    lt_results_df.to_csv(metrics_dir / "lap_time_model_comparison.csv", index=False)
    best_lt_name = str(lt_results_df.iloc[0]["model"])
    best_lt_model = lt_models[best_lt_name]
    logger.info("Winning lap-time model: %s (test MAE=%.4f)", best_lt_name, lt_results_df.iloc[0]["test_mae"])

    horizon_df = evaluate_multi_horizon_rollout(best_lt_model, lt_split.test_df, horizons=[1, 3, 5, 10])
    horizon_df.to_csv(metrics_dir / "lap_time_multi_horizon.csv", index=False)

    # Calibrated residual uncertainty bundle from validation predictions
    val_preds = best_lt_model.predict(lt_split.val_df[LAP_TIME_FEATURE_COLS])
    unc_bundle = fit_residual_uncertainty_model(
        lt_split.val_df,
        lt_split.val_df["lap_duration"].to_numpy(dtype=float),
        val_preds,
    )

    # SHAP explainability on winning tree degradation model (LightGBM)
    shap_df = _compute_and_plot_shap(deg_models.get("lightgbm", best_deg_model), deg_split.test_df, plots_dir / "shap_degradation_importance.png")
    shap_df.to_csv(metrics_dir / "shap_feature_importance.csv", index=False)

    # 8. Pit-Stop Loss Model Comparison
    pits_obs = build_pit_loss_observations(laps_raw_clean)
    pits_split = chronological_race_split(pits_obs.rename(columns={"circuit_short_name": "circuit_key_name"}).assign(circuit_short_name=pits_obs["circuit_short_name"]), val_fraction=0.10, test_fraction=0.20)
    pit_results_df, pit_models = evaluate_pit_loss_models(pits_split.train_df, pits_split.test_df, seed=seed)
    pit_results_df.to_csv(metrics_dir / "pit_loss_model_comparison.csv", index=False)
    # Fit empirical circuit pit-loss model on train+val (or full historical pre-Qatar) for simulator
    best_pit_model = pit_models["circuit_empirical_median"]
    lusail_pit_profile = best_pit_model.estimate_circuit_profile("Lusail")

    # 9. Safety Car / VSC / Rain Model Comparison
    sc_races = race_summary.assign(circuit_key_name=race_summary["circuit_short_name"]).copy()
    sc_split = chronological_race_split(sc_races, val_fraction=0.10, test_fraction=0.25)
    sc_results_df, sc_models = evaluate_safety_car_models(sc_split.train_df, sc_split.test_df, target_col="had_safety_car", seed=seed)
    sc_results_df.to_csv(metrics_dir / "safety_car_model_comparison.csv", index=False)
    best_sc_name = str(sc_results_df.iloc[0]["model"])
    best_sc_model = sc_models["circuit_bayesian_prior"]  # Calibrated prior for simulation

    # 10. Save Winning Models & Bundles with Version History
    registry = ModelRegistry(models_dir)
    registry.save_model("degradation_winner", best_deg_model, {"model_name": best_deg_name, "test_metrics": deg_results_df.iloc[0].to_dict(), "within_stint_priors": within_priors})
    registry.save_model("lap_time_winner", best_lt_model, {"model_name": best_lt_name, "test_metrics": lt_results_df.iloc[0].to_dict()})
    registry.save_model("pit_loss_winner", best_pit_model, {"model_name": "circuit_empirical_median", "lusail_profile": lusail_pit_profile})
    registry.save_model("safety_car_winner", best_sc_model, {"model_name": "circuit_bayesian_prior", "comparison_winner": best_sc_name})
    registry.save_model("uncertainty_bundle", unc_bundle, {"overall_std": unc_bundle["overall_std"]})

    # Write Reports 04, 05, 06, 07
    (reports_dir / "04_tyre_degradation_comparison.md").write_text(
        "# 4. Tyre Degradation Model Comparison\n\n"
        "Inferred fuel-adjusted lap-time degradation (seconds vs fresh early-stint baseline).\n\n"
        "## Model Comparison (Chronological Race Holdout)\n\n"
        + df_to_markdown(deg_results_df)
        + "\n\n## Season-Awareness & 2026 Regulation Transfer Experiment\n\n"
        + df_to_markdown(season_exp_df)
        + "\n\n## SHAP Feature Importance (Top Drivers of Predicted Degradation)\n\n"
        + df_to_markdown(shap_df.head(12))
        + "\n\n_Note: Feature importance reflects predictive contribution in historical data, not direct causal proof of physical wear._\n",
        encoding="utf-8",
    )
    (reports_dir / "05_lap_time_prediction_comparison.md").write_text(
        "# 5. Lap-Time Prediction Model Comparison\n\n"
        "## Single-Lap Held-Out Race Performance\n\n"
        + df_to_markdown(lt_results_df)
        + "\n\n## Recursive Multi-Horizon Rollout Error\n\n"
        + df_to_markdown(horizon_df)
        + "\n",
        encoding="utf-8",
    )
    (reports_dir / "06_pit_loss_estimation_report.md").write_text(
        "# 6. Pit-Stop Time-Loss Estimation Report\n\n"
        "Separates stationary tyre-change duration, pit-lane transit time, and net race-time loss vs staying on track.\n\n"
        "## Model Comparison\n\n"
        + df_to_markdown(pit_results_df)
        + "\n\n## Lusail Circuit Empirical Pit-Loss Profile\n\n```json\n"
        + json.dumps(lusail_pit_profile, indent=2)
        + "\n```\n",
        encoding="utf-8",
    )
    (reports_dir / "07_safety_car_model_evaluation.md").write_text(
        "# 7. Safety Car & Uncertainty Model Evaluation\n\n"
        + df_to_markdown(sc_results_df)
        + f"\n\n- **Historical Race Sample Size:** {len(sc_races)} races "
        f"(SC rate={100.0 * sc_races['had_safety_car'].mean():.1f}%, "
        f"VSC rate={100.0 * sc_races['had_vsc'].mean():.1f}%, "
        f"Red Flag rate={100.0 * sc_races['had_red_flag'].mean():.1f}%, "
        f"Rain rate={100.0 * sc_races['had_rain'].mean():.1f}%).\n",
        encoding="utf-8",
    )
    logger.info("Training & model comparison reports generated successfully.")


def _plot_degradation_curves(deg_df: pd.DataFrame, curves_lusail: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"SOFT": "#e10600", "MEDIUM": "#ffd100", "HARD": "#d9d9d9"}

    # Observed median degradation by compound & tyre age (0..28)
    obs = deg_df[(deg_df["tyre_age_clean"] <= 28) & (deg_df["compound"].isin(["SOFT", "MEDIUM", "HARD"]))]
    agg = obs.groupby(["compound", "tyre_age_clean"])["degradation_delta_sec"].agg(["median", "std", "count"]).reset_index()
    for comp in ("HARD", "MEDIUM", "SOFT"):
        sub = agg[(agg["compound"] == comp) & (agg["count"] >= 10)]
        axes[0].plot(sub["tyre_age_clean"], sub["median"], label=f"{comp} (Obs Median)", color=colors[comp] if comp != "HARD" else "#444444", linewidth=2)
    axes[0].set_title("Observed Fuel-Adjusted Pace Delta vs Tyre Age (All Circuits)")
    axes[0].set_xlabel("Tyre Age (laps)")
    axes[0].set_ylabel("Pace Delta vs Fresh Stint Start (s)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    for comp in ("HARD", "MEDIUM", "SOFT"):
        sub = curves_lusail[curves_lusail["compound"] == comp]
        col = "#444444" if comp == "HARD" else ("#d4a000" if comp == "MEDIUM" else "#e10600")
        axes[1].plot(sub["tyre_age_clean"], sub["predicted_deg_sec"] - sub["predicted_deg_sec"].iloc[0], label=f"{comp} (Model Lusail)", color=col, linewidth=2.2)
    axes[1].set_title("Predicted Degradation Curves — Lusail (28°C Track)")
    axes[1].set_xlabel("Tyre Age (laps)")
    axes[1].set_ylabel("Cumulative Degradation (s)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _compute_and_plot_shap(xgb_pipe, test_df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    sample = test_df[DEGRADATION_FEATURE_COLS].head(500).copy()
    try:
        prep = xgb_pipe.named_steps["prep"]
        reg = xgb_pipe.named_steps["reg"]
        X_trans = prep.transform(sample)
        feat_names = list(prep.get_feature_names_out())
        explainer = shap.TreeExplainer(reg)
        shap_vals = explainer.shap_values(X_trans)
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        df_imp = pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(8, 5))
        top12 = df_imp.head(12).iloc[::-1]
        ax.barh(top12["feature"], top12["mean_abs_shap"], color="#e10600")
        ax.set_title("SHAP Mean |Impact| on Predicted Tyre Degradation (s)")
        ax.set_xlabel("Mean |SHAP value| (seconds)")
        plt.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return df_imp
    except Exception:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])


if __name__ == "__main__":
    main()
