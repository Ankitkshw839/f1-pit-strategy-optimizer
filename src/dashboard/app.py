"""Streamlit F1 x Apple Engineering Strategy Interface."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.dashboard.components import (
    inject_f1_apple_css,
    plot_cumulative_delta_chart,
    plot_degradation_with_ci,
    plot_monte_carlo_distributions,
    render_driver_laps_html,
    render_kpi_card,
    render_stint_timeline,
    render_strategy_briefing_html,
    render_timing_tower_html,
)
from src.models.model_registry import ModelRegistry
from src.strategy.constraints import build_qatar_2026_constraints
from src.strategy.optimizer import optimize_strategies
from src.strategy.qatar_2026_pipeline import build_tyre_availability_scenarios
from src.strategy.race_simulator import RaceContext
from src.strategy.recommendations import format_recommendation_summary
from src.utils.config import load_all_configs

st.set_page_config(
    page_title="PitWall AI — F1 Strategy Optimizer",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(inject_f1_apple_css(), unsafe_allow_html=True)

cfgs = load_all_configs()
proj = cfgs["project"]
q_cfg = cfgs["qatar_2026"]
metrics_dir = Path(proj["paths"]["artifacts_metrics"])
models_dir = Path(proj["paths"]["artifacts_models"])
raw_parquet_dir = Path(proj["paths"]["raw_data"]) / "parquet"


@st.cache_resource
def load_models():
    reg = ModelRegistry(models_dir)
    deg, deg_m = reg.load_model("degradation_winner")
    pit, pit_m = reg.load_model("pit_loss_winner")
    sc, sc_m = reg.load_model("safety_car_winner")
    unc, _ = reg.load_model("uncertainty_bundle")
    return deg, deg_m, pit, pit_m, sc, sc_m, unc


@st.cache_data
def load_qatar_timing_sessions() -> dict[str, int]:
    sessions_path = raw_parquet_dir / "openf1_sessions.parquet"
    laps_path = raw_parquet_dir / "openf1_laps.parquet"
    if not sessions_path.exists() or not laps_path.exists():
        return {}
    s = pd.read_parquet(sessions_path)
    l = pd.read_parquet(laps_path, columns=["session_key"])
    avail_keys = set(l["session_key"].unique())
    q = s[
        (s["year"] == 2026)
        & (s["country_name"].str.contains("Qatar", na=False))
        & (s["session_key"].isin(avail_keys))
    ].sort_values("date_start")
    out = {}
    for row in q.itertuples(index=False):
        out[f"2026 Qatar GP — {row.session_name}"] = int(row.session_key)
    return out


@st.cache_data
def build_session_timing_data(session_key: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (leaderboard_df, valid_laps_df) with merged driver & compound info."""
    laps = pd.read_parquet(raw_parquet_dir / "openf1_laps.parquet")
    drivers = pd.read_parquet(raw_parquet_dir / "openf1_drivers.parquet")
    stints = pd.read_parquet(raw_parquet_dir / "openf1_stints.parquet")

    sl = laps[laps["session_key"] == session_key].copy()
    sd = drivers[drivers["session_key"] == session_key][
        ["driver_number", "name_acronym", "team_name", "team_colour"]
    ].drop_duplicates("driver_number")
    ss = stints[stints["session_key"] == session_key].copy()

    # Map each lap to its tyre compound from stint lap ranges
    comp_map: dict[tuple[int, int], str] = {}
    for st_row in ss.itertuples(index=False):
        if pd.notna(st_row.lap_start) and pd.notna(st_row.lap_end):
            for lno in range(int(st_row.lap_start), int(st_row.lap_end) + 1):
                comp_map[(int(st_row.driver_number), lno)] = str(st_row.compound or "UNKNOWN")

    sl["compound"] = [
        comp_map.get((int(dn), int(ln)), "UNKNOWN")
        for dn, ln in zip(sl["driver_number"], sl["lap_number"])
    ]
    sl = sl.merge(sd, on="driver_number", how="left")
    sl["driver"] = sl["name_acronym"].fillna(sl["driver_number"].astype(str))
    sl["team_name"] = sl["team_name"].fillna("")
    sl["team_colour"] = sl["team_colour"].fillna("64D2FF")

    valid = sl[
        sl["lap_duration"].notna()
        & (sl["lap_duration"] > 60)
        & (sl["lap_duration"] < 150)
        & (~sl["is_pit_out_lap"].fillna(False))
    ].copy()

    if valid.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Leaderboard: each driver's fastest lap + best sectors
    best_idx = valid.groupby("driver")["lap_duration"].idxmin()
    fastest_rows = valid.loc[best_idx, ["driver", "team_name", "team_colour", "compound", "lap_duration", "st_speed"]].rename(
        columns={"lap_duration": "best_lap"}
    )
    sector_bests = valid.groupby("driver", as_index=False).agg(
        best_s1=("duration_sector_1", "min"),
        best_s2=("duration_sector_2", "min"),
        best_s3=("duration_sector_3", "min"),
        laps_completed=("lap_number", "count"),
    )
    board = fastest_rows.merge(sector_bests, on="driver", how="left").sort_values("best_lap").reset_index(drop=True)
    return board, valid


def _format_rankings_table(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw optimizer rankings into clean, human-readable columns."""
    out = pd.DataFrame()
    out["Rank"] = df["rank"].astype(int)
    out["Strategy Plan"] = df["compounds"].astype(str).str.replace("->", "→")
    out["Stops"] = df["n_stops"].astype(int)
    out["Pit Laps"] = df["pit_laps"].apply(
        lambda x: ", ".join(f"L{p}" for p in ast.literal_eval(str(x)))
    )
    out["Stint Laps"] = df["stint_lengths"].apply(
        lambda x: " / ".join(f"{l}L" for l in ast.literal_eval(str(x)))
    )
    out["Avg Race Time"] = df["mean_time_s"].apply(lambda s: f"{s / 60.0:.2f} min")
    out["Gap to Best"] = df["delta_to_best_s"].apply(lambda s: "Best" if s < 0.005 else f"+{s:.2f}s")
    out["Worst-Case (P90)"] = df["p90_time_s"].apply(lambda s: f"{s / 60.0:.2f} min")
    out["Win Prob vs 2nd"] = df["win_prob_vs_best_alt"].apply(lambda p: f"{100.0 * p:.1f}%")
    return out


# Header
st.title("PitWall AI — Formula 1 Strategy Optimizer")
st.caption("2026 Qatar Grand Prix · Lusail International Circuit · 57 Laps · Mandatory 27-Lap Max Per Tyre Set (Min 2 Stops)")

try:
    deg_model, deg_meta, pit_model, pit_meta, sc_model, sc_meta, unc_bundle = load_models()
except FileNotFoundError as exc:
    st.error(f"Models not yet trained: {exc}. Run `scripts/train_models.py` first.")
    st.stop()

# Sidebar Controls
with st.sidebar:
    st.header("Race Control & Simulation")
    mode = st.radio(
        "Simulation Mode",
        ["Qatar 2026 Pre-Race", "Race-Day Lap Replay"],
        index=0,
        help="Pre-Race optimizes from Lap 1. Race-Day Lap Replay lets you test mid-race pit decisions from any lap.",
    )

    q_drv_path = metrics_dir / "qatar_2026_driver_recommendations.csv"
    drivers_list = ["VER", "NOR", "PIA", "LEC", "HAM", "RUS", "ANT", "SAI", "ALO", "ALB"]
    if q_drv_path.exists():
        q_drv_df = pd.read_csv(q_drv_path)
        if not q_drv_df.empty:
            drivers_list = q_drv_df["driver"].tolist()
    else:
        q_drv_df = pd.DataFrame()

    selected_driver = st.selectbox("Target Driver", drivers_list, index=0)
    scenario_choice = st.selectbox(
        "Tyre-Set Availability",
        list(build_tyre_availability_scenarios(27).keys()),
        index=1,
        help="Because exact practice tyre mileage is unknown before the race, test conservative or fresh-set scenarios.",
    )
    track_temp = st.slider("Expected Track Temp (°C)", 22.0, 38.0, 28.5, 0.5)
    sc_override = st.slider("Safety Car Probability", 0.05, 0.90, 0.50, 0.05)
    n_sims = st.select_slider("Monte Carlo Simulations", options=[500, 1000, 2500, 5000, 10000], value=1000)
    decision_lap = st.slider("Current Race Lap", 1, 45, 1) if mode == "Race-Day Lap Replay" else 1

pit_prof = pit_model.estimate_circuit_profile("Lusail")
pace_offset = 0.0
team_name = "Formula 1 Team"
if not q_drv_df.empty and selected_driver in q_drv_df["driver"].values:
    r0 = q_drv_df[q_drv_df["driver"] == selected_driver].iloc[0]
    pace_offset = float(r0["rel_pace_offset_s"])
    team_name = str(r0["team"])

@st.cache_data(show_spinner="Optimizing strategies with Monte Carlo simulation...")
def run_cached_optimization(
    driver_code: str,
    team_name: str,
    pace_offset: float,
    scenario_choice: str,
    track_temp: float,
    sc_override: float,
    n_sims: int,
    decision_lap: int,
):
    ctx = RaceContext(
        event_name="2026 Qatar Grand Prix",
        circuit_name="Lusail",
        driver_code=driver_code,
        team_name=team_name,
        total_laps=57,
        base_fuel_corrected_pace_sec=83.2 + pace_offset,
        green_pit_loss_sec=pit_prof["green_net_pit_loss_sec"],
        sc_pit_loss_sec=pit_prof["sc_net_pit_loss_sec"],
        vsc_pit_loss_sec=pit_prof["vsc_net_pit_loss_sec"],
        pit_loss_std_sec=pit_prof["net_loss_std_sec"],
        track_temp_start=track_temp,
        track_temp_end=track_temp - 2.5,
        air_temp=24.0,
        humidity=65.0,
        sc_prob=sc_override,
        vsc_prob=0.25,
        rain_prob=0.01,
        is_2026_gen=1,
    )
    constraints = build_qatar_2026_constraints(q_cfg)
    sets = build_tyre_availability_scenarios(27)[scenario_choice]
    opt_res = optimize_strategies(
        ctx=ctx,
        constraints=constraints,
        available_sets=sets,
        deg_model=deg_model,
        uncertainty_bundle=unc_bundle,
        stop_counts=(2, 3),
        pit_lap_step=2,
        n_sims=n_sims,
        top_k_mc=20,
        seed=42,
        start_lap=decision_lap,
        current_stint_compound="MEDIUM" if decision_lap > 1 else None,
        current_stint_prior_laps=max(0, decision_lap - 1),
        already_used_compounds={"MEDIUM"} if decision_lap > 1 else None,
    )
    rec = format_recommendation_summary(opt_res, ctx)
    return ctx, opt_res, rec


ctx, opt_res, rec = run_cached_optimization(
    driver_code=selected_driver,
    team_name=team_name,
    pace_offset=pace_offset,
    scenario_choice=scenario_choice,
    track_temp=track_temp,
    sc_override=sc_override,
    n_sims=n_sims,
    decision_lap=decision_lap,
)

best = rec["best"]
short_comps = " → ".join(c.strip()[0] for c in str(best["compounds"]).split("->"))
pit_laps_clean = ", ".join(f"L{p}" for p in ast.literal_eval(str(best["pit_laps"])))

# A. Clean, Non-Overlapping KPI Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        render_kpi_card(
            f"Best Plan ({selected_driver})",
            f"{best['n_stops']}-Stop · {short_comps}",
            f"Pit on {pit_laps_clean} · {team_name}",
            "ESTIMATED",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        render_kpi_card(
            "Expected Race Time",
            f"{rec['expected_race_time_min']:.2f} min",
            f"{rec['expected_advantage_sec']:.2f}s faster than 2nd best",
            "ESTIMATED",
        ),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        render_kpi_card(
            "Win Prob vs 2nd Best",
            f"{rec['win_probability_pct']:.1f}%",
            f"Tested across {n_sims:,} simulated races",
            "ESTIMATED",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        render_kpi_card(
            "Qatar Tyre Rule",
            "Max 27 Laps / Set",
            "Minimum 2 pit stops · 57 total laps",
            "CONFIRMED",
        ),
        unsafe_allow_html=True,
    )

# B. Visual Stint Timeline Bar (Immediate Clarity)
st.markdown(
    render_stint_timeline(best["compounds"], best["stint_lengths"], best["pit_laps"], total_laps=57),
    unsafe_allow_html=True,
)

# Tabs
tab_strat, tab_timing, tab_deg, tab_mc, tab_drv, tab_qual = st.tabs([
    "Strategy & Race Pace",
    "Timing & Sector Colors",
    "Tyre Degradation",
    "Safety Car & Risk",
    "Driver Comparison",
    "Model Audit & Data",
])

with tab_strat:
    left, right = st.columns([2.1, 1.1])
    with left:
        fig_delta = plot_cumulative_delta_chart(
            opt_res["rankings"], opt_res["deg_lookup"], ctx.base_fuel_corrected_pace_sec, ctx.green_pit_loss_sec, 57
        )
        st.plotly_chart(fig_delta, use_container_width=True)
        st.caption("How to read: Higher lines mean faster cumulative race time. Sudden drops show time lost during pit stops (~27s under green flag).")
    with right:
        st.subheader("Strategy Briefing")
        st.markdown(render_strategy_briefing_html(rec, ctx), unsafe_allow_html=True)
        st.markdown("")
        st.markdown(
            f"**Estimated Pit-Stop Time Loss (Lusail):**  \n"
            f"🟢 Green Flag: **{ctx.green_pit_loss_sec:.2f}s** · "
            f"🟡 VSC: **{ctx.vsc_pit_loss_sec:.2f}s** · "
            f"🟠 Safety Car: **{ctx.sc_pit_loss_sec:.2f}s**"
        )

    st.subheader("Top Legal Pit-Stop Strategies")
    st.caption("Every strategy below obeys the 27-lap maximum tyre-set limit and minimum 2-stop Qatar GP rule.")
    st.dataframe(_format_rankings_table(opt_res["rankings"].head(12)), use_container_width=True, hide_index=True)

with tab_timing:
    st.subheader("Live Session Timing & Official F1 Sector Colors")
    st.caption("Real 2026 Qatar GP session telemetry from OpenF1. Purple = Session Fastest, Green = Personal Best, Yellow = Slower than Personal Best.")

    st.markdown(
        """
        <div class="f1-legend">
            <span><span class="legend-dot" style="background:#BF5AF2;"></span><strong style="color:#D68FFF;">Purple</strong> = Overall Fastest (Session Best)</span>
            <span><span class="legend-dot" style="background:#30D158;"></span><strong style="color:#30D158;">Green</strong> = Personal Best (Driver Best)</span>
            <span><span class="legend-dot" style="background:#FFD426;"></span><strong style="color:#FFD426;">Yellow</strong> = Slower than Personal Best</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    q_sessions = load_qatar_timing_sessions()
    if not q_sessions:
        st.info("No local 2026 Qatar GP session timing files found yet.")
    else:
        sel_session_label = st.selectbox("Select 2026 Qatar GP Session", list(q_sessions.keys()), index=len(q_sessions) - 1)
        board_df, valid_laps_df = build_session_timing_data(q_sessions[sel_session_label])

        if board_df.empty:
            st.warning("No valid timed laps recorded in this session yet.")
        else:
            st.markdown("#### Session Leaderboard (Best Lap & Best Sectors per Driver)")
            st.markdown(render_timing_tower_html(board_df, selected_driver=selected_driver), unsafe_allow_html=True)

            st.markdown("")
            drv_options = board_df["driver"].tolist()
            default_idx = drv_options.index(selected_driver) if selected_driver in drv_options else 0
            lap_drv = st.selectbox("Inspect Lap-by-Lap Sector Colors for Driver", drv_options, index=default_idx)

            drv_laps = valid_laps_df[valid_laps_df["driver"] == lap_drv].copy()
            st.markdown(
                render_driver_laps_html(
                    drv_laps,
                    session_best_s1=board_df["best_s1"].min(),
                    session_best_s2=board_df["best_s2"].min(),
                    session_best_s3=board_df["best_s3"].min(),
                    session_best_lap=board_df["best_lap"].min(),
                ),
                unsafe_allow_html=True,
            )

with tab_deg:
    curves_path = metrics_dir / "lusail_degradation_curves.csv"
    if curves_path.exists():
        cdf = pd.read_csv(curves_path)
        st.plotly_chart(plot_degradation_with_ci(cdf, unc_bundle.get("overall_std", 0.45)), use_container_width=True)
        st.info("Degradation curves show predicted fuel-adjusted lap-time slowdown as tyres age, with shaded uncertainty bands. The red dashed line marks Qatar's 27-lap mandatory limit.")
    else:
        st.warning("Run `train_models.py` to generate degradation curves.")

with tab_mc:
    col_a, col_b = st.columns([1.4, 1.0])
    with col_a:
        st.plotly_chart(plot_monte_carlo_distributions(opt_res["sim_matrix"], opt_res["shortlist_labels"]), use_container_width=True)
        st.caption("Further left = faster total race time. Narrower curves = more consistent, lower-risk strategies.")
    with col_b:
        st.subheader("Safety Car Scenario Sensitivity")
        st.caption("Expected total race time (seconds) for the top 3 strategies under different race neutralizations:")
        sc_sens = opt_res["scenario_sensitivity"].pivot(index="strategy", columns="scenario", values="mean_time_s")
        st.dataframe(sc_sens.round(2), use_container_width=True)

with tab_drv:
    st.subheader("Multi-Driver Qatar 2026 Strategy Comparison")
    st.caption("Pre-computed optimal strategies across the top 10 drivers based on FP1/FP2 relative pace offsets.")
    if not q_drv_df.empty:
        disp_drv = q_drv_df.rename(columns={
            "driver": "Driver",
            "team": "Team",
            "rel_pace_offset_s": "Pace Offset (s)",
            "recommended_strategy": "Recommended Strategy",
            "expected_time_min": "Exp. Time (min)",
            "adv_over_2nd_s": "Margin vs 2nd (s)",
            "win_prob_pct": "Win Prob (%)",
        })
        st.dataframe(
            disp_drv[["Driver", "Team", "Pace Offset (s)", "Recommended Strategy", "Exp. Time (min)", "Margin vs 2nd (s)", "Win Prob (%)"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run `scripts/run_qatar_prediction.py` to generate multi-driver Qatar 2026 recommendations.")

with tab_qual:
    q1, q2 = st.columns(2)
    with q1:
        st.subheader("Top Tyre Degradation Drivers (SHAP)")
        shap_path = metrics_dir / "shap_feature_importance.csv"
        if shap_path.exists():
            sdf = pd.read_csv(shap_path).head(10)
            fig_s = px.bar(
                sdf.iloc[::-1],
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                template="plotly_dark",
                title="Top 10 Predictive Features",
            )
            fig_s.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(16,20,28,0.68)", height=360)
            st.plotly_chart(fig_s, use_container_width=True)
        deg_comp_path = metrics_dir / "degradation_model_comparison.csv"
        if deg_comp_path.exists():
            st.subheader("Degradation Model Benchmark")
            st.dataframe(pd.read_csv(deg_comp_path).round(4), use_container_width=True, hide_index=True)
    with q2:
        st.subheader("Data Coverage, Freshness & Limitations")
        st.markdown(
            """
            - **Confirmed Facts:** 2026 Qatar GP schedule (57 laps), Pirelli C1/C2/C3 compounds, 27-lap cumulative tyre-set limit, OpenF1 FP1/FP2 telemetry, and 2023–2026 historical race data.
            - **Model Estimates:** Fuel-adjusted degradation curves, Lusail net pit-loss, calibrated SC probabilities, and Monte Carlo race times.
            - **Current Unknowns:** FP3 & Qualifying sessions (scheduled later on 2026-11-28 UTC) and exact per-car remaining tyre-set mileage histories (handled via Scenarios A/B/C).
            """
        )
        bt_path = metrics_dir / "historical_backtest.csv"
        if bt_path.exists():
            st.subheader("Historical Backtest Summary (Unseen Races)")
            st.dataframe(pd.read_csv(bt_path), use_container_width=True, hide_index=True)
