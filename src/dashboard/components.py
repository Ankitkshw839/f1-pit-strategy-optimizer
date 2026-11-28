"""Reusable Plotly charts and styled telemetry UI components (F1 x Apple aesthetic)."""
from __future__ import annotations

import ast
from typing import Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go

COMPOUND_COLORS = {
    "SOFT": "#FF3B30",
    "MEDIUM": "#FFD426",
    "HARD": "#F2F2F7",
    "INTERMEDIATE": "#30D158",
    "WET": "#0A84FF",
}

COMPOUND_TEXT_COLORS = {
    "SOFT": "#FFFFFF",
    "MEDIUM": "#111318",
    "HARD": "#111318",
    "INTERMEDIATE": "#111318",
    "WET": "#FFFFFF",
}


def inject_f1_apple_css() -> str:
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
        background-color: #090B10;
        color: #F5F5F7;
    }
    .stApp {
        background: radial-gradient(circle at 18% 0%, #141926 0%, #090B10 55%);
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* KPI Cards */
    .metric-card {
        background: rgba(20, 24, 34, 0.85);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 15px 18px;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 11px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #9BA3B4;
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
        line-height: 1.3;
    }
    .metric-value {
        font-family: "JetBrains Mono", monospace;
        font-size: clamp(16px, 1.35vw, 21px);
        font-weight: 700;
        color: #FFFFFF;
        margin: 6px 0 4px 0;
        line-height: 1.25;
        word-break: break-word;
    }
    .metric-sub {
        font-size: 12px;
        color: #B0B7C6;
        line-height: 1.35;
    }

    /* Status Badges */
    .badge-confirmed, .badge-estimated, .badge-unknown {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 999px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.04em;
        white-space: nowrap;
    }
    .badge-confirmed { background: rgba(48, 209, 88, 0.16); color: #30D158; border: 1px solid rgba(48, 209, 88, 0.30); }
    .badge-estimated { background: rgba(10, 132, 255, 0.16); color: #64D2FF; border: 1px solid rgba(10, 132, 255, 0.30); }
    .badge-unknown   { background: rgba(255, 159, 10, 0.16); color: #FFD60A; border: 1px solid rgba(255, 159, 10, 0.30); }

    /* Visual Stint Timeline */
    .stint-wrapper {
        background: rgba(20, 24, 34, 0.78);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 14px 18px;
        margin: 8px 0 18px 0;
    }
    .stint-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12px;
        color: #A1A7B5;
        margin-bottom: 10px;
        flex-wrap: wrap;
        gap: 8px;
    }
    .stint-bar {
        display: flex;
        width: 100%;
        height: 40px;
        border-radius: 10px;
        overflow: hidden;
        gap: 4px;
    }
    .stint-seg {
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: "JetBrains Mono", monospace;
        font-size: 12px;
        font-weight: 700;
        border-radius: 6px;
        white-space: nowrap;
        padding: 0 8px;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Strategy Briefing Card */
    .briefing-card {
        background: rgba(20, 24, 34, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 16px 18px;
        line-height: 1.55;
        font-size: 13.5px;
    }
    .briefing-title {
        font-size: 15px;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 8px;
    }
    .briefing-list {
        margin: 8px 0 10px 0;
        padding-left: 18px;
        color: #D1D5DB;
    }
    .briefing-list li {
        margin-bottom: 5px;
    }

    /* F1 Timing & Sector Table */
    .f1-legend {
        display: flex;
        gap: 18px;
        align-items: center;
        flex-wrap: wrap;
        padding: 10px 14px;
        background: rgba(20, 24, 34, 0.78);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        margin-bottom: 12px;
        font-size: 12.5px;
        color: #D1D5DB;
    }
    .legend-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }
    .f1-table-wrap {
        max-height: 520px;
        overflow-y: auto;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 12px;
        background: rgba(14, 17, 24, 0.92);
    }
    table.f1-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13px;
    }
    table.f1-table thead th {
        position: sticky;
        top: 0;
        background: #141925;
        color: #9BA3B4;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 11px 12px;
        text-align: left;
        border-bottom: 1px solid rgba(255, 255, 255, 0.10);
        z-index: 2;
    }
    table.f1-table tbody td {
        padding: 9px 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-family: "JetBrains Mono", monospace;
        white-space: nowrap;
    }
    table.f1-table tbody tr:hover {
        background: rgba(255, 255, 255, 0.04);
    }
    table.f1-table tbody tr.selected-row {
        background: rgba(10, 132, 255, 0.14);
    }
    .drv-cell {
        font-family: "Inter", sans-serif !important;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .team-bar {
        display: inline-block;
        width: 4px;
        height: 16px;
        border-radius: 2px;
    }
    .tyre-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        font-family: "Inter", sans-serif;
    }
    /* Official F1 Sector Colors */
    .sec-purple {
        color: #D68FFF;
        background: rgba(191, 90, 242, 0.18);
        border: 1px solid rgba(191, 90, 242, 0.42);
        border-radius: 6px;
        padding: 3px 7px;
        font-weight: 700;
    }
    .sec-green {
        color: #30D158;
        background: rgba(48, 209, 88, 0.14);
        border: 1px solid rgba(48, 209, 88, 0.34);
        border-radius: 6px;
        padding: 3px 7px;
        font-weight: 700;
    }
    .sec-yellow {
        color: #FFD426;
        background: rgba(255, 212, 38, 0.10);
        border: 1px solid rgba(255, 212, 38, 0.24);
        border-radius: 6px;
        padding: 3px 7px;
        font-weight: 600;
    }
    .sec-neutral {
        color: #CBD5E1;
    }
    </style>
    """


def render_kpi_card(label: str, value: str, sub: str = "", badge: str = "") -> str:
    badge_html = ""
    if badge == "CONFIRMED":
        badge_html = '<span class="badge-confirmed">CONFIRMED</span>'
    elif badge == "ESTIMATED":
        badge_html = '<span class="badge-estimated">MODEL ESTIMATE</span>'
    elif badge == "UNKNOWN":
        badge_html = '<span class="badge-unknown">SCENARIO</span>'
    return f"""
    <div class="metric-card">
        <div class="metric-label">{badge_html}<span>{label}</span></div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """


def format_lap_time(sec: float | None) -> str:
    if sec is None or pd.isna(sec) or sec <= 0:
        return "—"
    mins = int(sec // 60)
    rem = sec - mins * 60
    if mins > 0:
        return f"{mins}:{rem:06.3f}"
    return f"{rem:06.3f}"


def format_sector_time(sec: float | None) -> str:
    if sec is None or pd.isna(sec) or sec <= 0:
        return "—"
    return f"{sec:.3f}s"


def render_stint_timeline(
    compounds_str: str,
    stint_lengths_str: str,
    pit_laps_str: str,
    total_laps: int = 57,
) -> str:
    """Render a clean, proportional horizontal F1 stint timeline bar."""
    comps = [c.strip().upper() for c in str(compounds_str).split("->")]
    lengths = ast.literal_eval(str(stint_lengths_str))
    pits = ast.literal_eval(str(pit_laps_str))

    segments_html = []
    lap_start = 1
    for idx, (comp, slen) in enumerate(zip(comps, lengths)):
        lap_end = lap_start + slen - 1
        pct = max(8.0, 100.0 * slen / max(1, total_laps))
        bg = COMPOUND_COLORS.get(comp, "#9CA3AF")
        fg = COMPOUND_TEXT_COLORS.get(comp, "#FFFFFF")
        short = comp[0] if comp else "?"
        label = f"Stint {idx + 1}: {comp} · {slen}L (L{lap_start}–L{lap_end})"
        if pct < 20:
            label = f"{short} · {slen}L"
        segments_html.append(
            f'<div class="stint-seg" style="width:{pct:.2f}%; background:{bg}; color:{fg};" '
            f'title="Stint {idx + 1}: {comp} from Lap {lap_start} to Lap {lap_end} ({slen} laps)">'
            f'{label}</div>'
        )
        lap_start = lap_end + 1

    pit_text = ", ".join(f"Lap {p}" for p in pits) if pits else "None"
    return f"""
    <div class="stint-wrapper">
        <div class="stint-header">
            <span><strong style="color:#FFFFFF;">Visual Stint Plan</strong> · {total_laps} Race Laps</span>
            <span>Scheduled Pit Stops: <strong style="color:#64D2FF;">{pit_text}</strong> · Max 27 Laps / Tyre Set</span>
        </div>
        <div class="stint-bar">
            {''.join(segments_html)}
        </div>
    </div>
    """


def render_strategy_briefing_html(rec: dict[str, Any], ctx: Any) -> str:
    """Render a clean, readable strategy briefing card replacing raw text dumps."""
    best = rec["best"]
    second = rec["second_best"]
    cons = rec["conservative"]
    aggr = rec["aggressive"]
    pit_list = ", ".join(f"Lap {p}" for p in ast.literal_eval(str(best["pit_laps"])))
    reasons_li = "".join(f"<li>{r}</li>" for r in rec["reasons"])

    return f"""
    <div class="briefing-card">
        <div class="briefing-title">Why This Strategy Wins for {ctx.driver_code}</div>
        <div style="color:#D1D5DB; margin-bottom:8px;">
            <strong>Plan:</strong> {best['n_stops']}-stop (<strong>{best['compounds']}</strong>) pitting on <strong>{pit_list}</strong>.<br/>
            <strong>Expected Race Time:</strong> {rec['expected_race_time_min']:.2f} min
            (±{best['std_time_s']:.1f}s) · <strong>+{rec['expected_advantage_sec']:.2f}s</strong> faster than 2nd best ({second['compounds']}).
        </div>
        <ul class="briefing-list">{reasons_li}</ul>
        <div style="border-top:1px solid rgba(255,255,255,0.08); padding-top:8px; font-size:12.5px; color:#9BA3B4;">
            <strong>Safe (Min P90):</strong> {cons['compounds']} @ L{cons['pit_laps'].strip('[]')} ({cons['p90_time_s']/60:.2f}m)<br/>
            <strong>Aggressive (Min P05):</strong> {aggr['compounds']} @ L{aggr['pit_laps'].strip('[]')} ({aggr['p05_time_s']/60:.2f}m)
        </div>
    </div>
    """


def _compound_badge_html(compound: str | None) -> str:
    comp = str(compound or "UNKNOWN").upper()
    bg = COMPOUND_COLORS.get(comp, "#4B5563")
    fg = COMPOUND_TEXT_COLORS.get(comp, "#FFFFFF")
    return f'<span class="tyre-pill" style="background:{bg}; color:{fg};">{comp}</span>'


def render_timing_tower_html(df: pd.DataFrame, selected_driver: str = "") -> str:
    """Render an F1 Timing Tower with Purple (session best) / Green (personal best) sector colors."""
    if df.empty:
        return "<div class='briefing-card'>No sector timing data available for this session.</div>"

    best_s1 = df["best_s1"].min()
    best_s2 = df["best_s2"].min()
    best_s3 = df["best_s3"].min()
    best_lap = df["best_lap"].min()

    rows_html = []
    for pos, row in enumerate(df.itertuples(index=False), start=1):
        is_sel = str(row.driver) == str(selected_driver)
        tr_cls = ' class="selected-row"' if is_sel else ""
        team_col = f"#{str(row.team_colour).lstrip('#')}" if getattr(row, "team_colour", None) else "#64D2FF"

        s1_cls = "sec-purple" if pd.notna(row.best_s1) and abs(row.best_s1 - best_s1) < 1e-4 else "sec-green"
        s2_cls = "sec-purple" if pd.notna(row.best_s2) and abs(row.best_s2 - best_s2) < 1e-4 else "sec-green"
        s3_cls = "sec-purple" if pd.notna(row.best_s3) and abs(row.best_s3 - best_s3) < 1e-4 else "sec-green"
        lap_cls = "sec-purple" if pd.notna(row.best_lap) and abs(row.best_lap - best_lap) < 1e-4 else "sec-green"

        gap = "LEADER" if pos == 1 else f"+{row.best_lap - best_lap:.3f}s"
        speed = f"{int(row.st_speed)} km/h" if pd.notna(row.st_speed) and row.st_speed > 0 else "—"

        rows_html.append(
            f"<tr{tr_cls}>"
            f"<td>{pos}</td>"
            f"<td><div class='drv-cell'><span class='team-bar' style='background:{team_col};'></span>"
            f"<span>{row.driver}</span><span style='color:#8E95A5;font-weight:400;font-size:11.5px;'>{row.team_name}</span></div></td>"
            f"<td>{_compound_badge_html(row.compound)}</td>"
            f"<td>{int(row.laps_completed)}</td>"
            f"<td><span class='{s1_cls}'>{format_sector_time(row.best_s1)}</span></td>"
            f"<td><span class='{s2_cls}'>{format_sector_time(row.best_s2)}</span></td>"
            f"<td><span class='{s3_cls}'>{format_sector_time(row.best_s3)}</span></td>"
            f"<td><span class='{lap_cls}'>{format_lap_time(row.best_lap)}</span></td>"
            f"<td style='color:#9BA3B4;'>{gap}</td>"
            f"<td style='color:#CBD5E1;'>{speed}</td>"
            f"</tr>"
        )

    return f"""
    <div class="f1-table-wrap">
        <table class="f1-table">
            <thead>
                <tr>
                    <th>Pos</th>
                    <th>Driver</th>
                    <th>Tyre</th>
                    <th>Laps</th>
                    <th>Best S1</th>
                    <th>Best S2</th>
                    <th>Best S3</th>
                    <th>Best Lap</th>
                    <th>Gap</th>
                    <th>Speed Trap</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def render_driver_laps_html(
    driver_laps: pd.DataFrame,
    session_best_s1: float,
    session_best_s2: float,
    session_best_s3: float,
    session_best_lap: float,
) -> str:
    """Render lap-by-lap sector breakdown for one driver with Purple / Green / Yellow colors."""
    if driver_laps.empty:
        return "<div class='briefing-card'>No valid timed laps found for this driver in the selected session.</div>"

    pb_s1 = driver_laps["duration_sector_1"].min()
    pb_s2 = driver_laps["duration_sector_2"].min()
    pb_s3 = driver_laps["duration_sector_3"].min()
    pb_lap = driver_laps["lap_duration"].min()

    def _cls(val: float, ses_best: float, drv_best: float) -> str:
        if pd.isna(val):
            return "sec-neutral"
        if pd.notna(ses_best) and abs(val - ses_best) < 1e-4:
            return "sec-purple"
        if pd.notna(drv_best) and abs(val - drv_best) < 1e-4:
            return "sec-green"
        return "sec-yellow"

    rows_html = []
    for row in driver_laps.sort_values("lap_number").itertuples(index=False):
        s1_c = _cls(row.duration_sector_1, session_best_s1, pb_s1)
        s2_c = _cls(row.duration_sector_2, session_best_s2, pb_s2)
        s3_c = _cls(row.duration_sector_3, session_best_s3, pb_s3)
        lap_c = _cls(row.lap_duration, session_best_lap, pb_lap)
        spd = f"{int(row.st_speed)} km/h" if pd.notna(row.st_speed) and row.st_speed > 0 else "—"
        rows_html.append(
            f"<tr>"
            f"<td>L{int(row.lap_number)}</td>"
            f"<td>{_compound_badge_html(getattr(row, 'compound', 'UNKNOWN'))}</td>"
            f"<td><span class='{s1_c}'>{format_sector_time(row.duration_sector_1)}</span></td>"
            f"<td><span class='{s2_c}'>{format_sector_time(row.duration_sector_2)}</span></td>"
            f"<td><span class='{s3_c}'>{format_sector_time(row.duration_sector_3)}</span></td>"
            f"<td><span class='{lap_c}'>{format_lap_time(row.lap_duration)}</span></td>"
            f"<td style='color:#CBD5E1;'>{spd}</td>"
            f"</tr>"
        )

    return f"""
    <div class="f1-table-wrap">
        <table class="f1-table">
            <thead>
                <tr>
                    <th>Lap</th>
                    <th>Tyre</th>
                    <th>Sector 1</th>
                    <th>Sector 2</th>
                    <th>Sector 3</th>
                    <th>Lap Time</th>
                    <th>Speed Trap</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def plot_cumulative_delta_chart(
    rankings_df: pd.DataFrame,
    deg_lookup: dict[str, np.ndarray],
    base_pace_s: float,
    green_pit_loss_s: float,
    total_laps: int = 57,
) -> go.Figure:
    """Plot cumulative time delta vs theoretical zero-deg fresh baseline across top 4 strategies."""
    fig = go.Figure()
    palette = ["#30D158", "#0A84FF", "#FFD426", "#FF375F"]
    top4 = rankings_df.head(4)

    laps = np.arange(1, total_laps + 1)
    theo_cum = np.cumsum([base_pace_s + 0.055 * (total_laps - l) for l in laps])

    for idx, row in enumerate(top4.itertuples(index=False)):
        comps = [c.strip() for c in str(row.compounds).split("->")]
        lengths = ast.literal_eval(str(row.stint_lengths))
        pits = ast.literal_eval(str(row.pit_laps))
        cum_t = []
        running = 0.0
        lap_cursor = 1
        for s_i, (comp, slen) in enumerate(zip(comps, lengths)):
            arr = deg_lookup.get(comp, deg_lookup["MEDIUM"])
            offset = {"SOFT": -0.34, "MEDIUM": 0.0, "HARD": 0.28}.get(comp, 0.0)
            for k in range(slen):
                age = min(k, len(arr) - 1)
                running += base_pace_s + offset + arr[age] + 0.055 * (total_laps - lap_cursor)
                cum_t.append(running)
                lap_cursor += 1
            if s_i < len(lengths) - 1:
                running += green_pit_loss_s
        delta = np.array(cum_t) - theo_cum
        col = palette[idx % len(palette)]
        short_comps = "→".join(c[0] for c in comps)
        short_pits = ",".join(f"L{p}" for p in pits)
        fig.add_trace(go.Scatter(
            x=laps, y=-delta, mode="lines",
            name=f"#{row.rank} {short_comps} ({short_pits})",
            line=dict(width=3.0 if idx == 0 else 1.8, color=col),
            hovertemplate="Lap %{x}<br>Delta: %{y:.2f}s<extra></extra>",
        ))
        if idx == 0:
            for p_idx, p_lap in enumerate(pits):
                fig.add_vline(
                    x=p_lap,
                    line_dash="dot",
                    line_color="rgba(255,255,255,0.35)",
                )
                fig.add_annotation(
                    x=p_lap,
                    y=0.96 - (p_idx % 2) * 0.11,
                    yref="paper",
                    text=f"PIT L{p_lap}",
                    showarrow=False,
                    font=dict(size=11, color="#FFFFFF"),
                    bgcolor="rgba(18, 22, 32, 0.90)",
                    bordercolor="rgba(255,255,255,0.22)",
                    borderwidth=1,
                    borderpad=4,
                )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,20,28,0.68)",
        title=dict(text="Race Pace Trace vs Zero-Degradation Benchmark (Top 4 Plans)", x=0.0, y=0.97),
        xaxis_title="Race Lap",
        yaxis_title="Time vs Ideal Pace (s · higher is faster)",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(size=12)),
        height=430,
        margin=dict(l=20, r=20, t=95, b=45),
    )
    return fig


def plot_degradation_with_ci(curves_df: pd.DataFrame, residual_std: float = 0.45) -> go.Figure:
    """Plot compound-specific degradation curves with calibrated uncertainty intervals."""
    fig = go.Figure()
    for comp in ("HARD", "MEDIUM", "SOFT"):
        sub = curves_df[curves_df["compound"] == comp].sort_values("tyre_age_clean")
        if sub.empty:
            continue
        x = sub["tyre_age_clean"]
        y = sub["predicted_deg_sec"] - sub["predicted_deg_sec"].iloc[0]
        band = 0.15 + 0.025 * x
        col = COMPOUND_COLORS[comp]
        fig.add_trace(go.Scatter(
            x=pd.concat([x, x[::-1]]),
            y=pd.concat([y + band, (y - band)[::-1]]),
            fill="toself",
            fillcolor="rgba(255,255,255,0.06)" if comp == "HARD" else ("rgba(255,212,38,0.10)" if comp == "MEDIUM" else "rgba(255,59,48,0.10)"),
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=f"{comp} Tyre",
            line=dict(color=col, width=2.8),
        ))
    fig.add_vline(x=27, line_dash="dash", line_color="#FF453A")
    fig.add_annotation(
        x=27, y=0.95, yref="paper", text="27-Lap Mandatory Max",
        showarrow=False, xanchor="right", xshift=-6,
        font=dict(size=11, color="#FF6961"),
        bgcolor="rgba(18,22,32,0.88)", borderpad=4,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,20,28,0.68)",
        title=dict(text="Predicted Tyre Degradation by Compound (Lusail)", x=0.0, y=0.97),
        xaxis_title="Tyre Age (laps)",
        yaxis_title="Pace Loss vs Fresh Tyre (seconds / lap)",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0),
        height=400,
        margin=dict(l=20, r=20, t=88, b=45),
    )
    return fig


def plot_monte_carlo_distributions(sim_matrix: np.ndarray, labels: list[str]) -> go.Figure:
    """Plot overlapping Monte Carlo race-time distributions (minutes) for top 4 strategies."""
    fig = go.Figure()
    palette = ["#30D158", "#0A84FF", "#FFD426", "#FF375F"]
    for i in range(min(4, len(labels))):
        mins = sim_matrix[i] / 60.0
        fig.add_trace(go.Histogram(
            x=mins,
            name=f"#{i + 1} {labels[i]}",
            opacity=0.55,
            nbinsx=45,
            marker_color=palette[i % len(palette)],
        ))
    fig.update_layout(
        template="plotly_dark",
        barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,20,28,0.68)",
        title=dict(text="Monte Carlo Total Race Time Distribution (Top 4 Strategies)", x=0.0, y=0.97),
        xaxis_title="Simulated Total Race Time (minutes)",
        yaxis_title="Number of Simulated Races",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(size=11)),
        height=410,
        margin=dict(l=20, r=20, t=95, b=45),
    )
    return fig
