"""Interactive Plotly bump chart for MAL Top 100/150 anime trajectories."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

try:
    from src.viz_utils import (
        DEFAULT_OUTPUT_DIR,
        DEFAULT_PROCESSED_DIR,
        load_monthly_rankings,
    )
except ImportError:
    from viz_utils import (
        DEFAULT_OUTPUT_DIR,
        DEFAULT_PROCESSED_DIR,
        load_monthly_rankings,
    )

# --- Einstellungen ---
START_DATE = "2010-01-01"  # Diagramm startet erst ab diesem Datum

TOP_N_THRESHOLDS = (5, 10, 15, 25, 40, 75)
DEFAULT_TOP_N = 5
DEFAULT_SELECTED_ALLTIME_N = 5  # Von Anfang an farbig ausgewählte Top-N All-Time

DEFAULT_LINE_WIDTH = 2.6
SELECTED_LINE_WIDTH = 3.2
DIMMED_LINE_WIDTH = 1.2
DIMMED_OPACITY = 0.20
DIMMED_COLOR = "#94a3b8"

SMOOTH_WINDOW_MONTHS = 5  # Ungerade Zahl (z.B. 3, 5, 7); 1 = keine Glättung
SPLINE_SMOOTHING = 0.8    # 0.0–1.3; reduziert gegen Überschwinger an steilen Einstiegen

# Ankerpunkt vor jedem Einstieg / nach jedem Ausstieg:
# None = automatisch knapp unter letztem Rang (max_rank + 1) bzw. niedrigstem Score (min_score - margin)
RANK_ANCHOR_VALUE: float | None = None
SCORE_ANCHOR_VALUE: float | None = None  # z.B. 0.0 setzen, falls Score-Linien bis 0 gehen sollen
SCORE_ANCHOR_MARGIN = 0.10

ALLTIME_RANKING_FILE = DEFAULT_PROCESSED_DIR / "all_time_ranking.parquet"
OUTPUT_FILE = DEFAULT_OUTPUT_DIR / "interactive_bump_chart.html"
CHART_DIV_ID = "mal-bump-chart"


def _format_score(val: float | None) -> str:
    return f"{val:.2f}" if pd.notna(val) else "N/A"


def _format_members(val: float | None) -> str:
    return f"{int(val):,}" if pd.notna(val) else "N/A"


def smooth_series(values: list[float | None], window: int) -> list[float | None]:
    """Apply a centered rolling mean while preserving gaps (None)."""
    if window <= 1:
        return list(values)
    s = pd.Series(values, dtype="float64")
    smoothed = s.rolling(window=window, center=True, min_periods=1).mean()
    return [
        round(float(val), 3) if pd.notna(orig) and pd.notna(val) else None
        for orig, val in zip(s, smoothed)
    ]


def add_edge_anchors(
    values: list[float | None], anchor_value: float
) -> list[float | None]:
    """Set one anchor point directly before each entry and after each exit."""
    n = len(values)
    out = list(values)
    for i in range(n):
        if values[i] is not None:
            continue
        has_next = i + 1 < n and values[i + 1] is not None
        has_prev = i - 1 >= 0 and values[i - 1] is not None
        if has_next or has_prev:
            out[i] = anchor_value
    return out


def load_alltime_ranking(alltime_path: Path | None = None) -> pd.DataFrame:
    """Load the precomputed all-time dominance ranking Parquet file."""
    resolved = alltime_path or ALLTIME_RANKING_FILE
    if not resolved.exists():
        raise FileNotFoundError(
            f"All-time ranking file not found: {resolved}. "
            "Please run src/calc_alltime.py first."
        )
    alltime_df = pd.read_parquet(resolved)
    required = {
        "all_time_rank",
        "mal_id",
        "title",
        "all_time_score",
        "classic_score",
        "first_seen",
        "months_since_debut",
        "months_in_top_max",
        "best_rank",
    }
    missing = required - set(alltime_df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {resolved}: {sorted(missing)}"
        )
    return alltime_df.sort_values("all_time_rank", kind="mergesort").reset_index(drop=True)


def build_figure(
    df: pd.DataFrame, alltime_df: pd.DataFrame
) -> tuple[go.Figure, list[dict[str, object]], int, float, float]:
    """Build the interactive Plotly bump chart with ALL shows, smoothing, and Rank/Score anchors."""
    df = df[df["month_date"] >= pd.Timestamp(START_DATE)].copy()
    if df.empty:
        raise ValueError(f"No ranking entries found on or after {START_DATE}.")

    all_months = pd.DatetimeIndex(sorted(df["month_date"].unique()))
    month_to_idx = {m: idx for idx, m in enumerate(all_months)}
    n_months = len(all_months)

    max_rank_in_data = int(df["rank"].max())
    bottom_rank = (
        float(RANK_ANCHOR_VALUE)
        if RANK_ANCHOR_VALUE is not None
        else float(max_rank_in_data + 1)
    )

    valid_scores = df["score"].dropna()
    min_score_in_data = float(valid_scores.min()) if not valid_scores.empty else 0.0
    bottom_score = (
        float(SCORE_ANCHOR_VALUE)
        if SCORE_ANCHOR_VALUE is not None
        else round(min_score_in_data - SCORE_ANCHOR_MARGIN, 2)
    )

    alltime_by_id = alltime_df.set_index("mal_id")
    sub_by_id = {int(mal_id): group for mal_id, group in df.groupby("mal_id")}

    ordered_ids: list[int] = [
        int(mid) for mid in alltime_df["mal_id"].tolist() if int(mid) in sub_by_id
    ]
    ranked_set = set(ordered_ids)
    extra_ids = [
        mid
        for mid in sorted(
            sub_by_id.keys(),
            key=lambda m: (
                int(sub_by_id[m]["rank"].min()),
                str(sub_by_id[m]["canonical_title"].iloc[0]),
            ),
        )
        if mid not in ranked_set
    ]
    ordered_ids.extend(extra_ids)

    palette = pc.qualitative.Dark24 + pc.qualitative.Alphabet + pc.qualitative.Light24
    fig = go.Figure()

    trace_best_ranks: list[int] = []
    all_rank_series: list[list[float | None]] = []
    all_score_series: list[list[float | None]] = []
    trace_meta: list[dict[str, object]] = []

    for trace_idx, mal_id in enumerate(ordered_ids):
        group = sub_by_id[mal_id]
        has_alltime = mal_id in alltime_by_id.index

        if has_alltime:
            row = alltime_by_id.loc[mal_id]
            all_time_rank = int(row["all_time_rank"])
            title = str(row["title"])
            months_since_debut = int(row["months_since_debut"])
            all_time_score = round(float(row["all_time_score"]), 2)
            classic_score = round(float(row["classic_score"]), 2)
            first_seen_str = pd.to_datetime(row["first_seen"]).strftime("%Y-%m")
            months_in_top_max = int(row["months_in_top_max"])
            best_rank = int(row["best_rank"])
        else:
            all_time_rank = 10_000 + trace_idx
            title = str(group["canonical_title"].iloc[0])
            months_since_debut = int(len(group))
            all_time_score = None
            classic_score = None
            first_seen_str = pd.to_datetime(group["month_date"].min()).strftime("%Y-%m")
            months_in_top_max = int((group["rank"] <= 100).sum())
            best_rank = int(group["rank"].min())

        months_since_str = str(months_since_debut)

        ranks: list[float | None] = [None] * n_months
        scores: list[float | None] = [None] * n_months
        customdata: list[list[str]] = [
            [
                m.strftime("%Y-%m-%d"),
                title,
                "N/A",
                "N/A",
                "N/A",
                months_since_str,
            ]
            for m in all_months
        ]

        for rec in group.itertuples(index=False):
            pos = month_to_idx[rec.month_date]
            rank_val = int(rec.rank)
            score_val = float(rec.score) if pd.notna(rec.score) else None
            ranks[pos] = float(rank_val)
            scores[pos] = score_val
            customdata[pos] = [
                rec.snapshot_date.strftime("%Y-%m-%d"),
                title,
                f"#{rank_val}",
                _format_score(rec.score),
                _format_members(rec.members),
                months_since_str,
            ]

        plot_ranks = smooth_series(ranks, SMOOTH_WINDOW_MONTHS)
        plot_ranks = add_edge_anchors(plot_ranks, bottom_rank)

        plot_scores = smooth_series(scores, SMOOTH_WINDOW_MONTHS)
        plot_scores = add_edge_anchors(plot_scores, bottom_score)

        for idx in range(n_months):
            if ranks[idx] is None:
                if plot_ranks[idx] is not None:
                    customdata[idx][2] = f"> #{max_rank_in_data} (nicht in Liste)"
                if plot_scores[idx] is not None:
                    if SCORE_ANCHOR_VALUE is None:
                        customdata[idx][3] = f"< {min_score_in_data:.2f} (nicht in Liste)"
                    else:
                        customdata[idx][3] = f"{bottom_score:.2f} (Anker)"
            elif scores[idx] is None and plot_scores[idx] is not None:
                customdata[idx][3] = f"{bottom_score:.2f} (kein Score / Anker)"

        color = palette[trace_idx % len(palette)]
        is_in_default_top = best_rank <= DEFAULT_TOP_N
        is_default_selected = all_time_rank <= DEFAULT_SELECTED_ALLTIME_N

        fig.add_trace(
            go.Scatter(
                x=all_months,
                y=plot_ranks,
                name=title,
                mode="lines",
                line=dict(
                    width=DEFAULT_LINE_WIDTH if is_default_selected else DIMMED_LINE_WIDTH,
                    color=color if is_default_selected else DIMMED_COLOR,
                    shape="spline",
                    smoothing=SPLINE_SMOOTHING,
                ),
                opacity=1.0 if is_default_selected else DIMMED_OPACITY,
                connectgaps=False,
                visible=True if is_in_default_top else False,
                showlegend=is_in_default_top,
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[1]}</b><br>"
                    "Datum: %{customdata[0]}<br>"
                    "Rang: %{customdata[2]}<br>"
                    "Score: %{customdata[3]}<br>"
                    "Members: %{customdata[4]}<br>"
                    "Monate seit Einstieg: %{customdata[5]}"
                    "<extra></extra>"
                ),
            )
        )
        trace_best_ranks.append(best_rank)
        all_rank_series.append(plot_ranks)
        all_score_series.append(plot_scores)
        trace_meta.append(
            {
                "trace_idx": len(trace_meta),
                "mal_id": mal_id,
                "title": title,
                "color": color,
                "all_time_rank": all_time_rank if has_alltime else None,
                "all_time_score": all_time_score,
                "classic_score": classic_score,
                "first_seen": first_seen_str,
                "months_since_debut": months_since_debut,
                "months_in_top_max": months_in_top_max,
                "best_rank": best_rank,
                "default_selected": is_default_selected,
            }
        )

    top_n_buttons = [
        dict(
            label=f"Top {cutoff}",
            method="update",
            args=[
                {
                    "visible": [
                        True if br <= cutoff else False
                        for br in trace_best_ranks
                    ],
                    "showlegend": [br <= cutoff for br in trace_best_ranks],
                },
                {},
            ],
        )
        for cutoff in TOP_N_THRESHOLDS
    ]
    top_n_buttons.append(
        dict(
            label="Alle anzeigen",
            method="update",
            args=[
                {
                    "visible": [True] * len(trace_best_ranks),
                    "showlegend": [True] * len(trace_best_ranks),
                },
                {},
            ],
        )
    )
    top_n_buttons.append(
        dict(
            label="Alle ausblenden",
            method="update",
            args=[
                {
                    "visible": ["legendonly"] * len(trace_best_ranks),
                    "showlegend": [True] * len(trace_best_ranks),
                },
                {},
            ],
        )
    )

    axis_buttons = [
        dict(
            label="Rank (1st at top)",
            method="update",
            args=[
                {"y": all_rank_series},
                {
                    "yaxis.title.text": "Rank",
                    "yaxis.autorange": False,
                    "yaxis.range": [DEFAULT_TOP_N + 1.5, 0.25],
                },
            ],
        ),
        dict(
            label="Score",
            method="update",
            args=[
                {"y": all_score_series},
                {
                    "yaxis.title.text": "Score",
                    "yaxis.autorange": True,
                    "yaxis.range": None,
                },
            ],
        ),
    ]

    fig.update_layout(
        title=dict(
            text="MAL Top Anime Trajectory (All-Time Dominance Bump Chart)",
            x=0.01,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=20),
        ),
        template="plotly_white",
        hovermode="closest",
        xaxis=dict(title="Snapshot Month", showgrid=True),
        yaxis=dict(
            title=dict(text="Rank"),
            autorange=False,
            range=[DEFAULT_TOP_N + 1.5, 0.25],
            showgrid=True,
        ),
        legend=dict(
            title="Shows (Klick = Highlight an/aus)",
            itemsizing="constant",
            traceorder="normal",
        ),
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                active=TOP_N_THRESHOLDS.index(DEFAULT_TOP_N),
                showactive=True,
                x=0.01,
                xanchor="left",
                y=1.11,
                yanchor="top",
                buttons=top_n_buttons,
            ),
            dict(
                type="dropdown",
                direction="down",
                active=0,
                showactive=True,
                x=0.19,
                xanchor="left",
                y=1.11,
                yanchor="top",
                buttons=axis_buttons,
            ),
        ],
        margin=dict(t=125, r=40, b=60, l=65),
        height=760,
    )
    return fig, trace_meta, max_rank_in_data, bottom_rank, bottom_score


def render_interactive_html(
    fig: go.Figure,
    trace_meta: list[dict[str, object]],
    max_rank_in_data: int,
) -> str:
    """Wrap the Plotly figure in HTML with Top-5 default selection and greyed background lines."""
    plot_html = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        div_id=CHART_DIV_ID,
    )
    meta_json = json.dumps(trace_meta, ensure_ascii=False)
    thresholds_json = json.dumps(list(TOP_N_THRESHOLDS))

    return f"""<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape("MAL Top Anime – Interactive Bump Chart")}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 18px 24px 28px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .chart-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }}
    .info-box {{
      margin-top: 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 20px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }}
    .info-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .info-title-wrap {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .color-dot {{
      width: 14px;
      height: 14px;
      border-radius: 50%;
      flex-shrink: 0;
      background: #94a3b8;
    }}
    .info-title {{
      font-size: 1.05rem;
      font-weight: 700;
      margin: 0;
    }}
    .info-hint {{
      color: var(--muted);
      font-size: 0.92rem;
      margin: 0;
    }}
    .reset-btn {{
      border: 1px solid var(--border);
      background: #f1f5f9;
      color: var(--text);
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .reset-btn:hover {{
      background: #e2e8f0;
    }}
    .stats-grid {{
      margin-top: 14px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
      gap: 10px;
    }}
    .stat-item {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
    }}
    .stat-label {{
      font-size: 0.76rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .stat-value {{
      margin-top: 2px;
      font-size: 1rem;
      font-weight: 700;
    }}
    .snapshot-bar {{
      margin-top: 10px;
      font-size: 0.9rem;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <div class="chart-card">
    {plot_html}
  </div>

  <section id="click-info-box" class="info-box" aria-live="polite">
    <div class="info-header">
      <div class="info-title-wrap">
        <span id="info-dot" class="color-dot"></span>
        <h2 id="info-title" class="info-title">Top 5 All-Time ausgewählt</h2>
      </div>
      <button id="reset-focus-btn" class="reset-btn" type="button">Auf Top 5 zurücksetzen</button>
    </div>
    <p id="info-empty-hint" class="info-hint" style="margin-top: 8px;">
      Klicke auf eine Linie oder einen Legendeneintrag, um eine Show farbig hervorzuheben oder wieder auszugrauen.
    </p>
    <div id="info-stats" class="stats-grid" hidden></div>
    <div id="info-snapshot" class="snapshot-bar" hidden></div>
  </section>

  <script>
    (function () {{
      const gd = document.getElementById("{CHART_DIV_ID}");
      const TRACE_META = {meta_json};
      const TOP_N_THRESHOLDS = {thresholds_json};
      const MAX_RANK_IN_DATA = {max_rank_in_data};
      const DEFAULT_WIDTH = {DEFAULT_LINE_WIDTH};
      const SELECTED_WIDTH = {SELECTED_LINE_WIDTH};
      const DIMMED_WIDTH = {DIMMED_LINE_WIDTH};
      const DIMMED_OPACITY = {DIMMED_OPACITY};
      const DIMMED_COLOR = "{DIMMED_COLOR}";

      let currentTopN = {DEFAULT_TOP_N};
      let currentAxisMode = "rank";

      const selectedSet = new Set(
        TRACE_META.filter(m => m.default_selected).map(m => m.trace_idx)
      );
      let activeInfoIdx = null;
      let clickedSnapshot = null;

      const infoDot = document.getElementById("info-dot");
      const infoTitle = document.getElementById("info-title");
      const infoHint = document.getElementById("info-empty-hint");
      const infoStats = document.getElementById("info-stats");
      const infoSnapshot = document.getElementById("info-snapshot");
      const resetBtn = document.getElementById("reset-focus-btn");

      function escapeHtml(str) {{
        return String(str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");
      }}

      function renderInfoBox() {{
        if (activeInfoIdx === null || !TRACE_META[activeInfoIdx]) {{
          infoDot.style.background = "#94a3b8";
          infoTitle.textContent = selectedSet.size + " Show(s) ausgewählt";
          infoHint.hidden = false;
          infoStats.hidden = true;
          infoStats.innerHTML = "";
          infoSnapshot.hidden = true;
          infoSnapshot.textContent = "";
          return;
        }}

        const meta = TRACE_META[activeInfoIdx];
        infoDot.style.background = meta.color;
        infoTitle.textContent = meta.title;
        infoHint.hidden = true;

        const stats = [
          ["All-Time-Score", meta.all_time_score !== null ? meta.all_time_score.toFixed(2) : "—"],
          ["Classic Score", meta.classic_score !== null ? meta.classic_score.toFixed(2) : "—"],
          ["Monate seit Einstieg", String(meta.months_since_debut)],
          ["Monate in Top 100", String(meta.months_in_top_max)],
          ["Bester Rang", "#" + meta.best_rank],
          ["Erster Monat", meta.first_seen],
        ];

        infoStats.innerHTML = stats
          .map(function (pair) {{
            return (
              '<div class="stat-item">' +
              '<div class="stat-label">' + escapeHtml(pair[0]) + "</div>" +
              '<div class="stat-value">' + escapeHtml(pair[1]) + "</div>" +
              "</div>"
            );
          }})
          .join("");
        infoStats.hidden = false;

        if (clickedSnapshot) {{
          infoSnapshot.textContent =
            "Ausgewählter Monat: " +
            clickedSnapshot.date +
            " | Rang: " +
            clickedSnapshot.rank +
            " | Score: " +
            clickedSnapshot.score +
            " | Members: " +
            clickedSnapshot.members;
          infoSnapshot.hidden = false;
        }} else {{
          infoSnapshot.hidden = true;
        }}
      }}

      function applyStyling() {{
        const count = TRACE_META.length;
        const opacities = [];
        const widths = [];
        const colors = [];

        for (let i = 0; i < count; i++) {{
          if (selectedSet.has(i)) {{
            opacities.push(1.0);
            widths.push(i === activeInfoIdx ? SELECTED_WIDTH : DEFAULT_WIDTH);
            colors.push(TRACE_META[i].color);
          }} else {{
            opacities.push(DIMMED_OPACITY);
            widths.push(DIMMED_WIDTH);
            colors.push(DIMMED_COLOR);
          }}
        }}

        Plotly.restyle(gd, {{
          opacity: opacities,
          "line.width": widths,
          "line.color": colors,
        }});
      }}

      function syncAxisRange() {{
        if (currentAxisMode === "rank") {{
          const maxY = currentTopN === null ? MAX_RANK_IN_DATA + 2 : currentTopN + 1.5;
          Plotly.relayout(gd, {{
            "yaxis.title.text": "Rank",
            "yaxis.autorange": false,
            "yaxis.range": [maxY, 0.25],
          }});
        }} else {{
          Plotly.relayout(gd, {{
            "yaxis.title.text": "Score",
            "yaxis.autorange": true,
            "yaxis.range": null,
          }});
        }}
      }}

      function toggleTrace(traceIdx, snapshotData) {{
        if (selectedSet.has(traceIdx)) {{
          selectedSet.delete(traceIdx);
          if (activeInfoIdx === traceIdx) {{
            activeInfoIdx = null;
            clickedSnapshot = null;
          }}
        }} else {{
          selectedSet.add(traceIdx);
          activeInfoIdx = traceIdx;
          clickedSnapshot = snapshotData || null;
        }}
        applyStyling();
        renderInfoBox();
      }}

      function resetToDefault() {{
        selectedSet.clear();
        TRACE_META.forEach(function (m) {{
          if (m.default_selected) {{
            selectedSet.add(m.trace_idx);
          }}
        }});
        activeInfoIdx = null;
        clickedSnapshot = null;
        applyStyling();
        renderInfoBox();
      }}

      gd.on("plotly_click", function (eventData) {{
        if (!eventData || !eventData.points || !eventData.points.length) {{
          return;
        }}
        const pt = eventData.points[0];
        const cd = pt.customdata || [];
        const snapshot = cd.length >= 5
          ? {{
              date: cd[0],
              rank: cd[2],
              score: cd[3],
              members: cd[4],
            }}
          : null;
        toggleTrace(pt.curveNumber, snapshot);
      }});

      gd.on("plotly_legendclick", function (eventData) {{
        if (eventData && typeof eventData.curveNumber === "number") {{
          toggleTrace(eventData.curveNumber, null);
        }}
        return false;
      }});

      gd.on("plotly_buttonclicked", function (eventData) {{
        const label = eventData && eventData.button ? String(eventData.button.label) : "";
        let needsAxisSync = false;

        if (label.startsWith("Top ")) {{
          const parsed = parseInt(label.replace("Top ", ""), 10);
          if (TOP_N_THRESHOLDS.includes(parsed)) {{
            currentTopN = parsed;
            needsAxisSync = true;
          }}
        }} else if (label === "Alle anzeigen") {{
          currentTopN = null;
          needsAxisSync = true;
        }} else if (label.startsWith("Rank")) {{
          currentAxisMode = "rank";
          needsAxisSync = true;
        }} else if (label === "Score") {{
          currentAxisMode = "score";
          needsAxisSync = true;
        }}

        setTimeout(function () {{
          if (needsAxisSync) {{
            syncAxisRange();
          }}
          applyStyling();
          renderInfoBox();
        }}, 0);
      }});

      resetBtn.addEventListener("click", resetToDefault);
      document.addEventListener("keydown", function (ev) {{
        if (ev.key === "Escape") {{
          resetToDefault();
        }}
      }});
    }})();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the interactive bump chart."""
    parser = argparse.ArgumentParser(
        description="Generate an interactive Plotly bump chart from processed MAL rankings."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help="Destination HTML file path.",
    )
    parser.add_argument(
        "--alltime-input",
        type=Path,
        default=ALLTIME_RANKING_FILE,
        help="Path to all_time_ranking.parquet.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate the interactive bump chart HTML file."""
    args = parse_args()
    df, source_path = load_monthly_rankings()
    alltime_df = load_alltime_ranking(args.alltime_input)
    fig, trace_meta, max_rank_in_data, bottom_rank, bottom_score = build_figure(
        df, alltime_df
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_interactive_html(fig, trace_meta, max_rank_in_data)
    args.output.write_text(html_content, encoding="utf-8")

    print(f"Data source: {source_path}")
    print(f"All-time ranking source: {args.alltime_input}")
    print(f"Start date filter: >= {START_DATE}")
    print(f"Smoothing window: {SMOOTH_WINDOW_MONTHS} months | spline: {SPLINE_SMOOTHING}")
    print(f"Edge anchors -> Rank: {bottom_rank} | Score: {bottom_score}")
    print(f"Total traces (all shows in dataset): {len(fig.data)}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()