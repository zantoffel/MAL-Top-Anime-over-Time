"""Interactive Plotly bump chart for MAL Top 100/150 anime trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

try:
    from src.viz_utils import DEFAULT_OUTPUT_DIR, load_monthly_rankings
except ImportError:
    from viz_utils import DEFAULT_OUTPUT_DIR, load_monthly_rankings

PEAK_THRESHOLDS = (5, 10, 15, 20, 40, 75)
DEFAULT_PEAK = 15
MAX_PEAK = max(PEAK_THRESHOLDS)
OUTPUT_FILE = DEFAULT_OUTPUT_DIR / "interactive_bump_chart.html"


def _format_score(val: float | None) -> str:
    return f"{val:.2f}" if pd.notna(val) else "N/A"


def _format_members(val: float | None) -> str:
    return f"{int(val):,}" if pd.notna(val) else "N/A"


def build_figure(df: pd.DataFrame) -> go.Figure:
    """Build the interactive Plotly bump chart with peak filter and y-axis dropdowns."""
    all_months = pd.DatetimeIndex(sorted(df["month_date"].unique()))
    month_to_idx = {m: idx for idx, m in enumerate(all_months)}
    n_months = len(all_months)

    stats = (
        df.groupby("mal_id", as_index=False)
        .agg(
            peak_rank=("rank", "min"),
            months_present=("month_date", "count"),
            canonical_title=("canonical_title", "first"),
        )
        .sort_values(
            by=["peak_rank", "months_present", "canonical_title"],
            ascending=[True, False, True],
            kind="mergesort",
        )
    )
    eligible = stats[stats["peak_rank"] <= MAX_PEAK].reset_index(drop=True)

    palette = pc.qualitative.Dark24 + pc.qualitative.Alphabet + pc.qualitative.Light24
    fig = go.Figure()

    trace_peaks: list[int] = []
    all_rank_series: list[list[int | None]] = []
    all_score_series: list[list[float | None]] = []

    sub_by_id = {
        int(mal_id): group
        for mal_id, group in df[df["mal_id"].isin(eligible["mal_id"])].groupby("mal_id")
    }

    for trace_idx, row in enumerate(eligible.itertuples(index=False)):
        mal_id = int(row.mal_id)
        peak_rank = int(row.peak_rank)
        title = str(row.canonical_title)
        group = sub_by_id[mal_id]

        ranks: list[int | None] = [None] * n_months
        scores: list[float | None] = [None] * n_months
        customdata: list[list[str]] = [
            [m.strftime("%Y-%m-%d"), title, "N/A", "N/A", "N/A"]
            for m in all_months
        ]

        for rec in group.itertuples(index=False):
            pos = month_to_idx[rec.month_date]
            rank_val = int(rec.rank)
            score_val = float(rec.score) if pd.notna(rec.score) else None
            ranks[pos] = rank_val
            scores[pos] = score_val
            customdata[pos] = [
                rec.snapshot_date.strftime("%Y-%m-%d"),
                title,
                f"#{rank_val}",
                _format_score(rec.score),
                _format_members(rec.members),
            ]

        color = palette[trace_idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=all_months,
                y=ranks,
                name=title,
                mode="lines+markers",
                line=dict(width=1.8, color=color),
                marker=dict(size=4, color=color),
                connectgaps=False,
                visible=(peak_rank <= DEFAULT_PEAK),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[1]}</b><br>"
                    "Date: %{customdata[0]}<br>"
                    "Rank: %{customdata[2]}<br>"
                    "Score: %{customdata[3]}<br>"
                    "Members: %{customdata[4]}"
                    "<extra></extra>"
                ),
            )
        )
        trace_peaks.append(peak_rank)
        all_rank_series.append(ranks)
        all_score_series.append(scores)

    peak_buttons = [
        dict(
            label=f"Peak Top {cutoff}",
            method="restyle",
            args=[{"visible": [peak <= cutoff for peak in trace_peaks]}],
        )
        for cutoff in PEAK_THRESHOLDS
    ]

    axis_buttons = [
        dict(
            label="Rank (1st at top)",
            method="update",
            args=[
                {"y": all_rank_series},
                {
                    "yaxis.title.text": "Rank",
                    "yaxis.autorange": "reversed",
                    "yaxis.range": None,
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
            text="MAL Top Anime Trajectory (Interactive Bump Chart)",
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
            autorange="reversed",
            showgrid=True,
        ),
        legend=dict(
            title="Anime (latest title)",
            itemsizing="constant",
        ),
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                active=PEAK_THRESHOLDS.index(DEFAULT_PEAK),
                showactive=True,
                x=0.01,
                xanchor="left",
                y=1.11,
                yanchor="top",
                buttons=peak_buttons,
            ),
            dict(
                type="dropdown",
                direction="down",
                active=0,
                showactive=True,
                x=0.20,
                xanchor="left",
                y=1.11,
                yanchor="top",
                buttons=axis_buttons,
            ),
        ],
        margin=dict(t=125, r=40, b=60, l=65),
        height=760,
    )
    return fig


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
    return parser.parse_args()


def main() -> None:
    """Generate the interactive bump chart HTML file."""
    args = parse_args()
    df, source_path = load_monthly_rankings()
    fig = build_figure(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(args.output, include_plotlyjs="cdn")

    print(f"Data source: {source_path}")
    print(f"Chart traces (Peak <= {MAX_PEAK}): {len(fig.data)}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

