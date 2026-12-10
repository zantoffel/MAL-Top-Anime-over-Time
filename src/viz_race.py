"""Configurable Bar Chart Race (MP4 and optional HTML) for MAL Top 100/150 data."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import bar_chart_race as bcr
import bar_chart_race._make_chart as bcr_make_chart
import pandas as pd

try:
    from src.viz_utils import DEFAULT_OUTPUT_DIR, load_monthly_rankings
except ImportError:
    from viz_utils import DEFAULT_OUTPUT_DIR, load_monthly_rankings

METRIC_LABELS = {
    "score": "MAL Score",
    "members": "Members",
}


def _patch_bar_chart_race_for_pandas3() -> None:
    """Replace deprecated fillna(method='ffill') in bar_chart_race 0.1.0 for pandas 3.x."""

    def _prepare_wide_data(
        df: pd.DataFrame,
        orientation: str = "h",
        sort: str = "desc",
        n_bars: int | None = None,
        interpolate_period: bool = False,
        steps_per_period: int = 10,
        compute_ranks: bool = True,
    ):
        if n_bars is None:
            n_bars = df.shape[1]

        df_values = df.reset_index().copy()
        df_values.index = df_values.index * steps_per_period
        new_index = range(df_values.index[-1] + 1)
        df_values = df_values.reindex(new_index).copy()

        if interpolate_period:
            if df_values.iloc[:, 0].dtype.kind == "M":
                first, last = df_values.iloc[[0, -1], 0]
                df_values.iloc[:, 0] = pd.date_range(first, last, periods=len(df_values))
            else:
                df_values.iloc[:, 0] = df_values.iloc[:, 0].interpolate()
        else:
            df_values.iloc[:, 0] = df_values.iloc[:, 0].ffill()

        df_values = df_values.set_index(df_values.columns[0])
        if compute_ranks:
            df_ranks = df_values.rank(axis=1, method="first", ascending=False).clip(
                upper=n_bars + 1
            )
            if (sort == "desc" and orientation == "h") or (
                sort == "asc" and orientation == "v"
            ):
                df_ranks = n_bars + 1 - df_ranks
            df_ranks = df_ranks.interpolate()

        df_values = df_values.interpolate()
        if compute_ranks:
            return df_values, df_ranks
        return df_values

    bcr_make_chart.prepare_wide_data = _prepare_wide_data


def build_wide_dataframe(
    df: pd.DataFrame,
    metric: str,
    start_year: int | None = None,
) -> pd.DataFrame:
    """Pivot monthly rankings into wide format (index=month_date, columns=canonical_title)."""
    filtered = df.copy()
    if start_year is not None:
        filtered = filtered[filtered["month_date"].dt.year >= start_year]
        if filtered.empty:
            raise ValueError(f"No data found from start year {start_year} onward.")

    wide = (
        filtered.pivot_table(
            index="month_date",
            columns="canonical_title",
            values=metric,
            aggfunc="max",
        )
        .sort_index()
        .fillna(0.0)
        .astype(float)
    )
    wide = wide.loc[(wide > 0).any(axis=1)]
    if wide.empty:
        raise ValueError(f"No positive values found for metric '{metric}'.")
    return wide


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the bar chart race."""
    parser = argparse.ArgumentParser(
        description="Render a configurable bar chart race from MAL ranking data."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=15,
        help="Number of bars to display (default: 15).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="score",
        choices=sorted(METRIC_LABELS.keys()),
        help="Sorting and bar metric (default: score).",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=None,
        help="Optional start year for the animation (e.g. 2015).",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Optionally also/alternatively save as an interactive HTML animation.",
    )
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("--top-n must be at least 1.")
    return args


def render_race(
    df_wide: pd.DataFrame,
    output_path: Path,
    top_n: int,
    metric: str,
) -> None:
    """Render a bar chart race animation to MP4 or HTML."""
    _patch_bar_chart_race_for_pandas3()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_label = METRIC_LABELS[metric]
    fig_height = max(5.5, min(11.0, 2.5 + top_n * 0.25))

    # Keep only titles that appear near the top-N cutoff in at least one period
    # to speed up rendering and avoid excessive color-cycling.
    period_ranks = df_wide.rank(axis=1, method="min", ascending=False)
    active_cols = period_ranks.columns[(period_ranks <= top_n + 5).any(axis=0)]
    race_df = df_wide[active_cols].copy()

    bcr.bar_chart_race(
        df=race_df,
        filename=str(output_path),
        orientation="h",
        sort="desc",
        n_bars=top_n,
        fixed_order=False,
        fixed_max=False,
        steps_per_period=8,
        period_length=250,
        period_fmt="%Y-%m",
        figsize=(9, fig_height),
        dpi=144,
        cmap="tab20",
        title=f"MAL Top {top_n} Anime by {metric_label}",
        bar_label_size=8,
        tick_label_size=8,
        filter_column_colors=True,
    )


def print_ffmpeg_install_help() -> None:
    """Print clear installation instructions when ffmpeg is missing."""
    print(
        "Error: 'ffmpeg' was not found in PATH and is required for MP4 export.\n"
        "Installation options:\n"
        "  - Windows (winget):  winget install Gyan.FFmpeg\n"
        "  - Windows (choco):   choco install ffmpeg\n"
        "  - Manual:            https://www.ffmpeg.org/download.html (then add bin/ to PATH)\n"
        "Tip: Pass '--html' to generate an HTML animation without ffmpeg.",
        file=sys.stderr,
    )


def main() -> int:
    """CLI entry point for rendering the MAL bar chart race."""
    args = parse_args()
    df, source_path = load_monthly_rankings()
    df_wide = build_wide_dataframe(df, metric=args.metric, start_year=args.start_year)

    print(f"Data source: {source_path}")
    print(
        f"Time range: {df_wide.index.min():%Y-%m} to {df_wide.index.max():%Y-%m} "
        f"({len(df_wide)} months, {df_wide.shape[1]} titles)"
    )

    mp4_path = DEFAULT_OUTPUT_DIR / f"race_top{args.top_n}_{args.metric}.mp4"
    html_path = DEFAULT_OUTPUT_DIR / f"race_top{args.top_n}_{args.metric}.html"

    ffmpeg_path = shutil.which("ffmpeg")
    rendered_any = False

    if ffmpeg_path:
        print(f"Rendering MP4 with ffmpeg ({ffmpeg_path}): {mp4_path}")
        render_race(df_wide, mp4_path, top_n=args.top_n, metric=args.metric)
        print(f"Saved: {mp4_path}")
        rendered_any = True
    else:
        print_ffmpeg_install_help()

    if args.html:
        print(f"Rendering optional HTML: {html_path}")
        render_race(df_wide, html_path, top_n=args.top_n, metric=args.metric)
        print(f"Saved: {html_path}")
        rendered_any = True

    return 0 if rendered_any else 1


if __name__ == "__main__":
    raise SystemExit(main())

