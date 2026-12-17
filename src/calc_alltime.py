"""Compute Bayesian-adjusted All-Time Dominance rankings from MAL Top 100/150 snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from src.viz_utils import DEFAULT_PROCESSED_DIR, load_monthly_rankings
except ImportError:
    from viz_utils import DEFAULT_PROCESSED_DIR, load_monthly_rankings

START_DATE = "2010-01-01"
PRIOR_MONTHS = 6.0
MIN_MONTH_ENTRIES = 95
TOP_MAX = 100

DEFAULT_PARQUET_OUTPUT = DEFAULT_PROCESSED_DIR / "all_time_ranking.parquet"
DEFAULT_CSV_OUTPUT = DEFAULT_PROCESSED_DIR / "all_time_ranking.csv"


def compute_alltime_ranking(
    df: pd.DataFrame,
    prior_months: float = PRIOR_MONTHS,
    min_month_entries: int = MIN_MONTH_ENTRIES,
    top_max: int = TOP_MAX,
) -> tuple[pd.DataFrame, int]:
    """Compute all-time dominance scores across complete monthly snapshots."""
    df = df[df["month_date"] >= pd.Timestamp(START_DATE)].copy()
    month_counts = df.groupby("month_date").size()
    complete_months = sorted(month_counts[month_counts >= min_month_entries].index)
    total_complete_months = len(complete_months)
    if total_complete_months == 0:
        raise ValueError(
            f"No complete snapshot months with >= {min_month_entries} entries found."
        )

    month_to_pos = {month: idx for idx, month in enumerate(complete_months)}
    complete_df = df[df["month_date"].isin(month_to_pos)].copy()
    complete_df["points"] = (top_max + 1 - complete_df["rank"]).clip(lower=0).astype(float)
    complete_df["in_top_max"] = complete_df["rank"] <= top_max

    grouped = (
        complete_df.groupby("mal_id", as_index=False)
        .agg(
            title=("canonical_title", "first"),
            total_points=("points", "sum"),
            first_seen=("month_date", "min"),
            months_in_top_max=("in_top_max", "sum"),
            months_present=("month_date", "count"),
            best_rank=("rank", "min"),
        )
    )

    grouped["months_in_top_max"] = grouped["months_in_top_max"].astype(int)
    grouped["months_present"] = grouped["months_present"].astype(int)
    grouped["best_rank"] = grouped["best_rank"].astype(int)
    grouped["months_since_debut"] = (
        grouped["first_seen"].map(month_to_pos).rsub(total_complete_months).astype(int)
    )

    grouped["classic_score"] = grouped["total_points"] / float(total_complete_months)
    grouped["all_time_score"] = grouped["total_points"] / (
        grouped["months_since_debut"].astype(float) + float(prior_months)
    )

    grouped = grouped.sort_values(
        by=["all_time_score", "classic_score", "months_in_top_max", "best_rank", "title"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    grouped.insert(0, "all_time_rank", range(1, len(grouped) + 1))

    ordered_cols = [
        "all_time_rank",
        "mal_id",
        "title",
        "all_time_score",
        "classic_score",
        "total_points",
        "first_seen",
        "months_since_debut",
        "months_in_top_max",
        "months_present",
        "best_rank",
    ]
    return grouped[ordered_cols], total_complete_months


def format_top_table(ranking: pd.DataFrame, top_n: int = 25) -> str:
    """Format the top-N all-time ranking table for terminal output."""
    cols = [
        "all_time_rank",
        "title",
        "all_time_score",
        "classic_score",
        "months_since_debut",
        "months_in_top_max",
        "best_rank",
    ]
    display = ranking[cols].head(top_n).copy()
    display["all_time_score"] = display["all_time_score"].map(lambda x: f"{x:.2f}")
    display["classic_score"] = display["classic_score"].map(lambda x: f"{x:.2f}")
    return display.to_string(index=False)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for all-time ranking calculation."""
    parser = argparse.ArgumentParser(
        description="Compute All-Time Dominance ranking from processed MAL snapshots."
    )
    parser.add_argument(
        "--parquet-output",
        type=Path,
        default=DEFAULT_PARQUET_OUTPUT,
        help="Destination Parquet file path.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=DEFAULT_CSV_OUTPUT,
        help="Destination CSV file path.",
    )
    return parser.parse_args()


def main() -> None:
    """Compute, save, and display the All-Time Dominance ranking."""
    args = parse_args()
    df, source_path = load_monthly_rankings()
    ranking, total_months = compute_alltime_ranking(df)

    args.parquet_output.parent.mkdir(parents=True, exist_ok=True)
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_parquet(args.parquet_output, index=False)
    ranking.to_csv(args.csv_output, index=False)

    print(f"Data source: {source_path}")
    print(f"Start date filter: >= {START_DATE}")
    print(
        f"Complete months (>= {MIN_MONTH_ENTRIES} entries): T = {total_months} | "
        f"PRIOR_MONTHS = {PRIOR_MONTHS} | TOP_MAX = {TOP_MAX}"
    )
    print(f"Saved: {args.parquet_output}")
    print(f"Saved: {args.csv_output}")
    print("\nTop 25 All-Time Dominance Ranking:")
    print(format_top_table(ranking, top_n=25))


if __name__ == "__main__":
    main()
