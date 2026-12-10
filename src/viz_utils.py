"""Shared data-loading and normalization helpers for MAL Top 100/150 visualizations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "charts"

REQUIRED_COLUMNS = {"snapshot_date", "rank", "mal_id", "title"}


def find_ranking_parquet(processed_dir: Path | None = None) -> Path:
    """Locate the ranking Parquet file inside data/processed/ automatically."""
    target_dir = processed_dir or DEFAULT_PROCESSED_DIR
    if not target_dir.exists():
        raise FileNotFoundError(f"Directory not found: {target_dir}")

    candidates = sorted(target_dir.glob("*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            f"No .parquet file found in {target_dir}. "
            "Please run src/parse_html.py first."
        )

    preferred_names = ("mal_top150.parquet", "mal_top100.parquet")
    by_name = {path.name: path for path in candidates}
    for name in preferred_names:
        if name in by_name:
            return by_name[name]

    for path in candidates:
        cols = set(pd.read_parquet(path, columns=None).columns)
        if REQUIRED_COLUMNS.issubset(cols):
            return path

    raise FileNotFoundError(
        f"No valid ranking Parquet file with columns {sorted(REQUIRED_COLUMNS)} "
        f"found in {target_dir}."
    )


def build_canonical_title_map(df: pd.DataFrame) -> dict[int, str]:
    """Map each mal_id to its latest title in the dataset, disambiguating collisions."""
    ordered = df.sort_values(["snapshot_date", "wayback_ts"], kind="mergesort")
    latest = ordered.groupby("mal_id", as_index=False).last()[["mal_id", "title"]]
    title_counts = latest["title"].value_counts()
    dup_titles = set(title_counts[title_counts > 1].index)

    title_map: dict[int, str] = {}
    for row in latest.itertuples(index=False):
        mal_id = int(row.mal_id)
        title = str(row.title).strip()
        if title in dup_titles:
            title_map[mal_id] = f"{title} ({mal_id})"
        else:
            title_map[mal_id] = title
    return title_map


def load_monthly_rankings(parquet_path: Path | None = None) -> tuple[pd.DataFrame, Path]:
    """Load ranking Parquet data, normalize to one entry per (month, mal_id), and add canonical titles."""
    resolved_path = parquet_path or find_ranking_parquet()
    df = pd.read_parquet(resolved_path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {resolved_path}: {sorted(missing)}")

    df = df.copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce")
    df = df.dropna(subset=["snapshot_date", "rank", "mal_id", "title"])
    df["mal_id"] = df["mal_id"].astype(int)
    df["rank"] = df["rank"].astype(int)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["members"] = pd.to_numeric(df["members"], errors="coerce")
    df["wayback_ts"] = df["wayback_ts"].astype(str)

    # Paginated Wayback snapshots (p1/p2/p3) can fall on different days of the same month.
    # Normalize to monthly periods and keep one best-ranked/latest record per (month, mal_id).
    df["snapshot_month"] = df["snapshot_date"].dt.to_period("M")
    df["month_date"] = df["snapshot_month"].dt.to_timestamp()

    df = df.sort_values(
        by=["snapshot_month", "rank", "wayback_ts"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["snapshot_month", "mal_id"], keep="first").reset_index(
        drop=True
    )

    title_map = build_canonical_title_map(df)
    df["canonical_title"] = df["mal_id"].map(title_map)
    return df, resolved_path

