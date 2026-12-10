"""Interactive Plotly stacked area chart of MAL franchise dominance over time."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.colors as pc

try:
    from src.viz_utils import DEFAULT_OUTPUT_DIR, load_monthly_rankings
except ImportError:
    from viz_utils import DEFAULT_OUTPUT_DIR, load_monthly_rankings

CUTOFFS = (10, 25, 50, 100, 150)
DEFAULT_CUTOFF = 50
TOP_FRANCHISE_COUNT = 10
OTHER_LABEL = "Other"
OUTPUT_FILE = DEFAULT_OUTPUT_DIR / "franchise_dominance.html"

# Extensible mapping: canonical franchise name -> regex patterns matched case-insensitively.
FRANCHISE_ALIASES: dict[str, tuple[str, ...]] = {
    "Gintama": (r"\bgintama\b",),
    "Monogatari": (
        r"\bmonogatari series\b",
        r"\b(?:bake|nise|neko|hana|tsuki|owari|koyomi|kizu|oroka)monogatari\b",
    ),
    "Fate": (r"\bfate/", r"\bfate\b"),
    "JoJo": (r"jojo no kimyou na bouken", r"jojo's bizarre adventure", r"\bjojo\b"),
    "Attack on Titan": (r"shingeki no kyojin", r"attack on titan"),
    "Haikyuu": (r"haikyuu", r"haikyu!!"),
    "Hunter x Hunter": (r"hunter x hunter",),
    "Fullmetal Alchemist": (r"fullmetal alchemist", r"hagane no renkinjutsushi"),
    "Code Geass": (r"code geass",),
    "Steins;Gate": (r"steins;gate",),
    "Kingdom": (r"^kingdom\b",),
    "Mushoku Tensei": (r"mushoku tensei",),
    "Kaguya-sama": (r"kaguya-sama",),
    "Mushishi": (r"\bmushishi\b",),
    "Natsume Yuujinchou": (r"natsume yuujinchou",),
}

_COMPILED_ALIASES: list[tuple[str, tuple[re.Pattern[str], ...]]] = [
    (name, tuple(re.compile(pat, re.IGNORECASE) for pat in patterns))
    for name, patterns in FRANCHISE_ALIASES.items()
]

_SEASON_SUFFIX_RE = re.compile(
    r"\s*(?:"
    r"\(\s*(?:TV|\d{4})\s*\)"
    r"|(?:The\s+)?Final\s+Season(?:\s+Part\s+\d+)?"
    r"|(?:\d+(?:st|nd|rd|th)\s+)?Season(?:\s+\d+)?(?:\s+Part\s+\d+)?"
    r"|Part\s+\d+"
    r"|Movie(?:\s+\d+)?"
    r"|Film(?:\s+\d+)?"
    r"|OVA|Specials?"
    r"|Zoku\s+Shou"
    r"|S\d+"
    r"|\b(?:II|III|IV|V|VI)\b"
    r")$",
    re.IGNORECASE,
)


def map_title_to_franchise(title: str) -> str:
    """Map an anime title to its canonical franchise name or cleaned fallback base title."""
    cleaned = title.strip()
    for franchise, patterns in _COMPILED_ALIASES:
        if any(pattern.search(cleaned) for pattern in patterns):
            return franchise

    # Fallback: strip subtitle after the first colon-space, then strip trailing season markers.
    base = re.split(r":\s+", cleaned, maxsplit=1)[0].strip()
    while True:
        updated = _SEASON_SUFFIX_RE.sub("", base).strip()
        updated = re.sub(r"\s+[2-9]$", "", updated).strip()
        updated = updated.rstrip("-–—., ").strip()
        if not updated or updated == base:
            break
        base = updated

    return base or cleaned


def build_franchise_map(df: pd.DataFrame) -> dict[int, str]:
    """Assign a uniform franchise name to each mal_id based on its canonical title."""
    unique_titles = (
        df[["mal_id", "canonical_title"]]
        .drop_duplicates(subset=["mal_id"])
        .itertuples(index=False)
    )
    return {int(row.mal_id): map_title_to_franchise(str(row.canonical_title)) for row in unique_titles}


def compute_cutoff_table(
    df: pd.DataFrame,
    cutoff: int,
    all_months: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    """Compute monthly percentage share and exact slot counts for rank <= cutoff."""
    sub = df[df["rank"] <= cutoff]
    monthly_totals = sub.groupby("month_date").size().reindex(all_months, fill_value=0)

    counts = (
        sub.groupby(["month_date", "franchise"])
        .size()
        .unstack(fill_value=0)
        .reindex(all_months, fill_value=0)
    )

    # Share in percent relative to actual available ranks in that month.
    denom = monthly_totals.replace(0, pd.NA)
    shares = counts.div(denom, axis=0).fillna(0.0) * 100.0

    # Rank franchises by cumulative monthly percentage share so pre/post-2015 months weigh evenly.
    top_franchises = (
        shares.sum(axis=0)
        .sort_values(ascending=False, kind="mergesort")
        .head(TOP_FRANCHISE_COUNT)
        .index.tolist()
    )

    other_cols = [col for col in counts.columns if col not in top_franchises]
    top_counts = counts[top_franchises].copy()
    top_shares = shares[top_franchises].copy()

    if other_cols:
        top_counts[OTHER_LABEL] = counts[other_cols].sum(axis=1)
        top_shares[OTHER_LABEL] = shares[other_cols].sum(axis=1)
    else:
        top_counts[OTHER_LABEL] = 0
        top_shares[OTHER_LABEL] = 0.0

    ordered_labels = top_franchises + [OTHER_LABEL]
    return top_shares[ordered_labels], top_counts[ordered_labels], monthly_totals, ordered_labels


def assign_franchise_colors(franchises: list[str]) -> dict[str, str]:
    """Assign deterministic colors to franchises across all cutoffs."""
    palette = (
        pc.qualitative.Alphabet
        + pc.qualitative.Dark24
        + pc.qualitative.Light24
    )
    color_map: dict[str, str] = {OTHER_LABEL: "#94a3b8"}
    idx = 0
    for name in franchises:
        if name == OTHER_LABEL or name in color_map:
            continue
        color_map[name] = palette[idx % len(palette)]
        idx += 1
    return color_map


def build_figure(df: pd.DataFrame) -> go.Figure:
    """Create the interactive Plotly stacked area figure with cutoff dropdown."""
    all_months = pd.DatetimeIndex(sorted(df["month_date"].unique()))
    cutoff_results: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]] = {}
    all_seen_franchises: list[str] = []

    for cutoff in CUTOFFS:
        shares, counts, totals, labels = compute_cutoff_table(df, cutoff, all_months)
        cutoff_results[cutoff] = (shares, counts, totals, labels)
        for label in labels:
            if label not in all_seen_franchises:
                all_seen_franchises.append(label)

    color_map = assign_franchise_colors(all_seen_franchises)
    fig = go.Figure()
    cutoff_trace_ranges: dict[int, tuple[int, int]] = {}

    for cutoff in CUTOFFS:
        shares, counts, totals, labels = cutoff_results[cutoff]
        start_idx = len(fig.data)
        is_default = cutoff == DEFAULT_CUTOFF
        totals_list = totals.astype(int).tolist()

        for label in labels:
            y_pct = shares[label].round(2).tolist()
            slot_counts = counts[label].astype(int).tolist()
            customdata = list(zip(slot_counts, totals_list))
            color = color_map[label]

            fig.add_trace(
                go.Scatter(
                    x=all_months,
                    y=y_pct,
                    name=label,
                    mode="lines",
                    line=dict(width=0.8, color=color),
                    fillcolor=color,
                    stackgroup=f"cutoff_{cutoff}",
                    visible=is_default,
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Month: %{x|%Y-%m}<br>"
                        "Share: %{y:.1f}%<br>"
                        "Slots: %{customdata[0]} of %{customdata[1]}"
                        "<extra></extra>"
                    ),
                )
            )
        cutoff_trace_ranges[cutoff] = (start_idx, len(fig.data))

    total_traces = len(fig.data)
    buttons = []
    for cutoff in CUTOFFS:
        start_idx, end_idx = cutoff_trace_ranges[cutoff]
        visibility = [start_idx <= idx < end_idx for idx in range(total_traces)]
        buttons.append(
            dict(
                label=f"Top {cutoff}",
                method="update",
                args=[
                    {"visible": visibility},
                    {
                        "title.text": (
                            f"MAL Franchise Dominance Over Time (Top {cutoff})"
                        )
                    },
                ],
            )
        )

    default_active = CUTOFFS.index(DEFAULT_CUTOFF)
    fig.update_layout(
        title=dict(
            text=f"MAL Franchise Dominance Over Time (Top {DEFAULT_CUTOFF})",
            x=0.02,
            xanchor="left",
            font=dict(size=20),
        ),
        template="plotly_white",
        hovermode="x unified",
        xaxis=dict(title="Snapshot Month", showgrid=True),
        yaxis=dict(
            title="Share of Available Slots (%)",
            range=[0, 100],
            ticksuffix="%",
            showgrid=True,
        ),
        legend=dict(
            title="Franchise (Top 10 + Other)",
            traceorder="reversed",
            itemsizing="constant",
        ),
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                active=default_active,
                showactive=True,
                x=0.98,
                xanchor="right",
                y=1.12,
                yanchor="top",
                buttons=buttons,
            )
        ],
        margin=dict(t=100, r=40, b=60, l=65),
        height=700,
    )
    return fig


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the franchise dominance chart."""
    parser = argparse.ArgumentParser(
        description="Generate an interactive Plotly franchise dominance chart from MAL rankings."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help="Destination HTML file path.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate the franchise dominance HTML chart."""
    args = parse_args()
    df, source_path = load_monthly_rankings()
    franchise_map = build_franchise_map(df)
    df["franchise"] = df["mal_id"].map(franchise_map)

    fig = build_figure(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(args.output, include_plotlyjs="cdn")

    print(f"Data source: {source_path}")
    print(f"Unique mal_ids: {df['mal_id'].nunique()} -> Franchises: {df['franchise'].nunique()}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

