# MAL Top 100/150 Historical Scraper & Visualizations

A Python hobby project for collecting, parsing, and visualizing historical [MyAnimeList](https://myanimelist.net/topanime.php) Top 100/150 anime rankings from the Internet Archive's Wayback Machine (2006–2026).

Both the archived HTML snapshots (`data/raw_html/`) and the processed Parquet dataset (`data/processed/mal_top150.parquet`) are included in this repository so you can run the parser or generate charts immediately without re-downloading snapshots from the Wayback Machine.

## Features

- **Resumable Wayback Machine Downloader (`src/fetch_wayback.py`)**:
  - Queries the Wayback CDX API across historical MAL pagination schemes (2006 overview, 2007–2015 30-per-page layout, 2015+ 50-per-page layout).
  - Respects configurable rate limits, retries `429`/`503`/timeouts with exponential backoff, filters out Incapsula bot-challenge pages, and skips months already saved locally.
- **Multi-Era Offline HTML Parser (`src/parse_html.py`)**:
  - Parses raw HTML snapshots strictly offline across four historical MAL DOM layouts (legacy 2006 tables, classic 2007–2015 rows, 2020 mobile tiles, and modern `tr.ranking-list` tables).
  - Outputs a cleaned, deduplicated dataset to `data/processed/mal_top150.parquet` and `data/processed/mal_top150.csv`.
- **Visualizations (`src/viz_*.py`)**:
  - **Interactive Bump Chart (`src/viz_bump.py`)**: Plotly chart tracking rank and score trajectories over time with peak-rank cutoffs (`Top 5`–`Top 75`) and y-axis switching (`Rank` / `Score`).
  - **Franchise Dominance (`src/viz_franchise.py`)**: Interactive Plotly stacked area chart showing monthly share by franchise across `Top 10`–`Top 150` cutoffs.
  - **Bar Chart Race (`src/viz_race.py`)**: Configurable animated ranking race by `score` or `members` (renders `.mp4` via `ffmpeg` and optionally `.html`).

## Project Structure

```text
MAL_Top_100/
├── data/
│   ├── raw_html/          # Raw Wayback HTML snapshots (included to avoid re-scraping)
│   └── processed/         # Consolidated dataset (mal_top150.parquet)
├── output/
│   └── charts/            # Generated HTML/MP4 charts (gitignored)
├── src/
│   ├── __init__.py
│   ├── fetch_wayback.py   # Step 1: Download raw HTML from Wayback Machine
│   ├── parse_html.py      # Step 2: Parse local HTML into Parquet & CSV
│   ├── viz_utils.py       # Shared data loading & title canonicalization
│   ├── viz_bump.py        # Interactive Plotly bump chart
│   ├── viz_franchise.py   # Interactive Plotly franchise dominance chart
│   └── viz_race.py        # Animated bar chart race (MP4 / HTML)
├── .gitignore
├── LICENSE
└── requirements.txt
```

## Setup

Requires **Python 3.12+**.

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Optional (`src/viz_race.py`):** Exporting `.mp4` videos requires [`ffmpeg`](https://www.ffmpeg.org/download.html) on your `PATH` (e.g. `winget install Gyan.FFmpeg` on Windows). Without `ffmpeg`, pass `--html` to generate an HTML animation instead.

## Usage

### 1. Generate Visualizations

```bash
python src/viz_bump.py
python src/viz_franchise.py
python src/viz_race.py --top-n 15 --metric score --html
```

Generated charts are saved under `output/charts/`.

### 2. Update Snapshots & Rebuild Dataset (optional)

```bash
# Fetch only missing monthly snapshots from the Wayback Machine
python src/fetch_wayback.py --start-date 20260101 --delay 1.5

# Rebuild Parquet & CSV datasets from data/raw_html/
python src/parse_html.py
```

Common options:
- `src/fetch_wayback.py`: `--start-date YYYYMMDD`, `--end-date YYYYMMDD`, `--delay 1.5`, `--limit N`, `--output-dir PATH`
- `src/parse_html.py`: `--input-dir PATH`, `--output PATH`, `--csv-output PATH`
- `src/viz_bump.py` / `src/viz_franchise.py`: `--output PATH`
- `src/viz_race.py`: `--top-n 15`, `--metric {score,members}`, `--start-year YYYY`, `--html`

## Dataset Schema (`data/processed/mal_top150.parquet`)

| Column | Type | Description |
| --- | --- | --- |
| `snapshot_date` | `date` | Snapshot capture date (`YYYY-MM-DD`) |
| `wayback_ts` | `string` | 14-digit Wayback Machine timestamp |
| `rank` | `Int64` | Anime rank in the snapshot |
| `mal_id` | `Int64` | MyAnimeList anime ID |
| `title` | `string` | Anime title at snapshot time |
| `score` | `Float64` | MAL score |
| `anime_type` | `string` | Format (`TV`, `Movie`, `OVA`, etc.) |
| `episodes` | `Int64` | Episode count (nullable) |
| `aired` | `string` | Aired date text (modern layout) |
| `members` | `Int64` | Member count (nullable) |

## Notes

- Please keep a polite `--delay` (default `1.5s`) when querying the Wayback Machine so you do not overload Internet Archive endpoints.
- Historical data belongs to MyAnimeList and the Internet Archive; this repository provides the scraping, parsing, and visualization code.

## License

Licensed under the [MIT License](LICENSE).
