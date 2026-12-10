# MAL Top 100 Historical Scraping

## Tech Stack
- Python 3.12 (`.venv`)
- `requests` + `tqdm` for Wayback Machine downloads
- `BeautifulSoup4` (`lxml` parser) + `pandas` (`pyarrow`) for HTML parsing and Parquet export

## Architecture Rules
- **Strict separation of concerns**:
  1. **Download (`src/fetch_wayback.py`)**: Fetch raw HTML snapshots only and save them unmodified under `data/raw_html/`. Never parse HTML or write processed datasets here.
  2. **Parsing (`src/parse_html.py`)**: Read exclusively from `data/raw_html/` and output the consolidated dataset to `data/processed/mal_top100.parquet`. Never perform network requests here.

## Target Schema (`data/processed/mal_top100.parquet`)
Columns:
`snapshot_date`, `wayback_ts`, `rank`, `mal_id`, `title`, `score`, `anime_type`, `episodes`, `aired`, `members`
