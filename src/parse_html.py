"""Parse downloaded MAL Top 150 HTML snapshots into Parquet and CSV datasets."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw_html"
DEFAULT_PARQUET_FILE = PROJECT_ROOT / "data" / "processed" / "mal_top150.parquet"
DEFAULT_CSV_FILE = PROJECT_ROOT / "data" / "processed" / "mal_top150.csv"

TARGET_COLUMNS = [
    "snapshot_date",
    "wayback_ts",
    "rank",
    "mal_id",
    "title",
    "score",
    "anime_type",
    "episodes",
    "aired",
    "members",
]

TS_PATTERN = re.compile(r"(\d{14})")


def _parse_snapshot_date(wayback_ts: str) -> str:
    digits = re.sub(r"\D", "", str(wayback_ts))
    if len(digits) >= 8:
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    return ""


def _extract_mal_id(href: str | None) -> int | None:
    if not href:
        return None
    m = re.search(r"/anime/(\d+)(?:/|$|\?)", href)
    if m:
        return int(m.group(1))
    m_2007 = re.search(r"anime\.php\?(?:[^#]*&)?id=(\d+)", href)
    if m_2007:
        return int(m_2007.group(1))
    m_2006 = re.search(r"[?&]series_id=(\d+)", href)
    if m_2006:
        return int(m_2006.group(1))
    return None


def _parse_int(text: str | None) -> int | None:
    if not text:
        return None
    m = re.search(r"(\d[\d,]*)", text)
    return int(m.group(1).replace(",", "")) if m else None


def _parse_float(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def _infer_legacy_type(table_tag) -> str | None:
    if not table_tag:
        return None
    header = table_tag.find_previous("div", class_=re.compile(r"^(?:normal|mini)_header$"))
    if not header:
        return None
    text = header.get_text(" ", strip=True).lower()
    if "popularity" in text:
        return "Popularity"
    if "special" in text:
        return "Special"
    if "movie" in text:
        return "Movie"
    if "ova" in text:
        return "OVA"
    if "tv" in text:
        return "TV"
    return None


def _parse_modern_rows(soup: BeautifulSoup, snapshot_date: str, wayback_ts: str) -> list[dict]:
    """Generation 3 (~2016–2026+): Desktop tr.ranking-list layout."""
    rows = soup.select("tr.ranking-list")
    if not rows:
        return []

    results: list[dict] = []
    for row in rows:
        rank_el = row.select_one("td.rank span.top-anime-rank-text, td.rank span, td.rank")
        rank = _parse_int(rank_el.get_text(strip=True) if rank_el else None)

        title_el = row.select_one(
            "td.title h3.anime_ranking_h3 a[href*='/anime/'], "
            "td.title .detail a.hoverinfo_trigger[href*='/anime/']"
        )
        if not title_el:
            for a in row.select("td.title a[href*='/anime/']"):
                if a.get_text(strip=True):
                    title_el = a
                    break

        if not title_el:
            continue

        mal_id = _extract_mal_id(title_el.get("href"))
        title = title_el.get_text(strip=True)
        if rank is None or mal_id is None or not title:
            continue

        score_el = row.select_one(
            "td.score span.score-label, td.score .js-top-ranking-score-col span, td.score span, td.score"
        )
        score = _parse_float(score_el.get_text(strip=True) if score_el else None)

        anime_type: str | None = None
        episodes: int | None = None
        aired: str | None = None
        members: int | None = None

        info_el = row.select_one("td.title .information, td.title div.information")
        if info_el:
            lines = [
                line.strip()
                for line in info_el.get_text("\n").splitlines()
                if line.strip()
            ]
            if lines:
                m_type = re.match(
                    r"^([A-Za-z][A-Za-z0-9 \-]*?)\s*\(\s*(\d+|\?)\s*eps?\s*\)", lines[0], re.I
                )
                if m_type:
                    anime_type = m_type.group(1).strip() or None
                    episodes = int(m_type.group(2)) if m_type.group(2).isdigit() else None
                else:
                    anime_type = lines[0]

            for line in lines[1:]:
                if re.search(r"\bmembers\b", line, re.I):
                    members = _parse_int(line)
                elif aired is None and line.lower() not in {"not available", "?"}:
                    aired = line

        results.append(
            {
                "snapshot_date": snapshot_date,
                "wayback_ts": wayback_ts,
                "rank": rank,
                "mal_id": mal_id,
                "title": title,
                "score": score,
                "anime_type": anime_type,
                "episodes": episodes,
                "aired": aired,
                "members": members,
            }
        )

    return results


def _parse_mobile_rows(soup: BeautifulSoup, snapshot_date: str, wayback_ts: str) -> list[dict]:
    """Mobile/smartphone view (div.tile.ranking > div.tile-unit, e.g. 2020-06)."""
    units = soup.select("div.tile.ranking div.tile-unit")
    if not units:
        return []

    results: list[dict] = []
    for unit in units:
        thumb_el = unit.select_one("a.thumb[href*='/anime/']")
        if not thumb_el:
            continue

        mal_id = _extract_mal_id(thumb_el.get("href"))
        rank_el = unit.select_one("div.information div.rank span.text, div.information div.rank")
        rank = _parse_int(rank_el.get_text(strip=True) if rank_el else None)

        title_el = unit.select_one("div.information div.title")
        title = title_el.get_text(strip=True) if title_el else ""

        if rank is None or mal_id is None or not title:
            continue

        anime_type: str | None = None
        episodes: int | None = None
        type_el = unit.select_one("div.information div.misc span.type")
        if type_el:
            type_text = type_el.get_text(strip=True)
            m_type = re.match(r"^([A-Za-z][A-Za-z0-9 \-]*?)(?:\(\s*(\d+|\?)\s*\))?$", type_text)
            if m_type:
                anime_type = m_type.group(1).strip() or None
                ep_raw = m_type.group(2)
                episodes = int(ep_raw) if ep_raw and ep_raw.isdigit() else None
            else:
                anime_type = type_text or None

        score_el = unit.select_one("div.information div.misc span.score")
        score = _parse_float(score_el.get_text(strip=True) if score_el else None)

        member_el = unit.select_one("div.information div.misc span.member")
        members = _parse_int(member_el.get_text(strip=True) if member_el else None)

        results.append(
            {
                "snapshot_date": snapshot_date,
                "wayback_ts": wayback_ts,
                "rank": rank,
                "mal_id": mal_id,
                "title": title,
                "score": score,
                "anime_type": anime_type,
                "episodes": episodes,
                "aired": None,
                "members": members,
            }
        )

    return results


def _parse_classic_rows(soup: BeautifulSoup, snapshot_date: str, wayback_ts: str) -> list[dict]:
    """Generation 2 (~2007-05–2015): 2–4 columns with rank, thumbnail, and info block."""
    results: list[dict] = []
    seen_ids: set[int] = set()

    for row in soup.find_all("tr"):
        tds = row.find_all("td", recursive=False)
        if len(tds) not in (2, 3, 4):
            continue

        rank: int | None = None
        rank_text = tds[0].get_text(strip=True)
        if re.match(r"^#?\d+$", rank_text):
            rank = _parse_int(rank_text)
        elif len(tds) == 2:
            rank_span = tds[1].find("span", class_="lightLink", recursive=False)
            if rank_span:
                m_rank = re.match(r"^#?(\d+)\b", rank_span.get_text(" ", strip=True))
                if m_rank:
                    rank = int(m_rank.group(1))

        if rank is None:
            continue

        title_el = None
        for a in row.select("a[href*='/anime/'], a[href*='anime.php']"):
            classes = a.get("class") or []
            if any(c in {"button_add", "thickbox", "Lightbox_AddEdit"} for c in classes):
                continue
            if a.get_text(strip=True):
                title_el = a
                break

        if not title_el:
            continue

        mal_id = _extract_mal_id(title_el.get("href"))
        title = title_el.get_text(strip=True)
        if mal_id is None or not title or mal_id in seen_ids:
            continue

        info_el = row.select_one("div.spaceit_pad, div.spaceit")
        info_text = (
            info_el.get_text(" ", strip=True)
            if info_el
            else tds[-1].get_text(" ", strip=True)
        )

        m_type = re.search(r"\b(TV|OVA|Movie|Special|ONA|Music)\b", info_text)
        anime_type = m_type.group(1) if m_type else _infer_legacy_type(row.find_parent("table"))
        if anime_type == "Popularity":
            continue

        m_eps = re.search(r"\b(\d+)\s*eps?\b", info_text, re.I)
        episodes = int(m_eps.group(1)) if m_eps else None

        m_score = re.search(r"\bscored\s+(\d+(?:\.\d+)?)\b", info_text, re.I)
        score = float(m_score.group(1)) if m_score else None
        if score is None and len(tds) == 4:
            score = _parse_float(tds[3].get_text(strip=True))

        m_members = re.search(r"([\d,]+)\s*members\b", info_text, re.I)
        members = int(m_members.group(1).replace(",", "")) if m_members else None

        seen_ids.add(mal_id)
        results.append(
            {
                "snapshot_date": snapshot_date,
                "wayback_ts": wayback_ts,
                "rank": rank,
                "mal_id": mal_id,
                "title": title,
                "score": score,
                "anime_type": anime_type,
                "episodes": episodes,
                "aired": None,
                "members": members,
            }
        )

    return results


def _parse_legacy_2006_rows(soup: BeautifulSoup, snapshot_date: str, wayback_ts: str) -> list[dict]:
    """Generation 1 (~2006–2007-03): 5-column table with #Rank and anime.php / seriesinfo.php."""
    results: list[dict] = []
    seen_ids: set[int] = set()

    for row in soup.find_all("tr"):
        tds = row.find_all("td", recursive=False)
        if len(tds) < 4:
            continue

        rank_text = tds[0].get_text(strip=True)
        if not re.match(r"^#?\d+$", rank_text):
            continue
        rank = _parse_int(rank_text)

        title_el = None
        for a in row.select("a[href*='anime.php'], a[href*='seriesinfo.php'], a[href*='/anime/']"):
            if a.get_text(strip=True):
                title_el = a
                break
        if not title_el:
            title_el = row.select_one("a[href*='anime.php'], a[href*='seriesinfo.php'], a[href*='/anime/']")

        if not title_el or rank is None:
            continue

        mal_id = _extract_mal_id(title_el.get("href"))
        title = title_el.get_text(strip=True)
        if not title:
            overlib_a = row.select_one("a[onclick*='overlib']")
            if overlib_a and overlib_a.get("onclick"):
                m_title = re.search(r"<strong>(.*?)</strong>", overlib_a["onclick"], re.I)
                if m_title:
                    title = BeautifulSoup(m_title.group(1), "html.parser").get_text(strip=True)

        if mal_id is None or not title or mal_id in seen_ids:
            continue

        score = _parse_float(tds[3].get_text(strip=True)) if len(tds) > 3 else None
        episodes = _parse_int(tds[4].get_text(strip=True)) if len(tds) > 4 else None
        anime_type = _infer_legacy_type(row.find_parent("table"))
        if anime_type == "Popularity":
            continue

        seen_ids.add(mal_id)
        results.append(
            {
                "snapshot_date": snapshot_date,
                "wayback_ts": wayback_ts,
                "rank": rank,
                "mal_id": mal_id,
                "title": title,
                "score": score,
                "anime_type": anime_type,
                "episodes": episodes,
                "aired": None,
                "members": None,
            }
        )

    return results


def parse_mal_page(html_content: str, wayback_ts: str) -> list[dict]:
    if not html_content:
        return []

    try:
        soup = BeautifulSoup(html_content, "lxml")
    except Exception:
        soup = BeautifulSoup(html_content, "html.parser")

    snapshot_date = _parse_snapshot_date(wayback_ts)

    for parser_fn in (
        _parse_modern_rows,
        _parse_mobile_rows,
        _parse_classic_rows,
        _parse_legacy_2006_rows,
    ):
        parsed = parser_fn(soup, snapshot_date, wayback_ts)
        if parsed:
            return parsed

    return []


def extract_wayback_ts(file_path: Path) -> str:
    """Extract the 14-digit Wayback timestamp from a raw HTML snapshot filename."""
    match = TS_PATTERN.search(file_path.name)
    if match:
        return match.group(1)
    digits_match = re.search(r"(\d{8,14})", file_path.name)
    if digits_match:
        return digits_match.group(1)
    raise ValueError(f"Cannot extract wayback_ts from filename: {file_path.name}")


def clean_dataframe(records: list[dict]) -> pd.DataFrame:
    """Normalize schema, types, whitespace, duplicates, and sort order."""
    df = pd.DataFrame(records, columns=TARGET_COLUMNS)
    if df.empty:
        return df

    for col in ("wayback_ts", "title", "anime_type", "aired"):
        cleaned = df[col].astype("string").str.strip()
        df[col] = cleaned.mask(cleaned == "", pd.NA)

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce").dt.date
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").astype("Int64")
    df["mal_id"] = pd.to_numeric(df["mal_id"], errors="coerce").astype("Int64")
    df["score"] = pd.to_numeric(df["score"], errors="coerce").astype("Float64")
    df["episodes"] = pd.to_numeric(df["episodes"], errors="coerce").astype("Int64")
    df["members"] = pd.to_numeric(df["members"], errors="coerce").astype("Int64")

    df = df.dropna(subset=["snapshot_date", "wayback_ts", "rank", "mal_id", "title"])
    df = (
        df.drop_duplicates(subset=["wayback_ts", "rank", "mal_id"])
        .sort_values(["snapshot_date", "wayback_ts", "rank"])
        .reset_index(drop=True)
    )
    return df


def build_dataset(
    input_dir: Path,
    parquet_file: Path,
    csv_file: Path,
) -> tuple[pd.DataFrame, list[tuple[str, int]], int]:
    """Parse all HTML files in input_dir, clean records, and write Parquet & CSV outputs."""
    html_files = sorted(input_dir.glob("*.html"))
    all_records: list[dict] = []
    file_counts: list[tuple[str, int]] = []
    months_seen: set[str] = set()

    for html_file in tqdm(html_files, desc="Parsing HTML files"):
        wayback_ts = extract_wayback_ts(html_file)
        months_seen.add(wayback_ts[:6])
        html_content = html_file.read_text(encoding="utf-8", errors="replace")
        parsed = parse_mal_page(html_content, wayback_ts)
        file_counts.append((html_file.name, len(parsed)))
        all_records.extend(parsed)

    df = clean_dataframe(all_records)

    parquet_file.parent.mkdir(parents=True, exist_ok=True)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_file, index=False, engine="pyarrow")
    df.to_csv(csv_file, index=False, encoding="utf-8")

    return df, file_counts, len(months_seen)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for HTML parsing."""
    parser = argparse.ArgumentParser(
        description="Parse downloaded MAL Top 150 HTML snapshots to Parquet and CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing raw HTML snapshots.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PARQUET_FILE,
        help="Destination Parquet file path.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=DEFAULT_CSV_FILE,
        help="Destination CSV file path.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for parsing raw HTML snapshots into Parquet and CSV."""
    args = parse_args()
    df, file_counts, processed_months = build_dataset(
        input_dir=args.input_dir,
        parquet_file=args.output,
        csv_file=args.csv_output,
    )

    dataset_months = (
        pd.to_datetime(df["snapshot_date"]).dt.to_period("M").nunique()
        if not df.empty
        else 0
    )
    low_count_files = [(name, count) for name, count in file_counts if count < 30]

    print(f"Processed files: {len(file_counts)}")
    print(f"Processed months (files / dataset): {processed_months} / {dataset_months}")
    print(f"Total rows (cleaned): {len(df)}")
    print(f"Saved: {args.output} & {args.csv_output}")
    print(f"Files with < 30 entries ({len(low_count_files)}):")
    for name, count in low_count_files:
        print(f"  - {name}: {count}")


if __name__ == "__main__":
    main()
