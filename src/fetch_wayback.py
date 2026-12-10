"""Fetch raw historical MyAnimeList Top 150 HTML snapshots from the Wayback Machine."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

CDX_API_URL = "https://web.archive.org/cdx/search/cdx"
WAYBACK_RAW_URL = "https://web.archive.org/web/{timestamp}id_/{original}"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw_html"

RETRYABLE_STATUS_CODES = frozenset({429, 503})
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_RETRIES = 3
DEFAULT_DELAY = 1.5
MIN_VALID_HTML_BYTES = 10_000


@dataclass(frozen=True)
class PageSpec:
    """Configuration for a paginated MAL ranking page across historical eras."""

    page: int
    primary_url: str
    fallback_urls: tuple[str, ...] = ()
    start_date: str | None = None
    end_date: str | None = None


PAGE_SPECS: tuple[PageSpec, ...] = (
    # Page 1 (all eras: 55-item overview 2006–2007/08, Top 1–30 until 2015/02, Top 1–50 from 2015/03)
    PageSpec(
        page=1,
        primary_url="https://myanimelist.net/topanime.php",
        fallback_urls=(
            "https://myanimelist.net/topanime.php?type=all",
            "https://myanimelist.net/topanime.php?limit=0",
        ),
    ),
    # Modern 50-per-page pagination (from March 2015): ranks 51–100 & 101–150
    PageSpec(
        page=2,
        primary_url="https://myanimelist.net/topanime.php?limit=50",
        fallback_urls=("https://myanimelist.net/topanime.php?type=all&limit=50",),
        start_date="20150301",
    ),
    PageSpec(
        page=3,
        primary_url="https://myanimelist.net/topanime.php?limit=100",
        fallback_urls=("https://myanimelist.net/topanime.php?type=all&limit=100",),
        start_date="20150301",
    ),
    # Classic 30-per-page pagination (Sep 2007 – Feb 2015): ranks 31–60, 61–90, 91–120, 121–150
    PageSpec(
        page=2,
        primary_url="https://myanimelist.net/topanime.php?limit=30",
        fallback_urls=("https://myanimelist.net/topanime.php?type=all&limit=30",),
        start_date="20070901",
        end_date="20150228",
    ),
    PageSpec(
        page=3,
        primary_url="https://myanimelist.net/topanime.php?limit=60",
        fallback_urls=("https://myanimelist.net/topanime.php?type=all&limit=60",),
        start_date="20070901",
        end_date="20150228",
    ),
    PageSpec(
        page=4,
        primary_url="https://myanimelist.net/topanime.php?limit=90",
        fallback_urls=("https://myanimelist.net/topanime.php?type=all&limit=90",),
        start_date="20070901",
        end_date="20150228",
    ),
    PageSpec(
        page=5,
        primary_url="https://myanimelist.net/topanime.php?limit=120",
        fallback_urls=("https://myanimelist.net/topanime.php?type=all&limit=120",),
        start_date="20070901",
        end_date="20150228",
    ),
)


def build_session(user_agent: str = "mal-top150-research-scraper/1.0") -> requests.Session:
    """Create an HTTP session with a descriptive User-Agent header."""
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    return session


def request_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, str | list[str]] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = 2.0,
) -> requests.Response:
    """Perform a GET request with exponential backoff on timeouts and 429/503 responses."""
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
        except requests.Timeout as exc:
            if attempt >= max_retries:
                raise
            wait_seconds = base_backoff * (2**attempt)
            tqdm.write(
                f"Timeout for {url} (attempt {attempt + 1}/{max_retries + 1}): {exc}. "
                f"Retrying in {wait_seconds:.1f}s..."
            )
            time.sleep(wait_seconds)
            continue

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt >= max_retries:
                response.raise_for_status()
            wait_seconds = base_backoff * (2**attempt)
            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                wait_seconds = max(wait_seconds, float(retry_after))
            tqdm.write(
                f"HTTP {response.status_code} for {url} "
                f"(attempt {attempt + 1}/{max_retries + 1}). Retrying in {wait_seconds:.1f}s..."
            )
            time.sleep(wait_seconds)
            continue

        response.raise_for_status()
        return response

    raise RuntimeError(f"Exhausted retries for {url}")


def _normalize_date_bound(value: str | None, is_end: bool) -> str | None:
    if not value:
        return None
    digits = "".join(ch for ch in value if ch.isdigit())
    if len(digits) == 6:
        return f"{digits}31" if is_end else f"{digits}01"
    return digits


def _merge_date_bounds(
    user_start: str | None,
    user_end: str | None,
    spec_start: str | None,
    spec_end: str | None,
) -> tuple[str | None, str | None, bool]:
    starts = [d for d in (_normalize_date_bound(user_start, False), spec_start) if d]
    ends = [d for d in (_normalize_date_bound(user_end, True), spec_end) if d]
    eff_start = max(starts) if starts else None
    eff_end = min(ends) if ends else None
    if eff_start and eff_end and eff_start > eff_end:
        return eff_start, eff_end, False
    return eff_start, eff_end, True


def query_cdx_snapshots(
    session: requests.Session,
    url: str,
    start_date: str | None = None,
    end_date: str | None = None,
    collapse: str | None = "timestamp:6",
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[tuple[str, str]]:
    """Return (timestamp, original) tuples from the Wayback CDX API."""
    params: dict[str, str | list[str]] = {
        "url": url,
        "output": "json",
        "fl": "timestamp,original",
        "filter": ["statuscode:200", "mimetype:text/html"],
    }
    if collapse:
        params["collapse"] = collapse
    if start_date:
        params["from"] = start_date
    if end_date:
        params["to"] = end_date

    response = request_with_retry(
        session=session,
        url=CDX_API_URL,
        params=params,
        timeout=timeout,
        max_retries=max_retries,
    )
    rows = response.json()
    if len(rows) <= 1:
        return []
    return [(row[0], row[1]) for row in rows[1:]]


def build_snapshot_path(output_dir: Path, wayback_ts: str, page: int) -> Path:
    """Return the local output path formatted as {YYYYMM}_{timestamp}_p{1..5}.html."""
    yyyymm = wayback_ts[:6]
    return output_dir / f"{yyyymm}_{wayback_ts}_p{page}.html"


def _is_valid_mal_html(content: bytes) -> bool:
    """Filter out tiny Incapsula bot-challenge or empty error pages."""
    if len(content) < MIN_VALID_HTML_BYTES:
        return False
    if b"_Incapsula_Resource" in content:
        return False
    return True


def _has_valid_month_file(output_dir: Path, yyyymm: str, page: int) -> bool:
    """Check if a valid snapshot for (YYYYMM, page) already exists locally."""
    for existing in output_dir.glob(f"{yyyymm}_*_p{page}.html"):
        if existing.stat().st_size >= MIN_VALID_HTML_BYTES:
            return True
    return False


def _respect_rate_limit(last_request_at: float | None, delay: float) -> None:
    """Sleep long enough so at least `delay` seconds elapse between HTTP requests."""
    if last_request_at is None or delay <= 0:
        return
    elapsed = time.monotonic() - last_request_at
    if elapsed < delay:
        time.sleep(delay - elapsed)


def download_valid_snapshot(
    session: requests.Session,
    wayback_ts: str,
    original_url: str,
    output_dir: Path,
    page: int,
    last_request_at: float | None,
    delay: float,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> tuple[bool, float | None]:
    """Download a snapshot; if blocked by Incapsula, try other captures from the same month."""
    candidates = [(wayback_ts, original_url)]
    tried: set[str] = set()
    yyyymm = wayback_ts[:6]

    for idx in range(6):
        if idx >= len(candidates):
            break
        cand_ts, cand_url = candidates[idx]
        if cand_ts in tried:
            continue
        tried.add(cand_ts)

        _respect_rate_limit(last_request_at, delay)
        archive_url = WAYBACK_RAW_URL.format(timestamp=cand_ts, original=cand_url)
        response = request_with_retry(
            session=session,
            url=archive_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        last_request_at = time.monotonic()

        if _is_valid_mal_html(response.content):
            dest_path = build_snapshot_path(output_dir=output_dir, wayback_ts=cand_ts, page=page)
            dest_path.write_bytes(response.content)
            return True, last_request_at

        if idx == 0:
            _respect_rate_limit(last_request_at, delay)
            alt_snapshots = query_cdx_snapshots(
                session=session,
                url=original_url,
                start_date=f"{yyyymm}01",
                end_date=f"{yyyymm}31",
                collapse=None,
                timeout=timeout,
                max_retries=max_retries,
            )
            last_request_at = time.monotonic()
            candidates.extend(alt_snapshots[:5])

    tqdm.write(f"Skipped {yyyymm} (p{page}): only blocked/empty captures available.")
    return False, last_request_at


def fetch_all_snapshots(
    output_dir: Path,
    start_date: str | None = None,
    end_date: str | None = None,
    collapse: str = "timestamp:6",
    delay: float = DEFAULT_DELAY,
    timeout: int = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    limit: int | None = None,
) -> None:
    """Query CDX and store raw HTML snapshots for MAL Top 150 pages."""
    output_dir.mkdir(parents=True, exist_ok=True)
    session = build_session()
    last_request_at: float | None = None

    jobs: list[tuple[int, str, str]] = []
    for spec in PAGE_SPECS:
        eff_start, eff_end, is_valid_range = _merge_date_bounds(
            user_start=start_date,
            user_end=end_date,
            spec_start=spec.start_date,
            spec_end=spec.end_date,
        )
        if not is_valid_range:
            continue

        seen_months: set[str] = set()
        for url in (spec.primary_url, *spec.fallback_urls):
            _respect_rate_limit(last_request_at, delay)
            snapshots = query_cdx_snapshots(
                session=session,
                url=url,
                start_date=eff_start,
                end_date=eff_end,
                collapse=collapse,
                timeout=timeout,
                max_retries=max_retries,
            )
            last_request_at = time.monotonic()
            for wayback_ts, original_url in snapshots:
                yyyymm = wayback_ts[:6]
                if yyyymm not in seen_months:
                    seen_months.add(yyyymm)
                    jobs.append((spec.page, wayback_ts, original_url))

    jobs.sort(key=lambda item: (item[1][:6], item[0], item[1]))
    if limit is not None:
        jobs = jobs[:limit]

    for page, wayback_ts, original_url in tqdm(jobs, desc="Downloading snapshots"):
        yyyymm = wayback_ts[:6]
        if _has_valid_month_file(output_dir=output_dir, yyyymm=yyyymm, page=page):
            continue

        try:
            _, last_request_at = download_valid_snapshot(
                session=session,
                wayback_ts=wayback_ts,
                original_url=original_url,
                output_dir=output_dir,
                page=page,
                last_request_at=last_request_at,
                delay=delay,
                timeout=timeout,
                max_retries=max_retries,
            )
        except requests.RequestException as exc:
            last_request_at = time.monotonic()
            tqdm.write(f"Failed {wayback_ts} (p{page}): {exc}")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Wayback HTML fetching."""
    parser = argparse.ArgumentParser(
        description="Download raw MAL Top 150 HTML snapshots from the Wayback Machine."
    )
    parser.add_argument("--start-date", default=None, help="Optional CDX start date (YYYYMMDD).")
    parser.add_argument("--end-date", default=None, help="Optional CDX end date (YYYYMMDD).")
    parser.add_argument(
        "--collapse",
        default="timestamp:6",
        help="CDX collapse granularity (default: timestamp:6 for monthly).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help="Polite delay in seconds between requests (default: 1.5).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="HTTP request timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="Maximum retries on timeouts, 429, or 503 (default: 3).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of snapshots to process.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to store raw HTML files.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for downloading raw Wayback snapshots."""
    args = parse_args()
    fetch_all_snapshots(
        output_dir=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        collapse=args.collapse,
        delay=args.delay,
        timeout=args.timeout,
        max_retries=args.max_retries,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
