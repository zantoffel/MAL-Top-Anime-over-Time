"""
get_franchiseData.py
====================
Ordnet Anime-Einträge aus einem lokalen MyAnimeList-Ranking-Datensatz per
Graph-Clustering (Union-Find) über die offiziellen Relations der AniList
GraphQL API echten Franchises zu – komplett ohne String-Matching.

Funktionen:
1. Löst Projekt- und Datenpfade robust relativ zur Skriptdatei auf
   (funktioniert sowohl aus dem Projekt-Root als auch direkt aus 'src/').
2. Erkennt automatisch die Haupt-Ranking-.parquet-Datei in data/processed/.
3. Lädt Anime-Relations in 50er-Batches von AniList und cached alles lokal
   unter data/cache/anilist_relations.json (inkrementell gespeichert).
4. Überbrückt fehlende Zwischenstaffeln außerhalb der Top 150 über bis zu
   zwei Nachlade-Runden (2-Hop-Expansion) – diese Brücken bleiben strikt
   im Cache und landen NICHT als Zeilen im Zieldatensatz.
5. Clustert IDs per Union-Find ausschließlich über erlaubte Relations
   (kein CHARACTER/OTHER/ADAPTATION, um Crossover-Verschmelzungen zu vermeiden).
6. Erzeugt EINEN konsolidierten Master-Datensatz
   (data/processed/mal_master.parquet + .csv), der Ranking-Zeitreihen,
   'canonical_title', 'franchise_id', 'franchise_name', 'franchise_size' und
   (falls vorhanden) alle Kennzahlen aus all_time_ranking vereint.
   Originaldateien bleiben dabei unverändert.
7. Gibt einen Plausibilitäts-Check der 20 größten Franchises im Terminal aus.

Aufruf:
    python src/get_franchiseData.py
    python get_franchiseData.py                    # wenn Terminal in src/ steht
    python src/get_franchiseData.py --offline      # nur aus lokalem Cache neu clustern
    python src/get_franchiseData.py --hops 2       # Anzahl Nachlade-Runden anpassen
    python src/get_franchiseData.py --save-map     # optional zusätzlich franchise_map speichern
    python src/get_franchiseData.py --input data/processed/mal_top150.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "[FEHLER] Das Paket 'pandas' (und 'pyarrow' für Parquet) fehlt. "
        "Bitte installiere es mit: pip install pandas pyarrow"
    ) from exc

try:
    import requests
except ImportError as exc:
    raise SystemExit(
        "[FEHLER] Das Paket 'requests' fehlt. "
        "Bitte installiere es mit: pip install requests"
    ) from exc


# =============================================================================
# Pfad-Auflösung – unabhängig vom aktuellen Arbeitsverzeichnis (CWD)
# =============================================================================

def resolve_project_root() -> Path:
    """
    Ermittelt das Projekt-Wurzelverzeichnis relativ zur Skriptposition.
    Verhindert FileNotFoundError, wenn das Skript direkt aus 'src/' heraus
    (z. B. 'python get_franchiseData.py') gestartet wird.
    """
    script_dir = Path(__file__).resolve().parent
    # Standardfall: Skript liegt in <projekt_root>/src/get_franchiseData.py
    if script_dir.name.lower() == "src":
        return script_dir.parent
    # Fallback: Falls das Skript direkt im Projekt-Root abgelegt wurde
    if (script_dir / "data").exists():
        return script_dir
    if (Path.cwd() / "data").exists():
        return Path.cwd()
    return script_dir


# =============================================================================
# Konfiguration – hier kannst du das Clustering nach dem ersten Lauf feintunen
# =============================================================================

PROJECT_ROOT = resolve_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "anilist_relations.json"
ALL_TIME_PARQUET = DATA_DIR / "all_time_ranking.parquet"
ALL_TIME_CSV = DATA_DIR / "all_time_ranking.csv"
MASTER_PARQUET = DATA_DIR / "mal_master.parquet"
MASTER_CSV = DATA_DIR / "mal_master.csv"
FRANCHISE_MAP_PARQUET = DATA_DIR / "franchise_map.parquet"
FRANCHISE_MAP_CSV = DATA_DIR / "franchise_map.csv"

# Parquet-Dateien, die NICHT als Haupt-Ranking-Datensatz gewählt werden dürfen
EXCLUDED_PARQUET_NAMES: Set[str] = {
    "all_time_ranking.parquet",
    "franchise_map.parquet",
    "anime_summary.parquet",
    "mal_master.parquet",
}

ANILIST_URL = "https://graphql.anilist.co"
BATCH_SIZE = 50
REQUEST_DELAY_SEC = 2.2       # sicher unter 30 Requests/Minute
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 5
MAX_EXPANSION_HOPS = 2        # lädt fehlende Brücken-Staffeln außerhalb der Top 150 nach

# Erlaubte Relation-Typen für Union-Find.
# Bewusst NICHT enthalten: CHARACTER, OTHER, SUMMARY, ADAPTATION.
# Optional ergänzbar (danach einfach erneut ausführen): "ALTERNATIVE", "SPIN_OFF"
ALLOWED_RELATIONS: Set[str] = {
    "PREQUEL",
    "SEQUEL",
    "PARENT",
    "SIDE_STORY",
}

# Optionale manuelle Namens-Overrides: beliebige mal_id aus dem Cluster -> Wunschname
# Beispiel: {5081: "Monogatari Series"}
FRANCHISE_NAME_OVERRIDES: Dict[int, str] = {}

# Bevorzugte Format-Reihenfolge bei der automatischen Namenswahl des Wurzel-Eintrags
FORMAT_PRIORITY: Dict[str, int] = {
    "TV": 0,
    "TV_SHORT": 0,
    "MOVIE": 1,
    "OVA": 2,
    "ONA": 3,
    "SPECIAL": 4,
    "MUSIC": 5,
}

GRAPHQL_QUERY = """
query ($ids: [Int], $page: Int) {
  Page(page: $page, perPage: 50) {
    pageInfo {
      hasNextPage
    }
    media(idMal_in: $ids, type: ANIME) {
      id
      idMal
      title {
        romaji
        english
      }
      startDate {
        year
        month
        day
      }
      format
      relations {
        edges {
          relationType
          node {
            id
            idMal
            type
            format
          }
        }
      }
    }
  }
}
"""


# =============================================================================
# Hilfsklassen & allgemeine Helfer
# =============================================================================

class UnionFind:
    """Disjoint-Set-Datenstruktur mit Pfadkompression und Union by Rank."""

    def __init__(self) -> None:
        self._parent: Dict[int, int] = {}
        self._rank: Dict[int, int] = {}

    def add(self, item: int) -> None:
        """Fügt einen Knoten hinzu, falls er noch nicht existiert."""
        if item not in self._parent:
            self._parent[item] = item
            self._rank[item] = 0

    def find(self, item: int) -> int:
        """Gibt den kanonischen Repräsentanten des Clusters zurück."""
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        # Iterative Pfadkompression (verhindert Rekursionstiefe-Probleme)
        curr = item
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: int, b: int) -> None:
        """Vereinigt die Cluster der beiden Elemente a und b."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            self._parent[ra] = rb
        elif self._rank[ra] > self._rank[rb]:
            self._parent[rb] = ra
        else:
            self._parent[rb] = ra
            self._rank[ra] += 1


def configure_console_encoding() -> None:
    """Verhindert UnicodeEncodeError in älteren Windows-Terminals bei Anime-Titeln."""
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def chunked(values: List[int], size: int) -> Iterable[List[int]]:
    """Teilt eine Liste in gleich große Batches auf."""
    for idx in range(0, len(values), size):
        yield values[idx : idx + size]


def safe_int(value: Any) -> Optional[int]:
    """Konvertiert einen Wert sicher nach int oder gibt None zurück."""
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
        return int(value)
    except (ValueError, TypeError):
        return None


def find_main_ranking_parquet(data_dir: Path, explicit_path: Optional[Path]) -> Path:
    """Findet automatisch die Haupt-Ranking-.parquet-Datei in data/processed/."""
    if explicit_path is not None:
        resolved_input = explicit_path
        if not resolved_input.exists() and not resolved_input.is_absolute():
            candidate = PROJECT_ROOT / explicit_path
            if candidate.exists():
                resolved_input = candidate
        if not resolved_input.exists():
            hint = ""
            if not explicit_path.is_absolute():
                hint = f" (auch geprüft: '{PROJECT_ROOT / explicit_path}')"
            raise FileNotFoundError(
                f"Die angegebene Datei wurde nicht gefunden: '{explicit_path}'{hint}"
            )
        return resolved_input

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Das Verzeichnis '{data_dir}' existiert nicht "
            f"(Arbeitsverzeichnis: '{Path.cwd()}'). "
            "Bitte führe zuerst das Scraping-/Parsing-Skript aus."
        )

    candidates = sorted(
        p for p in data_dir.glob("*.parquet") if p.name not in EXCLUDED_PARQUET_NAMES
    )
    if not candidates:
        raise FileNotFoundError(
            f"Keine geeignete Ranking-.parquet-Datei in '{data_dir}' gefunden "
            f"(ausgeschlossen: {sorted(EXCLUDED_PARQUET_NAMES)})."
        )

    # Bewerte Kandidaten, damit z. B. mal_top150.parquet vor enriched.parquet gewählt wird
    scored_candidates: List[Tuple[int, Path]] = []
    for path in candidates:
        try:
            # Nur Schema/Spalten über kurzes Einlesen prüfen
            cols = set(pd.read_parquet(path).columns)
        except Exception as exc:
            print(f"[WARN] Konnte '{path.name}' nicht prüfen: {exc}")
            continue

        if "mal_id" not in cols:
            continue

        score = 0
        if "rank" in cols and "snapshot_date" in cols:
            score += 10
        name_lower = path.name.lower()
        if "mal" in name_lower or "top" in name_lower:
            score += 5
        if name_lower == "enriched.parquet":
            score -= 2
        scored_candidates.append((score, path))

    if not scored_candidates:
        raise FileNotFoundError(
            f"Keine .parquet-Datei mit Spalte 'mal_id' in '{data_dir}' gefunden."
        )

    scored_candidates.sort(key=lambda pair: (-pair[0], pair[1].name))
    chosen = scored_candidates[0][1]
    if len(scored_candidates) > 1:
        others = [p.name for _, p in scored_candidates[1:]]
        print(f"[INFO] Automatisch gewählt: {chosen} (weitere Kandidaten: {others})")
    else:
        print(f"[INFO] Haupt-Ranking-Datei gefunden: {chosen}")
    return chosen


def extract_latest_titles(df: pd.DataFrame) -> Dict[int, str]:
    """Ermittelt pro mal_id den jeweils neuesten bekannten Titel aus dem Datensatz."""
    if "title" not in df.columns:
        return {}

    cols = ["mal_id", "title"] + (["snapshot_date"] if "snapshot_date" in df.columns else [])
    work = df[cols].copy()
    work["mal_id_num"] = pd.to_numeric(work["mal_id"], errors="coerce")
    work = work.dropna(subset=["mal_id_num", "title"]).copy()
    work["mal_id_num"] = work["mal_id_num"].astype(int)
    work["title"] = work["title"].astype(str).str.strip()
    work = work[work["title"] != ""]

    if "snapshot_date" in work.columns:
        work = work.sort_values(by="snapshot_date", kind="mergesort")

    latest = work.drop_duplicates(subset=["mal_id_num"], keep="last")
    return dict(zip(latest["mal_id_num"].tolist(), latest["title"].tolist()))


# =============================================================================
# Cache-Verwaltung & AniList GraphQL Client
# =============================================================================

def load_cache(cache_path: Path) -> Dict[str, Any]:
    """Lädt den lokalen AniList-Cache oder legt eine leere Struktur an."""
    empty: Dict[str, Any] = {"media": {}, "queried_ids": [], "missing_ids": []}
    if not cache_path.exists():
        return empty

    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Cache-Wurzel ist kein JSON-Objekt.")
        media = raw.get("media", {})
        queried = raw.get("queried_ids", [])
        missing = raw.get("missing_ids", [])
        if (
            not isinstance(media, dict)
            or not isinstance(queried, list)
            or not isinstance(missing, list)
        ):
            raise ValueError("Unerwartete Cache-Struktur.")
        return {
            "media": media,
            "queried_ids": queried,
            "missing_ids": missing,
        }
    except Exception as exc:
        backup_path = cache_path.with_suffix(".json.bak")
        print(f"[WARN] Cache '{cache_path}' konnte nicht gelesen werden ({exc}).")
        try:
            cache_path.replace(backup_path)
            print(f"[WARN] Defekter Cache wurde gesichert als '{backup_path}'. Starte neu.")
        except OSError:
            pass
        return empty


def save_cache(cache_path: Path, cache: Dict[str, Any]) -> None:
    """Speichert den Cache atomar über eine temporäre Datei."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Listen stabil sortiert & dedupliziert abspeichern
    payload = {
        "media": cache["media"],
        "queried_ids": sorted({int(x) for x in cache["queried_ids"]}),
        "missing_ids": sorted({int(x) for x in cache["missing_ids"]}),
    }
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(cache_path)


def merge_media_entry(
    existing: Optional[Dict[str, Any]],
    incoming: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Führt zwei AniList-Einträge mit derselben mal_id verlustfrei zusammen
    (Edge-Deduplizierung, falls selten zwei AniList-Objekte dieselbe idMal teilen).
    """
    if existing is None:
        return incoming

    merged = dict(existing)
    # Metadaten ergänzen, falls im bestehenden Eintrag leer
    if not merged.get("format") and incoming.get("format"):
        merged["format"] = incoming["format"]
    if not (merged.get("startDate") or {}).get("year") and (
        incoming.get("startDate") or {}
    ).get("year"):
        merged["startDate"] = incoming["startDate"]

    old_edges = ((existing.get("relations") or {}).get("edges")) or []
    new_edges = ((incoming.get("relations") or {}).get("edges")) or []
    seen_keys: Set[Tuple[Any, Any, Any, Any]] = set()
    combined_edges: List[Dict[str, Any]] = []

    for edge in old_edges + new_edges:
        node = edge.get("node") or {}
        key = (edge.get("relationType"), node.get("type"), node.get("idMal"), node.get("id"))
        if key not in seen_keys:
            seen_keys.add(key)
            combined_edges.append(edge)

    merged["relations"] = {"edges": combined_edges}
    return merged


class AniListClient:
    """Robuster GraphQL-Client mit Rate-Limit-Handling und Exponential Backoff."""

    def __init__(self, delay_sec: float = REQUEST_DELAY_SEC) -> None:
        self.delay_sec = delay_sec
        self._last_request_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "MAL-Franchise-Builder/1.0 (local research script)",
            }
        )

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.delay_sec:
            time.sleep(self.delay_sec - elapsed)

    def _post_graphql(self, variables: Dict[str, Any]) -> Dict[str, Any]:
        """Führt einen einzelnen GraphQL-Request inklusive Retry-Logik aus."""
        payload = {"query": GRAPHQL_QUERY, "variables": variables}

        for attempt in range(1, MAX_RETRIES + 1):
            self._respect_rate_limit()
            try:
                resp = self.session.post(
                    ANILIST_URL,
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SEC,
                )
                self._last_request_ts = time.monotonic()
            except requests.RequestException as exc:
                wait_sec = min(60.0, (2 ** attempt) * 1.5)
                print(
                    f"[WARN] Netzwerkfehler (Versuch {attempt}/{MAX_RETRIES}): {exc}. "
                    f"Warte {wait_sec:.1f}s ..."
                )
                if attempt == MAX_RETRIES:
                    raise
                time.sleep(wait_sec)
                continue

            # HTTP 429: Rate-Limit beachten
            if resp.status_code == 429:
                retry_after_raw = resp.headers.get("Retry-After")
                wait_sec: float
                try:
                    wait_sec = (
                        float(retry_after_raw) + 1.0
                        if retry_after_raw
                        else (2 ** attempt) * 5.0
                    )
                except ValueError:
                    wait_sec = (2 ** attempt) * 5.0
                wait_sec = max(wait_sec, 3.0)
                print(
                    f"[WARN] HTTP 429 (Rate Limit, Versuch {attempt}/{MAX_RETRIES}). "
                    f"Warte {wait_sec:.1f}s ..."
                )
                if attempt == MAX_RETRIES:
                    raise RuntimeError("AniList Rate Limit nach maximalen Retries nicht behoben.")
                time.sleep(wait_sec)
                continue

            # Transiente Server-Fehler
            if resp.status_code in {500, 502, 503, 504}:
                wait_sec = min(60.0, (2 ** attempt) * 2.5)
                print(
                    f"[WARN] HTTP {resp.status_code} (Versuch {attempt}/{MAX_RETRIES}). "
                    f"Warte {wait_sec:.1f}s ..."
                )
                if attempt == MAX_RETRIES:
                    raise RuntimeError(f"AniList Serverfehler HTTP {resp.status_code}.")
                time.sleep(wait_sec)
                continue

            if resp.status_code != 200:
                snippet = resp.text[:300].replace("\n", " ")
                raise RuntimeError(f"AniList HTTP {resp.status_code}: {snippet}")

            try:
                data = resp.json()
            except ValueError as exc:
                raise RuntimeError(f"Ungültige JSON-Antwort von AniList: {exc}") from exc

            # GraphQL-Fehler auf 200-Antwort abfangen (z. B. temporäres Limit)
            if data.get("errors"):
                err_msg = json.dumps(data["errors"], ensure_ascii=False)
                is_rate_limit = "429" in err_msg or "Too Many Requests" in err_msg
                if is_rate_limit and attempt < MAX_RETRIES:
                    wait_sec = (2 ** attempt) * 5.0
                    print(f"[WARN] GraphQL Rate Limit. Warte {wait_sec:.1f}s ...")
                    time.sleep(wait_sec)
                    continue
                if attempt < MAX_RETRIES:
                    wait_sec = (2 ** attempt) * 2.0
                    print(
                        f"[WARN] GraphQL-Fehler (Versuch {attempt}/{MAX_RETRIES}): "
                        f"{err_msg[:200]}"
                    )
                    time.sleep(wait_sec)
                    continue
                raise RuntimeError(f"AniList GraphQL-Fehler: {err_msg[:300]}")

            return data

        raise RuntimeError("Unerwarteter Abbruch in _post_graphql.")

    def fetch_batch(self, mal_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Lädt bis zu 50 mal_ids inklusive Pagination (falls Duplikate existieren)."""
        results: Dict[int, Dict[str, Any]] = {}
        page = 1

        while True:
            data = self._post_graphql({"ids": mal_ids, "page": page})
            page_obj = ((data.get("data") or {}).get("Page")) or {}
            media_list = page_obj.get("media") or []

            for media in media_list:
                mid = safe_int(media.get("idMal"))
                if mid is None:
                    continue
                results[mid] = merge_media_entry(results.get(mid), media)

            page_info = page_obj.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                break
            page += 1

        return results


def fetch_and_cache_ids(
    client: AniListClient,
    cache: Dict[str, Any],
    cache_path: Path,
    ids_to_fetch: List[int],
    label: str,
) -> None:
    """Lädt fehlende IDs in Batches und persistiert den Cache nach jedem Batch."""
    queried_set: Set[int] = {int(x) for x in cache["queried_ids"]}
    missing_set: Set[int] = {int(x) for x in cache["missing_ids"]}

    pending = sorted({int(x) for x in ids_to_fetch} - queried_set)
    if not pending:
        print(f"[INFO] {label}: Alle IDs bereits im Cache vorhanden.")
        return

    batches = list(chunked(pending, BATCH_SIZE))
    print(f"[INFO] {label}: Lade {len(pending)} IDs in {len(batches)} Batch(es) von AniList ...")

    for idx, batch in enumerate(batches, start=1):
        print(f"       Batch {idx}/{len(batches)} ({len(batch)} IDs) ...", flush=True)
        found = client.fetch_batch(batch)

        for mid, media in found.items():
            key = str(mid)
            cache["media"][key] = merge_media_entry(cache["media"].get(key), media)
            missing_set.discard(mid)

        for mid in batch:
            queried_set.add(mid)
            if mid not in found:
                missing_set.add(mid)

        cache["queried_ids"] = sorted(queried_set)
        cache["missing_ids"] = sorted(missing_set)
        # Sofort speichern, damit bei Abbruch nichts verloren geht
        save_cache(cache_path, cache)


def collect_reachable_neighbors(
    cache_media: Dict[str, Any],
    seed_ids: Set[int],
    allowed_relations: Set[str],
) -> Set[int]:
    """
    Sammelt alle über allowed_relations von seed_ids aus erreichbaren ANIME-mal_ids,
    damit in den Nachlade-Runden nur relevante Brücken-Staffeln geholt werden.
    """
    discovered: Set[int] = set(seed_ids)
    frontier: Set[int] = set(seed_ids)

    while frontier:
        next_frontier: Set[int] = set()
        for mid in frontier:
            media = cache_media.get(str(mid))
            if not media:
                continue
            edges = ((media.get("relations") or {}).get("edges")) or []
            for edge in edges:
                if edge.get("relationType") not in allowed_relations:
                    continue
                node = edge.get("node") or {}
                if node.get("type") != "ANIME":
                    continue
                neighbor_id = safe_int(node.get("idMal"))
                if neighbor_id is not None and neighbor_id not in discovered:
                    discovered.add(neighbor_id)
                    next_frontier.add(neighbor_id)
        frontier = next_frontier

    return discovered


# =============================================================================
# Union-Find-Clustering & Namensbestimmung
# =============================================================================

def start_date_sort_key(media: Dict[str, Any]) -> Tuple[int, int, int]:
    """Erstellt einen sortierbaren Datums-Schlüssel (unbekanntes Datum ans Ende)."""
    sd = media.get("startDate") or {}
    year = safe_int(sd.get("year")) or 9999
    month = safe_int(sd.get("month")) or 12
    day = safe_int(sd.get("day")) or 31
    return (year, month, day)


def choose_franchise_name(
    cluster_all_ids: List[int],
    franchise_id: int,
    cache_media: Dict[str, Any],
    has_prequel: Set[int],
    latest_titles: Dict[int, str],
) -> str:
    """
    Bestimmt einen stabilen, gut lesbaren Namen für ein Franchise:
    1. Manueller Override (FRANCHISE_NAME_OVERRIDES)
    2. Bevorzugt TV/Movie mit frühestem Startdatum (und ohne PREQUEL als Tie-Breaker)
    3. Fallback auf den neuesten Titel aus dem Ranking-Datensatz
    """
    # 1) Manuelle Overrides prüfen (franchise_id zuerst, dann deterministisch IDs)
    if franchise_id in FRANCHISE_NAME_OVERRIDES:
        return FRANCHISE_NAME_OVERRIDES[franchise_id]
    for mid in sorted(cluster_all_ids):
        if mid in FRANCHISE_NAME_OVERRIDES:
            return FRANCHISE_NAME_OVERRIDES[mid]

    # 2) Besten Wurzel-Eintrag aus den AniList-Metadaten wählen
    candidates: List[Tuple[Tuple[int, Tuple[int, int, int], int, int], str]] = []
    for mid in cluster_all_ids:
        media = cache_media.get(str(mid))
        if not media:
            continue
        title_obj = media.get("title") or {}
        name = (title_obj.get("romaji") or title_obj.get("english") or "").strip()
        if not name:
            name = latest_titles.get(mid, "").strip()
        if not name:
            continue

        fmt = str(media.get("format") or "").upper()
        fmt_prio = FORMAT_PRIORITY.get(fmt, 6)
        date_key = start_date_sort_key(media)
        prequel_prio = 1 if mid in has_prequel else 0
        candidates.append(((fmt_prio, date_key, prequel_prio, mid), name))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    # 3) Fallback auf Datensatz-Titel (falls komplett ohne AniList-Treffer)
    for mid in sorted(cluster_all_ids):
        if mid in latest_titles:
            return latest_titles[mid]
    return f"Franchise {franchise_id}"


def build_franchise_map(
    dataset_ids: Set[int],
    cache_media: Dict[str, Any],
    latest_titles: Dict[int, str],
    allowed_relations: Set[str],
) -> pd.DataFrame:
    """Führt das Union-Find-Clustering über alle erlaubten Relations durch."""
    uf = UnionFind()
    for mid in dataset_ids:
        uf.add(mid)

    has_prequel: Set[int] = set()

    # Nur Knoten verarbeiten, die von unseren Datensatz-IDs aus erreichbar sind
    reachable = collect_reachable_neighbors(cache_media, dataset_ids, allowed_relations)

    for src_id in sorted(reachable):
        media = cache_media.get(str(src_id))
        if not media:
            continue
        uf.add(src_id)
        edges = ((media.get("relations") or {}).get("edges")) or []
        for edge in edges:
            rel_type = edge.get("relationType")
            if rel_type not in allowed_relations:
                continue
            node = edge.get("node") or {}
            if node.get("type") != "ANIME":
                continue
            dst_id = safe_int(node.get("idMal"))
            if dst_id is None:
                continue

            uf.union(src_id, dst_id)

            if rel_type == "PREQUEL":
                has_prequel.add(src_id)
            elif rel_type == "SEQUEL":
                has_prequel.add(dst_id)

    # Alle Mitglieder pro Komponente sammeln (einmal gesamt, einmal nur aus dataset_ids)
    all_by_root: Dict[int, List[int]] = defaultdict(list)
    dataset_by_root: Dict[int, List[int]] = defaultdict(list)

    for mid in sorted(reachable):
        all_by_root[uf.find(mid)].append(mid)
    for mid in sorted(dataset_ids):
        dataset_by_root[uf.find(mid)].append(mid)

    rows: List[Dict[str, Any]] = []
    for root, ds_members in dataset_by_root.items():
        franchise_id = min(ds_members)
        cluster_size = len(ds_members)
        franchise_name = choose_franchise_name(
            cluster_all_ids=all_by_root[root],
            franchise_id=franchise_id,
            cache_media=cache_media,
            has_prequel=has_prequel,
            latest_titles=latest_titles,
        )
        for mid in ds_members:
            rows.append(
                {
                    "mal_id": int(mid),
                    "franchise_id": int(franchise_id),
                    "franchise_name": franchise_name,
                    "cluster_size": int(cluster_size),
                }
            )

    fmap = (
        pd.DataFrame(rows)
        .sort_values(
            by=["cluster_size", "franchise_name", "mal_id"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )
    return fmap


# =============================================================================
# Atomares Speichern & Zusammenführen mit den Datensätzen
# =============================================================================

def save_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Schreibt eine Parquet-Datei atomar über eine temporäre Datei."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)


def save_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Schreibt eine CSV-Datei atomar (UTF-8) über eine temporäre Datei."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    tmp_path.replace(path)


def build_and_save_master_dataset(
    main_parquet: Path,
    franchise_map: pd.DataFrame,
    latest_titles: Dict[int, str],
    master_parquet: Path = MASTER_PARQUET,
    master_csv: Path = MASTER_CSV,
) -> pd.DataFrame:
    """
    Erzeugt EINEN konsolidierten Master-Datensatz (mal_master.parquet / .csv),
    ohne die ursprünglichen Eingabedateien zu überschreiben. Vereint:
    - Alle Zeitreihen-Ranking-Spalten aus der Haupt-Ranking-Datei
    - 'canonical_title' (jeweils neuester Titel pro mal_id)
    - 'franchise_id', 'franchise_name', 'franchise_size' (nur Shows aus dem Datensatz)
    - Alle zusätzlichen Kennzahlen aus all_time_ranking.parquet/.csv (falls vorhanden)
    """
    df = pd.read_parquet(main_parquet).copy()
    original_len = len(df)

    # Eventuell vorhandene abgeleitete Spalten entfernen (für idempotente Re-Runs)
    stale_cols = [
        c
        for c in (
            "franchise_id",
            "franchise_name",
            "franchise_size",
            "cluster_size",
            "canonical_title",
        )
        if c in df.columns
    ]
    if stale_cols:
        df = df.drop(columns=stale_cols)

    df["_join_mal_id"] = pd.to_numeric(df["mal_id"], errors="coerce").astype("Int64")

    # 1) Kanonischen Titel (neuester bekannter Name pro mal_id) via Merge ergänzen
    title_lookup = pd.DataFrame(
        {
            "_join_mal_id": pd.Series(list(latest_titles.keys()), dtype="Int64"),
            "canonical_title": list(latest_titles.values()),
        }
    )
    master = df.merge(title_lookup, on="_join_mal_id", how="left")

    # 2) Franchise-Spalten anhängen (cluster_size wird als franchise_size geführt)
    f_lookup = franchise_map[["mal_id", "franchise_id", "franchise_name", "cluster_size"]].copy()
    f_lookup = f_lookup.rename(columns={"cluster_size": "franchise_size"})
    f_lookup["_join_mal_id"] = f_lookup["mal_id"].astype("Int64")
    f_lookup = f_lookup.drop(columns=["mal_id"])
    master = master.merge(f_lookup, on="_join_mal_id", how="left")

    # 3) Optionale All-Time-Ranking-Kennzahlen in denselben Datensatz integrieren
    at_df: Optional[pd.DataFrame] = None
    at_source: Optional[Path] = None
    if ALL_TIME_PARQUET.exists() and ALL_TIME_PARQUET.resolve() != main_parquet.resolve():
        at_df = pd.read_parquet(ALL_TIME_PARQUET)
        at_source = ALL_TIME_PARQUET
    elif ALL_TIME_CSV.exists() and ALL_TIME_CSV.resolve() != main_parquet.resolve():
        at_df = pd.read_csv(ALL_TIME_CSV)
        at_source = ALL_TIME_CSV

    if at_df is not None and at_source is not None and "mal_id" in at_df.columns:
        at_work = at_df.copy()
        at_work["_join_mal_id"] = pd.to_numeric(at_work["mal_id"], errors="coerce").astype("Int64")
        at_work = at_work.dropna(subset=["_join_mal_id"]).drop_duplicates(
            subset=["_join_mal_id"], keep="first"
        )

        # Kollidierende Spalten überspringen, damit keine _x/_y-Suffixe entstehen
        existing_cols = set(master.columns) - {"_join_mal_id"}
        ignored_cols = {
            "mal_id",
            "title",
            "franchise_id",
            "franchise_name",
            "franchise_size",
            "cluster_size",
        }
        extra_cols = [
            c
            for c in at_work.columns
            if c != "_join_mal_id" and c not in existing_cols and c not in ignored_cols
        ]

        if extra_cols:
            master = master.merge(
                at_work[["_join_mal_id"] + extra_cols],
                on="_join_mal_id",
                how="left",
            )
            print(f"[OK] All-Time-Kennzahlen aus '{at_source.name}' integriert: {extra_cols}")
        else:
            print(f"[INFO] Keine zusätzlichen Spalten in '{at_source.name}' gefunden.")
    else:
        print("[INFO] Keine all_time_ranking-Datei gefunden – Master enthält Ranking + Franchise.")

    master = master.drop(columns=["_join_mal_id"])

    # Saubere Integer-Typen für Franchise-Spalten sicherstellen
    for int_col in ("franchise_id", "franchise_size"):
        if int_col in master.columns:
            if master[int_col].notna().all():
                master[int_col] = master[int_col].astype("int64")
            else:
                master[int_col] = master[int_col].astype("Int64")

    if len(master) != original_len:
        raise RuntimeError(
            f"Zeilenzahl hat sich beim Bau des Master-Datensatzes geändert "
            f"({original_len} -> {len(master)})."
        )

    save_parquet_atomic(master, master_parquet)
    save_csv_atomic(master, master_csv)
    print(
        f"[OK] Konsolidierter Master-Datensatz gespeichert: "
        f"{master_parquet} & {master_csv} ({len(master)} Zeilen, {len(master.columns)} Spalten)"
    )
    return master


# =============================================================================
# Plausibilitäts-Ausgabe
# =============================================================================

def print_sanity_check(
    franchise_map: pd.DataFrame,
    latest_titles: Dict[int, str],
    missing_dataset_ids: List[int],
    total_dataset_ids: int,
) -> None:
    """Gibt eine kompakte Übersicht der 20 größten Franchises im Terminal aus."""
    num_franchises = franchise_map["franchise_id"].nunique()
    multi_entry = franchise_map[franchise_map["cluster_size"] > 1]["franchise_id"].nunique()

    print("\n" + "=" * 72)
    print("FRANCHISE-CLUSTERING – PLAUSIBILITÄTS-CHECK")
    print("=" * 72)
    print(f"Eindeutige mal_id im Datensatz : {total_dataset_ids}")
    print(f"Gefundene Franchises gesamt    : {num_franchises} ({multi_entry} mit >= 2 Einträgen)")
    print(f"Nicht auf AniList gefunden     : {len(missing_dataset_ids)}")
    if missing_dataset_ids:
        preview = ", ".join(str(x) for x in missing_dataset_ids[:25])
        suffix = " ..." if len(missing_dataset_ids) > 25 else ""
        print(f"  -> Fehlende mal_ids          : {preview}{suffix}")

    print("\nTop 20 größte Franchises:")
    print("-" * 72)

    grouped = (
        franchise_map.groupby(["franchise_id", "franchise_name", "cluster_size"], as_index=False)[
            "mal_id"
        ]
        .apply(lambda s: sorted(int(x) for x in s))
        .sort_values(by=["cluster_size", "franchise_name"], ascending=[False, True])
        .head(20)
    )

    for rank, row in enumerate(grouped.itertuples(index=False), start=1):
        titles = [latest_titles.get(mid, f"mal_id={mid}") for mid in row.mal_id]
        titles_str = " | ".join(titles)
        print(
            f"{rank:2d}. {row.franchise_name} "
            f"(ID: {row.franchise_id}, Einträge: {row.cluster_size})"
        )
        print(f"    -> {titles_str}")

    print("=" * 72)


# =============================================================================
# Hauptablauf
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baut API-basierte Anime-Franchise-Cluster via AniList GraphQL + Union-Find."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optionaler Pfad zur Haupt-Ranking-.parquet-Datei (sonst automatische Erkennung).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Überspringt alle API-Anfragen und berechnet Cluster sofort aus dem lokalen Cache.",
    )
    parser.add_argument(
        "--hops",
        type=int,
        default=MAX_EXPANSION_HOPS,
        help=f"Maximale Nachlade-Runden für Brücken-Staffeln (Standard: {MAX_EXPANSION_HOPS}).",
    )
    parser.add_argument(
        "--save-map",
        action="store_true",
        help="Speichert optional zusätzlich die separate Lookup-Tabelle franchise_map.parquet/.csv.",
    )
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()

    print(f"[INFO] Projekt-Wurzelverzeichnis: {PROJECT_ROOT}")

    # 1. Haupt-Datensatz finden und eindeutige mal_ids sammeln
    main_parquet = find_main_ranking_parquet(DATA_DIR, args.input)
    main_df = pd.read_parquet(main_parquet)
    if "mal_id" not in main_df.columns:
        raise SystemExit(f"[FEHLER] Spalte 'mal_id' fehlt in '{main_parquet}'.")

    raw_ids = pd.to_numeric(main_df["mal_id"], errors="coerce")
    invalid_count = int(raw_ids.isna().sum())
    if invalid_count > 0:
        print(f"[WARN] {invalid_count} Zeilen ohne gültige mal_id werden übersprungen.")

    dataset_ids: Set[int] = set(raw_ids.dropna().astype(int).unique().tolist())
    latest_titles = extract_latest_titles(main_df)
    print(f"[INFO] {len(dataset_ids)} eindeutige mal_ids aus '{main_parquet.name}' geladen.")
    print(f"[INFO] Aktive ALLOWED_RELATIONS: {sorted(ALLOWED_RELATIONS)}")

    # 2. Cache laden und bei Bedarf AniList GraphQL abfragen
    cache = load_cache(CACHE_PATH)

    if not args.offline:
        client = AniListClient(delay_sec=REQUEST_DELAY_SEC)
        # Runde 0: Alle IDs aus dem Datensatz laden
        fetch_and_cache_ids(
            client=client,
            cache=cache,
            cache_path=CACHE_PATH,
            ids_to_fetch=sorted(dataset_ids),
            label="Basis-IDs",
        )

        # Nachlade-Runden (2-Hop-Expansion): fehlende Zwischenstaffeln als Brücken laden
        queried_set = {int(x) for x in cache["queried_ids"]}
        for hop in range(1, max(0, args.hops) + 1):
            reachable = collect_reachable_neighbors(
                cache_media=cache["media"],
                seed_ids=dataset_ids,
                allowed_relations=ALLOWED_RELATIONS,
            )
            missing_neighbors = sorted(reachable - queried_set)
            if not missing_neighbors:
                print(f"[INFO] Hop {hop}: Keine neuen Brücken-IDs mehr nachzuladen.")
                break

            fetch_and_cache_ids(
                client=client,
                cache=cache,
                cache_path=CACHE_PATH,
                ids_to_fetch=missing_neighbors,
                label=f"Brücken-Expansion Hop {hop}",
            )
            queried_set = {int(x) for x in cache["queried_ids"]}
    else:
        print("[INFO] Offline-Modus aktiv: Überspringe AniList-API-Abfragen.")

    # 3. Union-Find-Clustering durchführen
    franchise_map = build_franchise_map(
        dataset_ids=dataset_ids,
        cache_media=cache["media"],
        latest_titles=latest_titles,
        allowed_relations=ALLOWED_RELATIONS,
    )

    # 4. EINEN konsolidierten Master-Datensatz erzeugen (Originaldateien bleiben unberührt)
    build_and_save_master_dataset(
        main_parquet=main_parquet,
        franchise_map=franchise_map,
        latest_titles=latest_titles,
        master_parquet=MASTER_PARQUET,
        master_csv=MASTER_CSV,
    )

    if args.save_map:
        save_parquet_atomic(franchise_map, FRANCHISE_MAP_PARQUET)
        save_csv_atomic(franchise_map, FRANCHISE_MAP_CSV)
        print(
            f"[OK] Optionale Lookup-Tabelle gespeichert: "
            f"{FRANCHISE_MAP_PARQUET} & {FRANCHISE_MAP_CSV}"
        )

    # 5. Plausibilitäts-Check ausgeben
    missing_dataset_ids = sorted(
        mid for mid in dataset_ids if str(mid) not in cache["media"]
    )
    print_sanity_check(
        franchise_map=franchise_map,
        latest_titles=latest_titles,
        missing_dataset_ids=missing_dataset_ids,
        total_dataset_ids=len(dataset_ids),
    )


if __name__ == "__main__":
    main()