"""
viz_franchise.py
================
Erzeugt aus dem konsolidierten Master-Datensatz (data/processed/mal_master.parquet)
ein vollständiges, interaktives HTML-Dashboard zur Franchise-Dominanz auf
MyAnimeList – ganz ohne laufenden Server direkt im Browser nutzbar.

Highlights & Features:
1. Vier umschaltbare Dominanz-Metriken:
   - Macht-Index (%)  : Quadratisch gewichteter Rang-Anteil (Top-Plätze zählen stärker)
   - Anteil (%)       : Prozentualer Anteil an den im Monat vorhandenen Plätzen
   - Plätze (Anzahl)  : Absolute Anzahl gleichzeitiger Einträge
   - Community (%)    : Anteil an den Gesamt-Members (falls Spalte vorhanden)
2. Dynamische Filter direkt im Browser (ohne Skript-Neustart):
   - Ranking-Tiefe: Top 10 / 25 / 50 / 100 / 150 (filtert unvollständige Monate sauber aus)
   - Top-K-Auswahl (5–20) + „Sonstige“-Toggle
   - Zeitraum-Presets (Gesamt, Ab 2015, Letzte 5/3 Jahre) + Von/Bis-Jahr
   - Glättung (Roh, 3 Mon., 6 Mon.)
   - Ansicht: Gestapelte Fläche vs. Verlaufslinien
3. Fokus & Detail-Analyse:
   - Klick auf Fläche, Linie, Chip oder Leaderboard-Zeile pinnt ein Franchise
     (auch Mehrfachvergleiche möglich; Rest verblasst dezent)
   - Live-Suche holt selbst kleinere Franchises außerhalb der Top-K in den Chart
   - Detail-Inspektor zeigt alle zugeordneten Staffeln/Filme inkl. MAL-Links
     (perfekt zur Qualitätsprüfung des AniList-Clusterings)
4. Zweites Insight-Diagramm (Vielfalt & Monopol-Check über die Zeit):
   - Einzigartige Franchises, Top-5-Machtanteil (CR5) und Sequel- vs. Einzelwerk-Anteil
5. Sortierbares Leaderboard mit Inline-Balken, Mini-Suche und CSV-Export.
6. Dark-/Light-Theme-Umschalter und optionale Offline-Einbettung (--embed-plotly).

Aufruf:
    python src/viz_franchise.py --open
    python viz_franchise.py --open                  # wenn Terminal in src/ steht
    python src/viz_franchise.py --embed-plotly      # Plotly komplett offline einbetten
    python src/viz_franchise.py --power-exponent 3.0
    python src/viz_franchise.py --input data/processed/mal_master.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "[FEHLER] Benötigte Pakete ('pandas', 'numpy', 'pyarrow') fehlen. "
        "Bitte installiere sie mit: pip install pandas numpy pyarrow"
    ) from exc


# =============================================================================
# Pfad-Auflösung – funktioniert aus Projekt-Root und direkt aus 'src/'
# =============================================================================

def resolve_project_root() -> Path:
    """Ermittelt das Projekt-Wurzelverzeichnis robust relativ zur Skriptdatei."""
    script_dir = Path(__file__).resolve().parent
    if script_dir.name.lower() == "src":
        return script_dir.parent
    if (script_dir / "data").exists():
        return script_dir
    if (Path.cwd() / "data").exists():
        return Path.cwd()
    return script_dir


PROJECT_ROOT = resolve_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "charts" / "franchise_dominance.html"
DEFAULT_POWER_EXPONENT = 2.0
MAX_SUPPORTED_RANK = 150

# Kontrastreiche, farbfreundliche 24-Farben-Palette (lesbar auf Dark & Light)
FRANCHISE_PALETTE: List[str] = [
    "#38bdf8", "#f97316", "#a855f7", "#22c55e", "#f43f5e", "#eab308",
    "#14b8a6", "#ec4899", "#6366f1", "#84cc16", "#fb7185", "#06b6d4",
    "#f59e0b", "#8b5cf6", "#10b981", "#e879f9", "#60a5fa", "#fb923c",
    "#4ade80", "#facc15", "#2dd4bf", "#c084fc", "#f87171", "#34d399",
]


def configure_console_encoding() -> None:
    """Verhindert UnicodeEncodeError in Windows-Terminals bei Sonderzeichen in Titeln."""
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# =============================================================================
# Eingabedatei erkennen & sauber laden
# =============================================================================

def resolve_input_path(explicit: Optional[Path]) -> Path:
    """Sucht den konsolidierten Master-Datensatz (mal_master.parquet / .csv)."""
    if explicit is not None:
        candidate = explicit
        if not candidate.exists() and not candidate.is_absolute():
            rel = PROJECT_ROOT / explicit
            if rel.exists():
                candidate = rel
        if not candidate.exists():
            raise FileNotFoundError(
                f"Die angegebene Eingabedatei wurde nicht gefunden: '{explicit}'."
            )
        return candidate

    preferred = [
        DATA_DIR / "mal_master.parquet",
        DATA_DIR / "mal_master.csv",
    ]
    for path in preferred:
        if path.exists():
            return path

    # Fallback: andere Parquet-Datei mit franchise_id und rank suchen
    if DATA_DIR.exists():
        for path in sorted(DATA_DIR.glob("*.parquet")):
            try:
                cols = set(pd.read_parquet(path).columns)
            except Exception:
                continue
            if {"mal_id", "rank", "snapshot_date", "franchise_id", "franchise_name"}.issubset(cols):
                return path

    raise FileNotFoundError(
        f"Kein passender Master-Datensatz in '{DATA_DIR}' gefunden.\n"
        "Bitte führe zuerst 'python src/get_franchiseData.py' aus, um "
        "'data/processed/mal_master.parquet' zu erzeugen."
    )


def load_dataframe(path: Path) -> pd.DataFrame:
    """Lädt Parquet oder CSV mit verständlicher Fehlermeldung."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8")
    raise ValueError(f"Nicht unterstütztes Dateiformat: '{path.suffix}' (erwartet .parquet oder .csv).")


def safe_text(value: Any, fallback: str = "") -> str:
    """Konvertiert beliebige Zellen sicher in einen bereinigten String."""
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text if text else fallback


# =============================================================================
# Daten-Aufbereitung für das kompakte Browser-Payload
# =============================================================================

def build_dashboard_payload(
    df: pd.DataFrame,
    source_name: str,
    power_exponent: float,
    max_rank: int = MAX_SUPPORTED_RANK,
) -> Dict[str, Any]:
    """
    Normalisiert den Datensatz und komprimiert ihn in eine strukturierte,
    schnell filterbare JSON-Struktur für das interaktive HTML-Dashboard.
    """
    required_cols = {"snapshot_date", "rank", "mal_id", "franchise_id", "franchise_name"}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(
            f"Dem Datensatz fehlen erforderliche Spalten: {missing}. "
            "Bitte erstelle den Master-Datensatz mit 'python src/get_franchiseData.py'."
        )

    work = df.copy()

    # Pflichtspalten bereinigen
    work["_date"] = pd.to_datetime(work["snapshot_date"], errors="coerce")
    work["_rank"] = pd.to_numeric(work["rank"], errors="coerce")
    work["_mal_id"] = pd.to_numeric(work["mal_id"], errors="coerce")
    work["_fid"] = pd.to_numeric(work["franchise_id"], errors="coerce")
    work = work.dropna(subset=["_date", "_rank", "_mal_id", "_fid"]).copy()

    work["_rank"] = work["_rank"].astype(int)
    work["_mal_id"] = work["_mal_id"].astype(int)
    work["_fid"] = work["_fid"].astype(int)
    work = work[(work["_rank"] >= 1) & (work["_rank"] <= max_rank)].copy()

    if work.empty:
        raise ValueError(f"Keine gültigen Ranking-Zeilen (Rang 1 bis {max_rank}) im Datensatz vorhanden.")

    # Optionale Spalten sauber vereinheitlichen
    title_col = "canonical_title" if "canonical_title" in work.columns else ("title" if "title" in work.columns else None)
    if title_col is not None:
        work["_title"] = work[title_col].apply(lambda v: safe_text(v, ""))
        # Falls canonical_title vereinzelt leer ist, auf title zurückfallen
        if title_col == "canonical_title" and "title" in work.columns:
            fallback_titles = work["title"].apply(lambda v: safe_text(v, ""))
            work["_title"] = np.where(work["_title"] != "", work["_title"], fallback_titles)
    else:
        work["_title"] = work["_mal_id"].apply(lambda mid: f"Anime {mid}")

    work["_fname"] = work["franchise_name"].apply(lambda v: safe_text(v, "Unbekannt"))

    if "score" in work.columns:
        work["_score"] = pd.to_numeric(work["score"], errors="coerce")
        has_score = bool(work["_score"].notna().any())
    else:
        work["_score"] = np.nan
        has_score = False

    if "members" in work.columns:
        work["_members"] = pd.to_numeric(work["members"], errors="coerce")
        has_members = bool(work["_members"].notna().any())
    else:
        work["_members"] = np.nan
        has_members = False

    type_col = "anime_type" if "anime_type" in work.columns else ("type" if "type" in work.columns else None)
    if type_col is not None:
        work["_type"] = work[type_col].apply(lambda v: safe_text(v, "–"))
        has_type = bool((work["_type"] != "–").any())
    else:
        work["_type"] = "–"
        has_type = False

    if "aired" in work.columns:
        work["_aired"] = work["aired"].apply(lambda v: safe_text(v, "–"))
    else:
        work["_aired"] = "–"

    # Alle Seiten (p1/p2/p3) desselben Kalendermonats zusammenführen!
    # Grund: Die Wayback Machine archiviert topanime.php (p1), ?limit=50 (p2) und
    # ?limit=100 (p3) oft an unterschiedlichen Tagen desselben Monats. Eine Filterung
    # auf genau ein exaktes snapshot_date würde p1 wegwerfen oder ganze Monate verlieren.
    work["_ym"] = work["_date"].dt.to_period("M").astype(str)
    days_per_month = work.groupby("_ym")["_date"].nunique()
    merged_months = int((days_per_month > 1).sum())

    rows_before_dedup = len(work)
    # Neuestes Datum je (Monat, Rang) und (Monat, mal_id) bevorzugen, um Doppelzählungen
    # bei kleinen Rangverschiebungen zwischen p1-Tag und p2-Tag sauber zu bereinigen.
    work = work.sort_values(
        by=["_ym", "_date", "_rank"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    work = work.drop_duplicates(subset=["_ym", "_rank"], keep="first")
    work = work.drop_duplicates(subset=["_ym", "_mal_id"], keep="first")
    dedup_overlap_rows = rows_before_dedup - len(work)

    if merged_months > 0:
        print(
            f"[INFO] {merged_months} Monate hatten p1/p2/p3 an verschiedenen Archiv-Tagen "
            f"und wurden monatsweise zusammengeführt ({dedup_overlap_rows} Überlappungen bereinigt)."
        )

    unique_yms = sorted(work["_ym"].unique().tolist())
    ym_to_idx: Dict[str, int] = {ym: i for i, ym in enumerate(unique_yms)}
    # Einheitliche Monatsachse (erster Tag des Monats) verhindert Datums-Sprünge
    dates_str = [f"{ym}-01" for ym in unique_yms]
    years = sorted({int(s[:4]) for s in dates_str})

    work["_m_idx"] = work["_ym"].map(ym_to_idx).astype(int)

    # Tatsächliche Abdeckung von der Spitze her prüfen (verhindert, dass p2+p3 ohne p1
    # fälschlich als „100 Einträge = vollständige Top 100“ durchrutschen).
    date_max_rank: List[int] = [0] * len(unique_yms)
    for m_idx, grp in work.groupby("_m_idx"):
        ranks_set = set(grp["_rank"].tolist())
        if not any(r in ranks_set for r in range(1, 6)):
            date_max_rank[int(m_idx)] = 0
            continue
        best_cov = 0
        for c in (10, 25, 50, 100, 150):
            present = sum(1 for r in ranks_set if 1 <= r <= c)
            need = c if c <= 10 else int(c * 0.9)
            if present >= need:
                best_cov = c
        date_max_rank[int(m_idx)] = best_cov

    # Globales All-Time-Macht-Ranking der Franchises für stabile, konsistente Farben
    work["_global_pow"] = np.power(
        (max_rank + 1.0 - work["_rank"]) / float(max_rank),
        power_exponent,
    )
    f_names = (
        work.sort_values("_m_idx")
        .drop_duplicates(subset=["_fid"], keep="last")
        .set_index("_fid")["_fname"]
        .to_dict()
    )
    f_entry_counts = work.groupby("_fid")["_mal_id"].nunique().to_dict()
    f_power_sum = work.groupby("_fid")["_global_pow"].sum().sort_values(ascending=False)

    ordered_fids = [int(fid) for fid in f_power_sum.index.tolist()]
    fid_to_idx: Dict[int, int] = {fid: idx for idx, fid in enumerate(ordered_fids)}

    franchises_list: List[List[Any]] = []
    for idx, fid in enumerate(ordered_fids):
        color = FRANCHISE_PALETTE[idx % len(FRANCHISE_PALETTE)]
        franchises_list.append([
            fid,
            str(f_names.get(fid, f"Franchise {fid}")),
            color,
            int(f_entry_counts.get(fid, 1)),
        ])

    # Eindeutige Anime-Einträge (Staffeln/Filme/OVAs) für Detail-Inspektor & Hover-Tooltips
    work_sorted = work.sort_values(by=["_mal_id", "_m_idx"], kind="mergesort")
    entry_rows: List[List[Any]] = []
    mal_to_eidx: Dict[int, int] = {}

    for mal_id, grp in work_sorted.groupby("_mal_id", sort=True):
        mid = int(mal_id)
        last_row = grp.iloc[-1]
        fid = int(last_row["_fid"])
        f_idx = fid_to_idx[fid]
        title = safe_text(last_row["_title"], f"Anime {mid}")
        atype = safe_text(last_row["_type"], "–")
        aired = safe_text(last_row["_aired"], "–")
        best_rank = int(grp["_rank"].min())

        valid_scores = grp["_score"].dropna()
        latest_score = round(float(valid_scores.iloc[-1]), 2) if not valid_scores.empty else None

        valid_members = grp["_members"].dropna()
        latest_members = int(round(float(valid_members.iloc[-1]))) if not valid_members.empty else None

        months_present = int(grp["_m_idx"].nunique())
        first_m = int(grp["_m_idx"].min())
        last_m = int(grp["_m_idx"].max())

        e_idx = len(entry_rows)
        mal_to_eidx[mid] = e_idx
        entry_rows.append([
            mid,
            f_idx,
            title,
            atype,
            aired,
            best_rank,
            latest_score,
            latest_members,
            months_present,
            first_m,
            last_m,
        ])

    # Kompakte Monats-Records: records[m] = [[f_idx, e_idx, rank, score|null, members|null], ...]
    # zip() über die Spaltenlisten vermeidet das pandas-itertuples()-Verhalten,
    # bei dem Spaltennamen mit führendem Unterstrich (z. B. '_m_idx') umbenannt werden.
    records: List[List[List[Any]]] = [[] for _ in range(len(unique_yms))]
    rec_df = work.sort_values(by=["_m_idx", "_rank"], kind="mergesort")
    for m_idx, fid, mal_id, rank_val, score_raw, members_raw in zip(
        rec_df["_m_idx"].tolist(),
        rec_df["_fid"].tolist(),
        rec_df["_mal_id"].tolist(),
        rec_df["_rank"].tolist(),
        rec_df["_score"].tolist(),
        rec_df["_members"].tolist(),
    ):
        score_val = None if pd.isna(score_raw) else round(float(score_raw), 2)
        members_val = None if pd.isna(members_raw) else int(round(float(members_raw)))
        records[int(m_idx)].append([
            fid_to_idx[int(fid)],
            mal_to_eidx[int(mal_id)],
            int(rank_val),
            score_val,
            members_val,
        ])

    # Sinnvolle Cutoff-Stufen bestimmen (nur bis zur tatsächlich im Datensatz vorhandenen Tiefe)
    max_observed = max(date_max_rank) if date_max_rank else 0
    possible_cutoffs = [10, 25, 50, 100, 150]
    available_cutoffs = [c for c in possible_cutoffs if c <= max(max_observed, 10)]
    if not available_cutoffs:
        available_cutoffs = [10]

    default_cutoff = 50 if 50 in available_cutoffs else available_cutoffs[-1]

    payload: Dict[str, Any] = {
        "meta": {
            "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "source_file": source_name,
            "power_exponent": float(power_exponent),
            "has_score": has_score,
            "has_members": has_members,
            "has_type": has_type,
            "min_date": dates_str[0],
            "max_date": dates_str[-1],
            "years": years,
            "total_months": len(dates_str),
            "total_franchises": len(franchises_list),
            "total_entries": len(entry_rows),
            "available_cutoffs": available_cutoffs,
            "default_cutoff": default_cutoff,
            "max_observed_rank": int(max_observed),
        },
        "dates": dates_str,
        "date_max_rank": date_max_rank,
        "franchises": franchises_list,
        "entries": entry_rows,
        "records": records,
    }
    return payload


# =============================================================================
# HTML/CSS/JS-Template des Dashboards
# =============================================================================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="de" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MyAnimeList – Franchise-Dominanz</title>
  __PLOTLY_SCRIPT_TAG__
  <style>
    :root {
      --bg: #0b1120;
      --bg-elev: #111827;
      --bg-card: #151e31;
      --bg-input: #0f172a;
      --border: #25324a;
      --border-soft: #1d283d;
      --text: #e2e8f0;
      --text-muted: #94a3b8;
      --text-dim: #64748b;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.14);
      --warn-bg: rgba(245, 158, 11, 0.12);
      --warn-border: rgba(245, 158, 11, 0.35);
      --warn-text: #fcd34d;
      --shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
      --radius: 14px;
      --radius-sm: 9px;
      --grid-color: rgba(148, 163, 184, 0.12);
    }

    [data-theme="light"] {
      --bg: #f1f5f9;
      --bg-elev: #ffffff;
      --bg-card: #ffffff;
      --bg-input: #f8fafc;
      --border: #cbd5e1;
      --border-soft: #e2e8f0;
      --text: #0f172a;
      --text-muted: #475569;
      --text-dim: #64748b;
      --accent: #0284c7;
      --accent-soft: rgba(2, 132, 199, 0.1);
      --warn-bg: rgba(245, 158, 11, 0.1);
      --warn-border: rgba(217, 119, 6, 0.35);
      --warn-text: #92400e;
      --shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
      --grid-color: rgba(100, 116, 139, 0.16);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }

    .container {
      max-width: 1520px;
      margin: 0 auto;
      padding: 20px 22px 48px;
    }

    /* Header */
    .header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      margin-bottom: 18px;
    }

    .header-title h1 {
      margin: 0;
      font-size: 1.55rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .header-badge {
      font-size: 0.72rem;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.25);
    }

    .header-sub {
      margin: 4px 0 0;
      font-size: 0.85rem;
      color: var(--text-muted);
    }

    .header-actions {
      display: flex;
      gap: 8px;
      align-items: center;
    }

    /* Buttons & Inputs */
    button, select, input[type="text"], input[type="search"] {
      font-family: inherit;
      font-size: 0.83rem;
      color: var(--text);
      background: var(--bg-input);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 6px 10px;
      transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.08s ease;
    }

    button:hover, select:hover, input:hover {
      border-color: var(--accent);
    }

    button {
      cursor: pointer;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }

    button:active { transform: translateY(1px); }

    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #0b1120;
      font-weight: 600;
    }

    [data-theme="light"] button.primary { color: #ffffff; }

    button.ghost {
      background: transparent;
      border-color: var(--border);
    }

    button.active, .seg-btn.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
      font-weight: 600;
    }

    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    /* KPI Row */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }

    .kpi-card {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-radius: var(--radius);
      padding: 13px 15px;
      box-shadow: var(--shadow);
    }

    .kpi-label {
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin-bottom: 4px;
    }

    .kpi-value {
      font-size: 1.28rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .kpi-note {
      margin-top: 2px;
      font-size: 0.75rem;
      color: var(--text-dim);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Card */
    .card {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 16px;
      margin-bottom: 16px;
    }

    /* Controls Panel */
    .controls-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 14px 18px;
      align-items: flex-end;
    }

    .ctrl-group {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .ctrl-label {
      font-size: 0.7rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }

    .seg-row {
      display: inline-flex;
      gap: 4px;
      flex-wrap: wrap;
    }

    .seg-btn {
      padding: 6px 10px;
      font-size: 0.8rem;
      border-radius: var(--radius-sm);
    }

    .inline-pair {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }

    .checkbox-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 6px 10px;
      background: var(--bg-input);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      cursor: pointer;
      font-size: 0.81rem;
      user-select: none;
    }

    .checkbox-pill input {
      accent-color: var(--accent);
      margin: 0;
      cursor: pointer;
    }

    .search-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--border-soft);
    }

    .search-row input[type="text"] {
      min-width: 260px;
      flex: 1 1 260px;
      max-width: 400px;
    }

    .chips-wrap {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
      flex: 1 1 auto;
    }

    .chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.77rem;
      font-weight: 500;
      background: var(--bg-input);
      border: 1px solid var(--border);
      cursor: pointer;
      user-select: none;
    }

    .chip:hover { border-color: var(--accent); }
    .chip .dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      flex-shrink: 0;
    }

    .chip .remove {
      opacity: 0.65;
      font-weight: 700;
      margin-left: 2px;
    }

    .notice-banner {
      display: none;
      margin-top: 12px;
      padding: 8px 12px;
      border-radius: var(--radius-sm);
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-text);
      font-size: 0.8rem;
    }

    .notice-banner.visible { display: block; }

    /* Main Workspace Grid: Chart + Inspector */
    .workspace-grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 16px;
      align-items: start;
      margin-bottom: 16px;
    }

    .card-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 10px;
    }

    .card-title {
      margin: 0;
      font-size: 1rem;
      font-weight: 650;
      letter-spacing: -0.01em;
    }

    .card-sub {
      font-size: 0.78rem;
      color: var(--text-muted);
    }

    #main-chart {
      width: 100%;
      height: 520px;
    }

    #diversity-chart {
      width: 100%;
      height: 290px;
    }

    .empty-state {
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
      height: 100%;
      min-height: 220px;
      color: var(--text-muted);
      padding: 20px;
      font-size: 0.9rem;
    }

    /* Inspector Panel */
    .inspector-card {
      position: sticky;
      top: 16px;
      max-height: 600px;
      display: flex;
      flex-direction: column;
    }

    .inspector-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      margin-bottom: 10px;
    }

    .inspector-stats {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 12px;
    }

    .stat-mini {
      background: var(--bg-input);
      border: 1px solid var(--border-soft);
      border-radius: var(--radius-sm);
      padding: 8px 10px;
    }

    .stat-mini .lbl {
      font-size: 0.68rem;
      text-transform: uppercase;
      color: var(--text-dim);
      letter-spacing: 0.04em;
    }

    .stat-mini .val {
      font-size: 0.98rem;
      font-weight: 700;
      margin-top: 2px;
    }

    .entry-list {
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 7px;
      padding-right: 4px;
      flex: 1 1 auto;
    }

    .entry-item {
      background: var(--bg-input);
      border: 1px solid var(--border-soft);
      border-radius: var(--radius-sm);
      padding: 8px 10px;
      font-size: 0.79rem;
    }

    .entry-item-title {
      font-weight: 600;
      margin-bottom: 3px;
      word-break: break-word;
    }

    .entry-item-title a {
      color: var(--text);
      text-decoration: none;
    }

    .entry-item-title a:hover {
      color: var(--accent);
      text-decoration: underline;
    }

    .entry-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px 10px;
      color: var(--text-muted);
      font-size: 0.73rem;
    }

    .quick-pins {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-top: 10px;
    }

    /* Table */
    .table-toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
    }

    .table-scroll {
      overflow-x: auto;
      max-height: 440px;
      overflow-y: auto;
      border: 1px solid var(--border-soft);
      border-radius: var(--radius-sm);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }

    thead th {
      position: sticky;
      top: 0;
      background: var(--bg-elev);
      color: var(--text-muted);
      text-align: left;
      font-weight: 600;
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      cursor: pointer;
      user-select: none;
      white-space: nowrap;
      z-index: 2;
    }

    thead th:hover { color: var(--accent); }
    thead th.num, tbody td.num { text-align: right; font-variant-numeric: tabular-nums; }

    tbody tr {
      border-bottom: 1px solid var(--border-soft);
      cursor: pointer;
      transition: background-color 0.1s ease;
    }

    tbody tr:hover { background: var(--accent-soft); }
    tbody tr.pinned-row { background: rgba(56, 189, 248, 0.16); }

    tbody td {
      padding: 8px 12px;
      white-space: nowrap;
    }

    .franchise-cell {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 500;
      max-width: 310px;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      flex-shrink: 0;
    }

    .bar-wrap {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      justify-content: flex-end;
      width: 100%;
    }

    .inline-bar-bg {
      width: 84px;
      height: 7px;
      border-radius: 999px;
      background: var(--border-soft);
      overflow: hidden;
      flex-shrink: 0;
    }

    .inline-bar-fill {
      height: 100%;
      border-radius: 999px;
    }

    .footer-note {
      margin-top: 12px;
      font-size: 0.75rem;
      color: var(--text-dim);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
    }

    /* Toast */
    #status-toast {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: var(--bg-elev);
      color: var(--text);
      border: 1px solid var(--accent);
      border-radius: var(--radius-sm);
      padding: 9px 14px;
      font-size: 0.82rem;
      box-shadow: var(--shadow);
      opacity: 0;
      transform: translateY(10px);
      pointer-events: none;
      transition: opacity 0.2s ease, transform 0.2s ease;
      z-index: 999;
    }

    #status-toast.show {
      opacity: 1;
      transform: translateY(0);
    }

    /* Responsive */
    @media (max-width: 1180px) {
      .workspace-grid {
        grid-template-columns: 1fr;
      }
      .inspector-card {
        position: static;
        max-height: 440px;
      }
      .kpi-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }
    }

    @media (max-width: 720px) {
      .container { padding: 14px 12px 36px; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      #main-chart { height: 420px; }
      .inline-bar-bg { display: none; }
    }
  </style>
</head>
<body>
  <div class="container">
    <!-- Header -->
    <header class="header">
      <div class="header-title">
        <h1>
          MyAnimeList Franchise-Dominanz
          <span class="header-badge" id="meta-badge">Datensatz</span>
        </h1>
        <p class="header-sub" id="meta-subtitle">Lade Daten …</p>
      </div>
      <div class="header-actions">
        <button id="btn-theme" class="ghost" title="Dark-/Light-Mode umschalten">🌙 Dunkel</button>
      </div>
    </header>

    <!-- KPI Row -->
    <section class="kpi-grid" aria-label="Kennzahlen">
      <div class="kpi-card">
        <div class="kpi-label">Dominantestes Franchise</div>
        <div class="kpi-value" id="kpi-top-name">–</div>
        <div class="kpi-note" id="kpi-top-note">–</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Aktive Monate</div>
        <div class="kpi-value" id="kpi-months">–</div>
        <div class="kpi-note" id="kpi-months-note">–</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Ø Top-5 Machtanteil</div>
        <div class="kpi-value" id="kpi-cr5">–</div>
        <div class="kpi-note" id="kpi-cr5-note">Konzentration</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Ø Franchises / Monat</div>
        <div class="kpi-value" id="kpi-unique">–</div>
        <div class="kpi-note" id="kpi-unique-note">Vielfalt im Bereich</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Ø Sequel-/Mehrfachanteil</div>
        <div class="kpi-value" id="kpi-sequel">–</div>
        <div class="kpi-note" id="kpi-sequel-note">Plätze in Mehrfach-Reihen</div>
      </div>
    </section>

    <!-- Controls -->
    <section class="card" aria-label="Filter und Einstellungen">
      <div class="controls-grid">
        <div class="ctrl-group">
          <span class="ctrl-label">Metrik</span>
          <div class="seg-row" id="metric-group">
            <button class="seg-btn active" data-metric="power">Macht-Index (%)</button>
            <button class="seg-btn" data-metric="share">Anteil (%)</button>
            <button class="seg-btn" data-metric="count">Plätze (Anzahl)</button>
            <button class="seg-btn" data-metric="members" id="btn-metric-members">Community (%)</button>
          </div>
        </div>

        <div class="ctrl-group">
          <span class="ctrl-label">Ranking-Tiefe</span>
          <select id="sel-cutoff"></select>
        </div>

        <div class="ctrl-group">
          <span class="ctrl-label">Top-K Franchises</span>
          <select id="sel-topk">
            <option value="5">Top 5</option>
            <option value="8">Top 8</option>
            <option value="10" selected>Top 10</option>
            <option value="12">Top 12</option>
            <option value="15">Top 15</option>
            <option value="20">Top 20</option>
          </select>
        </div>

        <div class="ctrl-group">
          <span class="ctrl-label">Zeitraum</span>
          <div class="inline-pair">
            <div class="seg-row" id="preset-group">
              <button class="seg-btn active" data-preset="all">Gesamt</button>
              <button class="seg-btn" data-preset="2015">Ab 2015</button>
              <button class="seg-btn" data-preset="5y">5 J.</button>
              <button class="seg-btn" data-preset="3y">3 J.</button>
            </div>
            <select id="sel-from-year" title="Startjahr"></select>
            <span style="color: var(--text-dim);">–</span>
            <select id="sel-to-year" title="Endjahr"></select>
          </div>
        </div>

        <div class="ctrl-group">
          <span class="ctrl-label">Glättung</span>
          <div class="seg-row" id="smooth-group">
            <button class="seg-btn active" data-smooth="1">Roh</button>
            <button class="seg-btn" data-smooth="3">3 Mon.</button>
            <button class="seg-btn" data-smooth="6">6 Mon.</button>
          </div>
        </div>

        <div class="ctrl-group">
          <span class="ctrl-label">Ansicht</span>
          <div class="seg-row" id="mode-group">
            <button class="seg-btn active" data-mode="area">Fläche</button>
            <button class="seg-btn" data-mode="lines">Linien</button>
          </div>
        </div>

        <div class="ctrl-group">
          <span class="ctrl-label">Option</span>
          <label class="checkbox-pill">
            <input type="checkbox" id="chk-other" checked />
            „Sonstige“ anzeigen
          </label>
        </div>
      </div>

      <div class="search-row">
        <input
          type="text"
          id="input-search"
          list="franchise-datalist"
          placeholder="Franchise suchen & pinnen (z. B. Gintama, Monogatari …)"
          autocomplete="off"
        />
        <datalist id="franchise-datalist"></datalist>
        <button id="btn-pin" class="primary">Pinnen / Fokus</button>
        <button id="btn-reset-pins" class="ghost">Auswahl zurücksetzen</button>
        <div class="chips-wrap" id="pinned-chips"></div>
      </div>

      <div class="notice-banner" id="coverage-banner"></div>
    </section>

    <!-- Main Chart + Inspector -->
    <div class="workspace-grid">
      <section class="card" style="margin-bottom: 0;">
        <div class="card-header">
          <div>
            <h2 class="card-title" id="main-chart-title">Franchise-Dominanz über die Zeit</h2>
            <div class="card-sub" id="main-chart-sub">
              Klick auf eine Fläche oder Linie pinnt das Franchise für den direkten Vergleich.
            </div>
          </div>
        </div>
        <div id="main-chart"></div>
      </section>

      <aside class="card inspector-card" style="margin-bottom: 0;">
        <div class="card-header" style="margin-bottom: 8px;">
          <div>
            <h2 class="card-title">Detail-Inspektor</h2>
            <div class="card-sub" id="inspector-sub">Franchise im Chart oder unten anklicken</div>
          </div>
        </div>
        <div class="inspector-tabs" id="inspector-tabs"></div>
        <div id="inspector-body" style="display:flex; flex-direction:column; flex:1 1 auto; min-height:0;"></div>
      </aside>
    </div>

    <!-- Diversity / Monopoly Chart -->
    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title" id="div-chart-title">Vielfalt &amp; Monopol-Check über die Zeit</h2>
          <div class="card-sub" id="div-chart-sub">Wie stark konzentrieren sich die Top-Plätze auf wenige Reihen?</div>
        </div>
        <div class="seg-row" id="diversity-group">
          <button class="seg-btn active" data-div="unique">Einzigartige Franchises</button>
          <button class="seg-btn" data-div="cr5">Top-5 Machtanteil (%)</button>
          <button class="seg-btn" data-div="sequel">Sequel vs. Einzelwerke (%)</button>
        </div>
      </div>
      <div id="diversity-chart"></div>
    </section>

    <!-- Leaderboard -->
    <section class="card">
      <div class="table-toolbar">
        <div>
          <h2 class="card-title">Franchise-Leaderboard (aktiver Zeitraum &amp; Cutoff)</h2>
          <div class="card-sub" id="leaderboard-sub">Klick auf eine Zeile pinnt das Franchise im Hauptdiagramm.</div>
        </div>
        <div class="inline-pair">
          <input type="search" id="table-filter" placeholder="Tabelle filtern …" />
          <button id="btn-export-csv" class="ghost">CSV exportieren</button>
        </div>
      </div>
      <div class="table-scroll">
        <table id="leaderboard-table">
          <thead>
            <tr>
              <th data-sort="rank">#</th>
              <th data-sort="name">Franchise</th>
              <th class="num" data-sort="avg" id="th-avg">Ø Wert</th>
              <th class="num" data-sort="peak">Peak</th>
              <th class="num" data-sort="peakDate">Peak-Monat</th>
              <th class="num" data-sort="activeMonths">Monate aktiv</th>
              <th class="num" data-sort="maxConcurrent">Max. gleichzeitig</th>
              <th class="num" data-sort="totalEntries">Einträge (Gesamt)</th>
              <th class="num" data-sort="bestRank">Bester Rang</th>
            </tr>
          </thead>
          <tbody id="leaderboard-body"></tbody>
        </table>
      </div>
    </section>

    <footer class="footer-note">
      <span id="footer-source">–</span>
      <span>Macht-Index-Gewicht: p(r) = ((N + 1 - r) / N)^<span id="footer-exp">2.0</span></span>
    </footer>
  </div>

  <div id="status-toast" role="status" aria-live="polite"></div>

  <!-- Eingebetteter Datensatz (sicher JSON-escaped) -->
  <script id="dashboard-data" type="application/json">__DASHBOARD_DATA_JSON__</script>

  <script>
  (() => {
    "use strict";

    // =========================================================================
    // Daten laden & absichern
    // =========================================================================
    let DATA;
    try {
      const rawText = document.getElementById("dashboard-data").textContent;
      DATA = JSON.parse(rawText);
    } catch (err) {
      document.getElementById("main-chart").innerHTML =
        `<div class="empty-state">Fehler beim Laden der eingebetteten Daten: ${escapeHtml(String(err))}</div>`;
      return;
    }

    const META = DATA.meta;
    const DATES = DATA.dates;
    const DATE_MAX_RANK = DATA.date_max_rank;
    const FRANCHISES = DATA.franchises; // [fid, name, color, totalEntries]
    const ENTRIES = DATA.entries;       // [mal_id, f_idx, title, type, aired, bestRank, latestScore, latestMembers, monthsPresent, firstM, lastM]
    const RECORDS = DATA.records;       // [m] -> [[f_idx, e_idx, rank, score|null, members|null], ...]

    const minYear = META.years[0];
    const maxYear = META.years[META.years.length - 1];

    // Name -> Index Lookup für Live-Suche
    const nameToIdx = new Map();
    FRANCHISES.forEach((f, idx) => {
      nameToIdx.set(f[1].toLowerCase(), idx);
    });

    // Globaler UI-Zustand
    const state = {
      metric: "power",
      cutoff: META.default_cutoff,
      topK: 10,
      fromYear: minYear,
      toYear: maxYear,
      smooth: 1,
      mode: "area",
      showOther: true,
      diversity: "unique",
      pinned: new Set(),
      inspectedIdx: null,
      tableFilter: "",
      sortKey: "avg",
      sortDir: "desc",
      theme: "dark",
    };

    let lastAnalysis = null;
    let mainClickBound = false;
    let toastTimer = null;

    // DOM-Referenzen
    const elMainChart = document.getElementById("main-chart");
    const elDivChart = document.getElementById("diversity-chart");
    const elSelCutoff = document.getElementById("sel-cutoff");
    const elSelTopK = document.getElementById("sel-topk");
    const elSelFrom = document.getElementById("sel-from-year");
    const elSelTo = document.getElementById("sel-to-year");
    const elChkOther = document.getElementById("chk-other");
    const elSearch = document.getElementById("input-search");
    const elDatalist = document.getElementById("franchise-datalist");
    const elChips = document.getElementById("pinned-chips");
    const elBanner = document.getElementById("coverage-banner");
    const elTableFilter = document.getElementById("table-filter");
    const elTableBody = document.getElementById("leaderboard-body");

    // =========================================================================
    // Hilfsfunktionen
    // =========================================================================
    function escapeHtml(value) {
      return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function hexToRgba(hex, alpha) {
      const clean = hex.replace("#", "");
      const num = parseInt(clean, 16);
      const r = (num >> 16) & 255;
      const g = (num >> 8) & 255;
      const b = num & 255;
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }

    function showToast(msg) {
      const el = document.getElementById("status-toast");
      el.textContent = msg;
      el.classList.add("show");
      if (toastTimer) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
    }

    function metricLabel(metric) {
      switch (metric) {
        case "power": return "Macht-Index (%)";
        case "share": return "Anteil (%)";
        case "count": return "Plätze (Anzahl)";
        case "members": return "Community-Anteil (%)";
        default: return metric;
      }
    }

    function fmtMetric(val, metric) {
      if (val === null || val === undefined || Number.isNaN(val)) return "–";
      if (metric === "count") return val.toFixed(1).replace(/\.0$/, "");
      return `${val.toFixed(1)}%`;
    }

    function movingAverage(arr, windowSize) {
      if (windowSize <= 1) return arr.slice();
      const out = new Array(arr.length);
      for (let i = 0; i < arr.length; i++) {
        const start = Math.max(0, i - windowSize + 1);
        let sum = 0;
        let cnt = 0;
        for (let j = start; j <= i; j++) {
          const v = arr[j];
          if (v !== null && v !== undefined && !Number.isNaN(v)) {
            sum += v;
            cnt++;
          }
        }
        out[i] = cnt > 0 ? sum / cnt : 0;
      }
      return out;
    }

    function themeColors() {
      const isDark = state.theme === "dark";
      return {
        text: isDark ? "#e2e8f0" : "#0f172a",
        muted: isDark ? "#94a3b8" : "#475569",
        grid: isDark ? "rgba(148, 163, 184, 0.13)" : "rgba(100, 116, 139, 0.18)",
        hoverBg: isDark ? "#0f172a" : "#ffffff",
        hoverBorder: isDark ? "#334155" : "#cbd5e1",
        otherColor: isDark ? "#475569" : "#94a3b8",
        accent: isDark ? "#38bdf8" : "#0284c7",
        accentAlt: isDark ? "#f97316" : "#ea580c",
      };
    }

    // =========================================================================
    // Kernberechnung: Monats-Aggregation, Dominanz & Vielfalt
    // =========================================================================
    function computeAnalysis() {
      const cutoff = state.cutoff;
      const metric = state.metric;
      const exp = META.power_exponent;

      // Mindestanforderung für einen vollständigen Monat (verhindert Sprung-Artefakte
      // und blockiert Monate, in denen z. B. p1 fehlt und nur p2+p3 vorliegen)
      const minRequired = cutoff <= 10 ? cutoff : Math.floor(cutoff * 0.9);
      const topGuard = Math.min(5, cutoff);

      const validMonths = [];
      let totalInRange = 0;
      let skippedCount = 0;

      for (let m = 0; m < DATES.length; m++) {
        const y = parseInt(DATES[m].slice(0, 4), 10);
        if (y < state.fromYear || y > state.toYear) continue;
        totalInRange++;

        const recs = RECORDS[m];
        let inCutoff = 0;
        let hasTop = false;
        for (let r = 0; r < recs.length; r++) {
          const rk = recs[r][2];
          if (rk <= cutoff) {
            inCutoff++;
            if (rk <= topGuard) hasTop = true;
          } else {
            break; // RECORDS sind nach rank sortiert
          }
        }

        if (hasTop && inCutoff >= minRequired) {
          validMonths.push(m);
        } else {
          skippedCount++;
        }
      }

      const nM = validMonths.length;
      if (nM === 0) {
        return { validMonths, validDates: [], totalInRange, skippedCount, rows: [], displayed: [] };
      }

      const validDates = validMonths.map((m) => DATES[m]);
      const monthTotals = new Array(nM).fill(0);
      const uniqueSeries = new Array(nM).fill(0);
      const cr5Series = new Array(nM).fill(0);
      const sequelPctSeries = new Array(nM).fill(0);
      const soloPctSeries = new Array(nM).fill(0);

      // Pro Monat: aggregierte Werte & Top-Staffeln pro Franchise
      const perMonthMap = new Array(nM);
      const statsMap = new Map();

      const getStat = (fIdx) => {
        let s = statsMap.get(fIdx);
        if (!s) {
          s = {
            fIdx,
            sumMetric: 0,
            peak: -1,
            peakDate: "",
            activeMonths: 0,
            maxConcurrent: 0,
            bestRank: 999,
            scoreSum: 0,
            scoreCnt: 0,
          };
          statsMap.set(fIdx, s);
        }
        return s;
      };

      for (let i = 0; i < nM; i++) {
        const m = validMonths[i];
        const recs = RECORDS[m];
        const mMap = new Map();

        let slotCount = 0;
        let powerSum = 0;
        let membersSum = 0;

        for (let r = 0; r < recs.length; r++) {
          const rec = recs[r];
          const rank = rec[2];
          if (rank > cutoff) break; // RECORDS sind nach rank sortiert

          const fIdx = rec[0];
          const eIdx = rec[1];
          const score = rec[3];
          const members = rec[4];

          const pw = Math.pow((cutoff + 1 - rank) / cutoff, exp);
          powerSum += pw;
          slotCount++;
          if (members !== null && members > 0) membersSum += members;

          let agg = mMap.get(fIdx);
          if (!agg) {
            agg = { fIdx, count: 0, power: 0, members: 0, topEntries: [], value: 0 };
            mMap.set(fIdx, agg);
          }
          agg.count++;
          agg.power += pw;
          if (members !== null && members > 0) agg.members += members;
          if (agg.topEntries.length < 3) {
            agg.topEntries.push({ eIdx, rank, score });
          }

          const st = getStat(fIdx);
          if (rank < st.bestRank) st.bestRank = rank;
          if (score !== null) {
            st.scoreSum += score;
            st.scoreCnt++;
          }
        }

        // Vielfalt & Konzentration
        uniqueSeries[i] = mMap.size;
        const powerVals = [];
        let multiSlots = 0;

        mMap.forEach((agg) => {
          const pPct = powerSum > 0 ? (agg.power / powerSum) * 100 : 0;
          powerVals.push(pPct);
          if (agg.count >= 2) multiSlots += agg.count;

          let val = 0;
          if (metric === "power") {
            val = pPct;
          } else if (metric === "share") {
            val = slotCount > 0 ? (agg.count / slotCount) * 100 : 0;
          } else if (metric === "count") {
            val = agg.count;
          } else if (metric === "members") {
            val = membersSum > 0 ? (agg.members / membersSum) * 100 : 0;
          }
          agg.value = val;

          const st = getStat(agg.fIdx);
          st.sumMetric += val;
          st.activeMonths++;
          if (agg.count > st.maxConcurrent) st.maxConcurrent = agg.count;
          if (val > st.peak) {
            st.peak = val;
            st.peakDate = validDates[i];
          }
        });

        powerVals.sort((a, b) => b - a);
        cr5Series[i] = powerVals.slice(0, 5).reduce((a, b) => a + b, 0);
        const seqPct = slotCount > 0 ? (multiSlots / slotCount) * 100 : 0;
        sequelPctSeries[i] = seqPct;
        soloPctSeries[i] = 100 - seqPct;

        monthTotals[i] = metric === "count" ? slotCount : 100;
        perMonthMap[i] = mMap;
      }

      // Leaderboard-Zeilen aufbauen & nach Ø Wert sortieren
      const rows = Array.from(statsMap.values()).map((st) => {
        const f = FRANCHISES[st.fIdx];
        return {
          fIdx: st.fIdx,
          fid: f[0],
          name: f[1],
          color: f[2],
          totalEntries: f[3],
          avg: st.sumMetric / nM,
          peak: st.peak < 0 ? 0 : st.peak,
          peakDate: st.peakDate,
          activeMonths: st.activeMonths,
          maxConcurrent: st.maxConcurrent,
          bestRank: st.bestRank === 999 ? null : st.bestRank,
          avgScore: st.scoreCnt > 0 ? st.scoreSum / st.scoreCnt : null,
        };
      });
      rows.sort((a, b) => b.avg - a.avg || b.peak - a.peak);
      rows.forEach((r, idx) => { r.rank = idx + 1; });

      // Angezeigte Franchises: Top-K + manuell angepinnte (auch außerhalb Top-K)
      const displayedSet = new Set(rows.slice(0, state.topK).map((r) => r.fIdx));
      state.pinned.forEach((fIdx) => {
        if (statsMap.has(fIdx)) displayedSet.add(fIdx);
      });

      const displayed = rows.filter((r) => displayedSet.has(r.fIdx));

      // Zeitreihen pro angezeigtem Franchise + „Sonstige“
      const seriesMap = new Map();
      const hoverMap = new Map();
      const otherRaw = monthTotals.slice();

      displayed.forEach((row) => {
        const rawVals = new Array(nM).fill(0);
        const hTexts = new Array(nM);
        for (let i = 0; i < nM; i++) {
          const agg = perMonthMap[i].get(row.fIdx);
          if (agg) {
            rawVals[i] = agg.value;
            otherRaw[i] -= agg.value;
            const entryLines = agg.topEntries.map((te) => {
              const e = ENTRIES[te.eIdx];
              const sc = te.score !== null ? ` (${te.score.toFixed(2)})` : "";
              const safeTitle = escapeHtml(e[2].length > 42 ? e[2].slice(0, 41) + "…" : e[2]);
              return `  #${te.rank} ${safeTitle}${sc}`;
            });
            hTexts[i] =
              `<b>${escapeHtml(row.name)}</b><br>` +
              `Monat: ${validDates[i].slice(0, 7)}<br>` +
              `${metricLabel(metric)}: <b>${fmtMetric(agg.value, metric)}</b><br>` +
              `Plätze im Top ${cutoff}: <b>${agg.count}</b><br>` +
              entryLines.join("<br>");
          } else {
            hTexts[i] =
              `<b>${escapeHtml(row.name)}</b><br>` +
              `Monat: ${validDates[i].slice(0, 7)}<br>` +
              `${metricLabel(metric)}: <b>0</b> (nicht in Top ${cutoff})`;
          }
        }
        seriesMap.set(row.fIdx, movingAverage(rawVals, state.smooth));
        hoverMap.set(row.fIdx, hTexts);
      });

      // Rundungsartefakte in „Sonstige“ sauber kappen
      const otherClamped = otherRaw.map((v) => (v > 0 ? v : 0));
      const otherSmoothed = movingAverage(otherClamped, state.smooth);

      return {
        validMonths,
        validDates,
        totalInRange,
        skippedCount,
        rows,
        displayed,
        seriesMap,
        hoverMap,
        otherSmoothed,
        uniqueSeries: movingAverage(uniqueSeries, state.smooth),
        cr5Series: movingAverage(cr5Series, state.smooth),
        sequelPctSeries: movingAverage(sequelPctSeries, state.smooth),
        soloPctSeries: movingAverage(soloPctSeries, state.smooth),
        rawAvgUnique: uniqueSeries.reduce((a, b) => a + b, 0) / nM,
        rawAvgCr5: cr5Series.reduce((a, b) => a + b, 0) / nM,
        rawAvgSequel: sequelPctSeries.reduce((a, b) => a + b, 0) / nM,
        statsMap,
      };
    }

    // =========================================================================
    // Rendering: KPIs, Banner, Chips
    // =========================================================================
    function renderMetaAndKpis(analysis) {
      document.getElementById("meta-badge").textContent =
        `${META.total_franchises} Franchises · ${META.total_entries} Einträge`;
      document.getElementById("meta-subtitle").textContent =
        `Zeitraum ${META.min_date.slice(0, 7)} bis ${META.max_date.slice(0, 7)} (${META.total_months} Monate) · Quelle: ${META.source_file}`;
      document.getElementById("footer-source").textContent =
        `Generiert am ${META.generated_at} aus ${META.source_file}`;
      document.getElementById("footer-exp").textContent =
        META.power_exponent.toFixed(1);

      if (analysis.validMonths.length === 0) {
        ["kpi-top-name", "kpi-months", "kpi-cr5", "kpi-unique", "kpi-sequel"].forEach((id) => {
          document.getElementById(id).textContent = "–";
        });
        document.getElementById("kpi-top-note").textContent = "Keine Daten im Filter";
        document.getElementById("kpi-months-note").textContent = "0 gültige Monate";
      } else {
        const top = analysis.rows[0];
        document.getElementById("kpi-top-name").textContent = top ? top.name : "–";
        document.getElementById("kpi-top-note").textContent = top
          ? `Ø ${fmtMetric(top.avg, state.metric)} · Peak ${fmtMetric(top.peak, state.metric)}`
          : "–";

        document.getElementById("kpi-months").textContent = `${analysis.validMonths.length}`;
        document.getElementById("kpi-months-note").textContent =
          `${analysis.validDates[0].slice(0, 7)} – ${analysis.validDates[analysis.validDates.length - 1].slice(0, 7)}`;

        document.getElementById("kpi-cr5").textContent = `${analysis.rawAvgCr5.toFixed(1)}%`;
        document.getElementById("kpi-cr5-note").textContent = `Anteil Top-5 am Macht-Index`;

        document.getElementById("kpi-unique").textContent = analysis.rawAvgUnique.toFixed(1);
        document.getElementById("kpi-unique-note").textContent = `von max. ${state.cutoff} Plätzen`;

        document.getElementById("kpi-sequel").textContent = `${analysis.rawAvgSequel.toFixed(1)}%`;
        document.getElementById("kpi-sequel-note").textContent = `Franchises mit ≥2 Einträgen`;
      }

      if (analysis.skippedCount > 0) {
        elBanner.classList.add("visible");
        elBanner.textContent =
          `Hinweis: ${analysis.skippedCount} von ${analysis.totalInRange} Monaten im gewählten Zeitraum hatten ` +
          `zu wenige Einträge für „Top ${state.cutoff}“ (z. B. vor der Umstellung auf Top 150 ab 2015) ` +
          `und wurden automatisch ausgeblendet, um künstliche Sprünge zu vermeiden.`;
      } else {
        elBanner.classList.remove("visible");
        elBanner.textContent = "";
      }
    }

    function renderPinnedChips() {
      elChips.innerHTML = "";
      state.pinned.forEach((fIdx) => {
        const f = FRANCHISES[fIdx];
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.title = "Klick zum Entfernen";
        chip.innerHTML =
          `<span class="dot" style="background:${f[2]}"></span>` +
          `<span>${escapeHtml(f[1])}</span>` +
          `<span class="remove">×</span>`;
        chip.addEventListener("click", () => togglePin(fIdx));
        elChips.appendChild(chip);
      });
    }

    // =========================================================================
    // Rendering: Haupt-Diagramm (Plotly)
    // =========================================================================
    function renderMainChart(analysis) {
      if (typeof Plotly === "undefined") {
        elMainChart.innerHTML =
          `<div class="empty-state">Plotly.js konnte nicht geladen werden (offline?). ` +
          `Starte das Skript mit <code>--embed-plotly</code>, um Plotly offline einzubetten.</div>`;
        return;
      }

      if (analysis.validMonths.length === 0) {
        Plotly.purge(elMainChart);
        elMainChart.innerHTML =
          `<div class="empty-state">Keine vollständigen Monate für <b>Top ${state.cutoff}</b> ` +
          `zwischen <b>${state.fromYear}</b> und <b>${state.toYear}</b> vorhanden. ` +
          `Bitte wähle eine kleinere Tiefe oder einen späteren Startzeitpunkt.</div>`;
        mainClickBound = false;
        return;
      }

      if (elMainChart.querySelector(".empty-state")) {
        elMainChart.innerHTML = "";
      }

      const tc = themeColors();
      const hasPins = state.pinned.size > 0;
      const isArea = state.mode === "area";
      const traces = [];

      // Angepinnte Serien zuerst an die Basis stapeln -> leichteres Vergleichen
      const ordered = analysis.displayed.slice().sort((a, b) => {
        const ap = state.pinned.has(a.fIdx) ? 0 : 1;
        const bp = state.pinned.has(b.fIdx) ? 0 : 1;
        if (ap !== bp) return ap - bp;
        return b.avg - a.avg;
      });

      ordered.forEach((row) => {
        const isPinned = state.pinned.has(row.fIdx);
        const yVals = analysis.seriesMap.get(row.fIdx);
        const hTexts = analysis.hoverMap.get(row.fIdx);

        const lineAlpha = hasPins ? (isPinned ? 1.0 : 0.22) : 0.92;
        const fillAlpha = hasPins ? (isPinned ? 0.86 : 0.14) : 0.78;
        const lineWidth = hasPins ? (isPinned ? 2.8 : 1.0) : (isArea ? 1.15 : 2.1);

        const trace = {
          type: "scatter",
          mode: "lines",
          name: row.name,
          x: analysis.validDates,
          y: yVals,
          text: hTexts,
          customdata: new Array(analysis.validDates.length).fill(row.fIdx),
          hovertemplate: "%{text}<extra></extra>",
          line: {
            color: hexToRgba(row.color, lineAlpha),
            width: lineWidth,
            shape: "spline",
            smoothing: 0.45,
          },
        };

        if (isArea) {
          trace.stackgroup = "dominance";
          trace.fillcolor = hexToRgba(row.color, fillAlpha);
        }

        traces.push(trace);
      });

      if (state.showOther) {
        const otherAlpha = hasPins ? 0.12 : (isArea ? 0.42 : 0.55);
        const otherTrace = {
          type: "scatter",
          mode: "lines",
          name: "Sonstige",
          x: analysis.validDates,
          y: analysis.otherSmoothed,
          customdata: new Array(analysis.validDates.length).fill(-1),
          hovertemplate:
            "<b>Sonstige Franchises</b><br>Monat: %{x|%Y-%m}<br>" +
            `${escapeHtml(metricLabel(state.metric))}: <b>%{y:.1f}</b><extra></extra>`,
          line: {
            color: hexToRgba(tc.otherColor, hasPins ? 0.2 : 0.7),
            width: isArea ? 0.8 : 1.4,
            dash: isArea ? "solid" : "dot",
            shape: "spline",
            smoothing: 0.45,
          },
        };
        if (isArea) {
          otherTrace.stackgroup = "dominance";
          otherTrace.fillcolor = hexToRgba(tc.otherColor, otherAlpha);
        }
        traces.push(otherTrace);
      }

      const isPct = state.metric !== "count";
      const layout = {
        margin: { l: 56, r: 18, t: 18, b: 44 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: tc.text, family: "Inter, Segoe UI, system-ui, sans-serif", size: 12 },
        hovermode: "closest",
        showlegend: false,
        hoverlabel: {
          bgcolor: tc.hoverBg,
          bordercolor: tc.hoverBorder,
          font: { color: tc.text, size: 12 },
          align: "left",
        },
        xaxis: {
          type: "date",
          gridcolor: tc.grid,
          zeroline: false,
          tickformat: "%Y",
          linecolor: tc.grid,
        },
        yaxis: {
          title: { text: metricLabel(state.metric), font: { size: 12, color: tc.muted } },
          gridcolor: tc.grid,
          zeroline: false,
          ticksuffix: isPct ? "%" : "",
          range: isArea && isPct && state.showOther ? [0, 100.5] : undefined,
          rangemode: "tozero",
        },
      };

      const config = {
        responsive: true,
        displaylogo: false,
        modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"],
      };

      document.getElementById("main-chart-title").textContent =
        `${metricLabel(state.metric)} – Top ${state.cutoff} (${state.smooth > 1 ? state.smooth + "-Monats-Mittel" : "Monatswerte"})`;

      Plotly.react(elMainChart, traces, layout, config).then(() => {
        // WICHTIG: Klick-Handler strikt NUR EINMAL binden!
        if (!mainClickBound && typeof elMainChart.on === "function") {
          mainClickBound = true;
          elMainChart.on("plotly_click", (evt) => {
            if (!evt || !evt.points || !evt.points.length) return;
            const fIdx = evt.points[0].customdata;
            if (typeof fIdx === "number" && fIdx >= 0) {
              togglePin(fIdx);
            }
          });
        }
      });
    }

    // =========================================================================
    // Rendering: Vielfalt & Monopol-Check
    // =========================================================================
    function renderDiversityChart(analysis) {
      if (typeof Plotly === "undefined") return;
      if (analysis.validMonths.length === 0) {
        Plotly.purge(elDivChart);
        elDivChart.innerHTML = `<div class="empty-state">Keine Daten im gewählten Zeitraum.</div>`;
        return;
      }
      if (elDivChart.querySelector(".empty-state")) elDivChart.innerHTML = "";

      const tc = themeColors();
      let traces = [];
      let yTitle = "";
      let ySuffix = "";
      let yRange = undefined;

      if (state.diversity === "unique") {
        yTitle = "Franchises";
        traces = [{
          type: "scatter",
          mode: "lines",
          name: "Einzigartige Franchises",
          x: analysis.validDates,
          y: analysis.uniqueSeries,
          fill: "tozeroy",
          fillcolor: hexToRgba(tc.accent, 0.16),
          line: { color: tc.accent, width: 2.3, shape: "spline", smoothing: 0.45 },
          hovertemplate: "Monat: %{x|%Y-%m}<br>Einzigartige Franchises: <b>%{y:.1f}</b><extra></extra>",
        }];
      } else if (state.diversity === "cr5") {
        yTitle = "Anteil (%)";
        ySuffix = "%";
        traces = [{
          type: "scatter",
          mode: "lines",
          name: "Top-5 Machtanteil",
          x: analysis.validDates,
          y: analysis.cr5Series,
          fill: "tozeroy",
          fillcolor: hexToRgba(tc.accentAlt, 0.16),
          line: { color: tc.accentAlt, width: 2.3, shape: "spline", smoothing: 0.45 },
          hovertemplate: "Monat: %{x|%Y-%m}<br>Top-5 Machtanteil: <b>%{y:.1f}%</b><extra></extra>",
        }];
      } else {
        yTitle = "Anteil (%)";
        ySuffix = "%";
        yRange = [0, 100.5];
        traces = [
          {
            type: "scatter",
            mode: "lines",
            name: "Mehrfach-Franchises (≥2 Einträge)",
            stackgroup: "seq",
            x: analysis.validDates,
            y: analysis.sequelPctSeries,
            fillcolor: hexToRgba("#a855f7", 0.55),
            line: { color: "#a855f7", width: 1.4, shape: "spline", smoothing: 0.45 },
            hovertemplate: "Monat: %{x|%Y-%m}<br>Mehrfach-Franchises: <b>%{y:.1f}%</b><extra></extra>",
          },
          {
            type: "scatter",
            mode: "lines",
            name: "Einzelwerke (1 Eintrag)",
            stackgroup: "seq",
            x: analysis.validDates,
            y: analysis.soloPctSeries,
            fillcolor: hexToRgba("#22c55e", 0.35),
            line: { color: "#22c55e", width: 1.2, shape: "spline", smoothing: 0.45 },
            hovertemplate: "Monat: %{x|%Y-%m}<br>Einzelwerke: <b>%{y:.1f}%</b><extra></extra>",
          },
        ];
      }

      Plotly.react(elDivChart, traces, {
        margin: { l: 56, r: 18, t: 12, b: 36 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: tc.text, family: "Inter, Segoe UI, system-ui, sans-serif", size: 12 },
        hovermode: "x unified",
        showlegend: state.diversity === "sequel",
        legend: { orientation: "h", y: 1.12, x: 0 },
        hoverlabel: { bgcolor: tc.hoverBg, bordercolor: tc.hoverBorder, font: { color: tc.text } },
        xaxis: { type: "date", gridcolor: tc.grid, zeroline: false, tickformat: "%Y" },
        yaxis: {
          title: { text: yTitle, font: { size: 12, color: tc.muted } },
          gridcolor: tc.grid,
          zeroline: false,
          ticksuffix: ySuffix,
          range: yRange,
          rangemode: "tozero",
        },
      }, { responsive: true, displaylogo: false });
    }

    // =========================================================================
    // Rendering: Detail-Inspektor
    // =========================================================================
    function renderInspector(analysis) {
      const elTabs = document.getElementById("inspector-tabs");
      const elBody = document.getElementById("inspector-body");
      const elSub = document.getElementById("inspector-sub");

      elTabs.innerHTML = "";
      if (state.pinned.size === 0) {
        elSub.textContent = "Kein Franchise angepinnt";
        const suggestions = analysis.rows.slice(0, 4);
        const btns = suggestions.map((r) =>
          `<button class="ghost" data-quick-pin="${r.fIdx}" style="justify-content:flex-start;">` +
          `<span class="swatch" style="background:${r.color}"></span>` +
          `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(r.name)}</span>` +
          `</button>`
        ).join("");
        elBody.innerHTML =
          `<div style="color:var(--text-muted); font-size:0.83rem; margin-top:4px;">` +
          `Klicke im Diagramm, in der Tabelle oder über die Suche ein Franchise an, ` +
          `um alle zugeordneten Staffeln/Filme aus dem AniList-Clustering zu prüfen.` +
          `</div>` +
          (suggestions.length ? `<div class="quick-pins"><span class="ctrl-label" style="margin-top:10px;">Schnell-Fokus</span>${btns}</div>` : "");

        elBody.querySelectorAll("[data-quick-pin]").forEach((btn) => {
          btn.addEventListener("click", () => togglePin(parseInt(btn.getAttribute("data-quick-pin"), 10)));
        });
        return;
      }

      if (state.inspectedIdx === null || !state.pinned.has(state.inspectedIdx)) {
        state.inspectedIdx = Array.from(state.pinned)[state.pinned.size - 1];
      }

      const fIdx = state.inspectedIdx;
      const f = FRANCHISES[fIdx];

      // Tabs falls mehrere gepinnt sind
      if (state.pinned.size > 1) {
        state.pinned.forEach((pIdx) => {
          const pf = FRANCHISES[pIdx];
          const tab = document.createElement("button");
          tab.className = "seg-btn" + (pIdx === fIdx ? " active" : "");
          tab.style.fontSize = "0.73rem";
          tab.innerHTML = `<span class="swatch" style="background:${pf[2]}"></span>${escapeHtml(pf[1].length > 18 ? pf[1].slice(0, 17) + "…" : pf[1])}`;
          tab.addEventListener("click", () => {
            state.inspectedIdx = pIdx;
            renderInspector(lastAnalysis);
          });
          elTabs.appendChild(tab);
        });
      }

      const row = analysis.rows.find((r) => r.fIdx === fIdx);
      const entries = ENTRIES.filter((e) => e[1] === fIdx).sort((a, b) => a[5] - b[5]);

      elSub.textContent = `${f[1]} (ID ${f[0]}) · ${entries.length} Einträge im Gesamtdatensatz`;

      const statsHtml = row
        ? `<div class="inspector-stats">
             <div class="stat-mini"><div class="lbl">Rang (Filter)</div><div class="val">#${row.rank}</div></div>
             <div class="stat-mini"><div class="lbl">Ø ${escapeHtml(metricLabel(state.metric).split(" ")[0])}</div><div class="val">${fmtMetric(row.avg, state.metric)}</div></div>
             <div class="stat-mini"><div class="lbl">Bester Rang</div><div class="val">#${row.bestRank ?? "–"}</div></div>
             <div class="stat-mini"><div class="lbl">Ø Score</div><div class="val">${row.avgScore !== null ? row.avgScore.toFixed(2) : "–"}</div></div>
             <div class="stat-mini"><div class="lbl">Aktive Monate</div><div class="val">${row.activeMonths} / ${analysis.validMonths.length}</div></div>
             <div class="stat-mini"><div class="lbl">Max. gleichzeitig</div><div class="val">${row.maxConcurrent}</div></div>
           </div>`
        : `<div class="notice-banner visible" style="margin:0 0 10px;">Im gewählten Zeitraum/Cutoff nicht in Top ${state.cutoff} vertreten.</div>`;

      const listHtml = entries.map((e) => {
        const malId = e[0];
        const title = e[2];
        const type = e[3];
        const aired = e[4];
        const bestRank = e[5];
        const score = e[6] !== null ? e[6].toFixed(2) : "–";
        const months = e[8];
        return `
          <div class="entry-item">
            <div class="entry-item-title">
              <a href="https://myanimelist.net/anime/${malId}" target="_blank" rel="noopener noreferrer">${escapeHtml(title)}</a>
            </div>
            <div class="entry-meta">
              <span><b>Peak #${bestRank}</b></span>
              <span>Score: ${score}</span>
              <span>${escapeHtml(type)}</span>
              <span>${months} Mon.</span>
              <span>${escapeHtml(aired)}</span>
            </div>
          </div>`;
      }).join("");

      elBody.innerHTML = `${statsHtml}<div class="entry-list">${listHtml}</div>`;
    }

    // =========================================================================
    // Rendering: Leaderboard & CSV-Export
    // =========================================================================
    function getFilteredSortedRows(analysis) {
      const q = state.tableFilter.trim().toLowerCase();
      let list = q
        ? analysis.rows.filter((r) => r.name.toLowerCase().includes(q))
        : analysis.rows.slice();

      const key = state.sortKey;
      const mult = state.sortDir === "asc" ? 1 : -1;

      list.sort((a, b) => {
        let av = a[key];
        let bv = b[key];
        if (key === "name" || key === "peakDate") {
          return String(av || "").localeCompare(String(bv || ""), "de") * mult;
        }
        if (av === null || av === undefined) av = state.sortDir === "asc" ? Infinity : -Infinity;
        if (bv === null || bv === undefined) bv = state.sortDir === "asc" ? Infinity : -Infinity;
        return (av - bv) * mult;
      });
      return list;
    }

    function renderLeaderboard(analysis) {
      document.getElementById("th-avg").textContent = `Ø ${metricLabel(state.metric)}`;
      if (!analysis || analysis.rows.length === 0) {
        elTableBody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:18px;">Keine Einträge vorhanden.</td></tr>`;
        return;
      }

      const maxAvg = Math.max(...analysis.rows.map((r) => r.avg), 0.0001);
      const list = getFilteredSortedRows(analysis);
      const cap = 250; // flüssiges Rendering auch bei sehr großen Datensätzen
      const shown = list.slice(0, cap);

      document.getElementById("leaderboard-sub").textContent =
        `${list.length} Franchises im Filter` + (list.length > cap ? ` (erste ${cap} angezeigt)` : "") +
        ` · Klick auf eine Zeile pinnt das Franchise.`;

      elTableBody.innerHTML = shown.map((r) => {
        const pinned = state.pinned.has(r.fIdx);
        const pctWidth = Math.max(2, Math.min(100, (r.avg / maxAvg) * 100));
        return `
          <tr data-fidx="${r.fIdx}" class="${pinned ? "pinned-row" : ""}">
            <td class="num">${r.rank}</td>
            <td>
              <div class="franchise-cell" title="${escapeHtml(r.name)}">
                <span class="swatch" style="background:${r.color}"></span>
                <span>${escapeHtml(r.name)}</span>
              </div>
            </td>
            <td class="num">
              <div class="bar-wrap">
                <span class="inline-bar-bg"><span class="inline-bar-fill" style="width:${pctWidth.toFixed(1)}%;background:${r.color}"></span></span>
                <span>${fmtMetric(r.avg, state.metric)}</span>
              </div>
            </td>
            <td class="num">${fmtMetric(r.peak, state.metric)}</td>
            <td class="num">${r.peakDate ? r.peakDate.slice(0, 7) : "–"}</td>
            <td class="num">${r.activeMonths}</td>
            <td class="num">${r.maxConcurrent}</td>
            <td class="num">${r.totalEntries}</td>
            <td class="num">${r.bestRank !== null ? "#" + r.bestRank : "–"}</td>
          </tr>`;
      }).join("");

      elTableBody.querySelectorAll("tr[data-fidx]").forEach((tr) => {
        tr.addEventListener("click", () => togglePin(parseInt(tr.getAttribute("data-fidx"), 10)));
      });
    }

    function exportLeaderboardCsv() {
      if (!lastAnalysis || lastAnalysis.rows.length === 0) {
        showToast("Keine Daten zum Exportieren vorhanden.");
        return;
      }
      const list = getFilteredSortedRows(lastAnalysis);
      const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      const header = [
        "Rang", "Franchise_ID", "Franchise", `Avg_${state.metric}`,
        `Peak_${state.metric}`, "Peak_Monat", "Aktive_Monate",
        "Max_Gleichzeitig", "Eintraege_Gesamt", "Bester_Rang", "Avg_Score"
      ];
      const lines = [header.join(";")];
      list.forEach((r) => {
        lines.push([
          r.rank,
          r.fid,
          q(r.name),
          r.avg.toFixed(3),
          r.peak.toFixed(3),
          r.peakDate ? r.peakDate.slice(0, 7) : "",
          r.activeMonths,
          r.maxConcurrent,
          r.totalEntries,
          r.bestRank ?? "",
          r.avgScore !== null ? r.avgScore.toFixed(3) : "",
        ].join(";"));
      });

      const csv = "\uFEFF" + lines.join("\n");
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `mal_franchise_leaderboard_top${state.cutoff}_${state.metric}_${state.fromYear}-${state.toYear}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast(`CSV exportiert (${list.length} Franchises).`);
    }

    // =========================================================================
    // Interaktionen & Gesamt-Update
    // =========================================================================
    function togglePin(fIdx) {
      if (state.pinned.has(fIdx)) {
        state.pinned.delete(fIdx);
        if (state.inspectedIdx === fIdx) {
          const rest = Array.from(state.pinned);
          state.inspectedIdx = rest.length ? rest[rest.length - 1] : null;
        }
      } else {
        state.pinned.add(fIdx);
        state.inspectedIdx = fIdx;
      }
      renderPinnedChips();
      if (lastAnalysis) {
        updateAll();
      }
    }

    function updateAll() {
      lastAnalysis = computeAnalysis();
      renderMetaAndKpis(lastAnalysis);
      renderPinnedChips();
      renderMainChart(lastAnalysis);
      renderDiversityChart(lastAnalysis);
      renderInspector(lastAnalysis);
      renderLeaderboard(lastAnalysis);
    }

    function initControls() {
      // Cutoff-Optionen füllen
      META.available_cutoffs.forEach((c) => {
        const opt = document.createElement("option");
        opt.value = String(c);
        opt.textContent = `Top ${c}`;
        if (c === state.cutoff) opt.selected = true;
        elSelCutoff.appendChild(opt);
      });

      // Jahres-Dropdowns füllen
      META.years.forEach((y) => {
        const o1 = document.createElement("option");
        o1.value = String(y);
        o1.textContent = String(y);
        elSelFrom.appendChild(o1);

        const o2 = document.createElement("option");
        o2.value = String(y);
        o2.textContent = String(y);
        elSelTo.appendChild(o2);
      });
      elSelFrom.value = String(state.fromYear);
      elSelTo.value = String(state.toYear);

      // Datalist für Live-Suche
      const sortedNames = FRANCHISES.map((f) => f[1]).sort((a, b) => a.localeCompare(b, "de"));
      elDatalist.innerHTML = sortedNames.map((n) => `<option value="${escapeHtml(n)}"></option>`).join("");

      // Community-Button deaktivieren, falls members fehlen
      if (!META.has_members) {
        const btnMem = document.getElementById("btn-metric-members");
        btnMem.disabled = true;
        btnMem.title = "Keine 'members'-Daten im Datensatz vorhanden.";
      }

      // Event: Metrik
      document.querySelectorAll("#metric-group .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (btn.disabled) return;
          document.querySelectorAll("#metric-group .seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.metric = btn.getAttribute("data-metric");
          updateAll();
        });
      });

      // Event: Cutoff & Top-K
      elSelCutoff.addEventListener("change", () => {
        state.cutoff = parseInt(elSelCutoff.value, 10);
        updateAll();
      });

      elSelTopK.addEventListener("change", () => {
        state.topK = parseInt(elSelTopK.value, 10);
        updateAll();
      });

      // Event: Zeitraum-Presets
      document.querySelectorAll("#preset-group .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll("#preset-group .seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const p = btn.getAttribute("data-preset");
          if (p === "all") {
            state.fromYear = minYear;
            state.toYear = maxYear;
          } else if (p === "2015") {
            state.fromYear = Math.max(minYear, 2015);
            state.toYear = maxYear;
          } else if (p === "5y") {
            state.fromYear = Math.max(minYear, maxYear - 4);
            state.toYear = maxYear;
          } else if (p === "3y") {
            state.fromYear = Math.max(minYear, maxYear - 2);
            state.toYear = maxYear;
          }
          elSelFrom.value = String(state.fromYear);
          elSelTo.value = String(state.toYear);
          updateAll();
        });
      });

      // Event: Manuelle Jahre
      const onYearChange = () => {
        let fy = parseInt(elSelFrom.value, 10);
        let ty = parseInt(elSelTo.value, 10);
        if (fy > ty) {
          ty = fy;
          elSelTo.value = String(ty);
        }
        state.fromYear = fy;
        state.toYear = ty;
        document.querySelectorAll("#preset-group .seg-btn").forEach((b) => b.classList.remove("active"));
        updateAll();
      };
      elSelFrom.addEventListener("change", onYearChange);
      elSelTo.addEventListener("change", onYearChange);

      // Event: Glättung
      document.querySelectorAll("#smooth-group .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll("#smooth-group .seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.smooth = parseInt(btn.getAttribute("data-smooth"), 10);
          updateAll();
        });
      });

      // Event: Ansicht (Fläche / Linien)
      document.querySelectorAll("#mode-group .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll("#mode-group .seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.mode = btn.getAttribute("data-mode");
          updateAll();
        });
      });

      // Event: Sonstige
      elChkOther.addEventListener("change", () => {
        state.showOther = elChkOther.checked;
        updateAll();
      });

      // Event: Suche & Pinnen
      const handlePinSearch = () => {
        const raw = elSearch.value.trim();
        if (!raw) return;
        const lower = raw.toLowerCase();
        let foundIdx = nameToIdx.has(lower) ? nameToIdx.get(lower) : undefined;
        if (foundIdx === undefined) {
          // Teilstring-Fallback für bequemes Tippen
          const hit = FRANCHISES.findIndex((f) => f[1].toLowerCase().includes(lower));
          if (hit >= 0) foundIdx = hit;
        }
        if (foundIdx === undefined) {
          showToast(`Kein Franchise gefunden für „${raw}“.`);
          return;
        }
        if (!state.pinned.has(foundIdx)) {
          state.pinned.add(foundIdx);
        }
        state.inspectedIdx = foundIdx;
        elSearch.value = "";
        updateAll();
        showToast(`Gepinnt: ${FRANCHISES[foundIdx][1]}`);
      };

      document.getElementById("btn-pin").addEventListener("click", handlePinSearch);
      elSearch.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          handlePinSearch();
        }
      });

      document.getElementById("btn-reset-pins").addEventListener("click", () => {
        state.pinned.clear();
        state.inspectedIdx = null;
        updateAll();
      });

      // Event: Vielfalt-Chart Toggle
      document.querySelectorAll("#diversity-group .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll("#diversity-group .seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.diversity = btn.getAttribute("data-div");
          if (lastAnalysis) renderDiversityChart(lastAnalysis);
        });
      });

      // Event: Theme Toggle
      const btnTheme = document.getElementById("btn-theme");
      btnTheme.addEventListener("click", () => {
        state.theme = state.theme === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", state.theme);
        btnTheme.textContent = state.theme === "dark" ? "🌙 Dunkel" : "☀️ Hell";
        if (lastAnalysis) {
          renderMainChart(lastAnalysis);
          renderDiversityChart(lastAnalysis);
        }
      });

      // Event: Leaderboard Suche, Sortierung & Export
      elTableFilter.addEventListener("input", () => {
        state.tableFilter = elTableFilter.value;
        if (lastAnalysis) renderLeaderboard(lastAnalysis);
      });

      document.querySelectorAll("#leaderboard-table thead th[data-sort]").forEach((th) => {
        th.addEventListener("click", () => {
          const key = th.getAttribute("data-sort");
          if (state.sortKey === key) {
            state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
          } else {
            state.sortKey = key;
            state.sortDir = (key === "rank" || key === "bestRank" || key === "name") ? "asc" : "desc";
          }
          if (lastAnalysis) renderLeaderboard(lastAnalysis);
        });
      });

      document.getElementById("btn-export-csv").addEventListener("click", exportLeaderboardCsv);

      // Resize-Handler (entprellt)
      let resizeTimer = null;
      window.addEventListener("resize", () => {
        if (typeof Plotly === "undefined") return;
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
          try {
            Plotly.Plots.resize(elMainChart);
            Plotly.Plots.resize(elDivChart);
          } catch (_) {}
        }, 120);
      });
    }

    initControls();
    updateAll();
  })();
  </script>
</body>
</html>
"""


def build_plotly_script_tag(embed_plotly: bool) -> str:
    """Liefert entweder das inline eingebettete Plotly-Bundle oder den CDN-Link."""
    if not embed_plotly:
        return '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>'

    try:
        from plotly.offline import get_plotlyjs
        plotly_js = get_plotlyjs()
        return f"<script>{plotly_js}</script>"
    except ImportError:
        print(
            "[WARN] Paket 'plotly' ist nicht installiert – falle auf CDN-Einbindung zurück. "
            "Für vollständige Offline-Nutzung: pip install plotly"
        )
        return '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>'


def render_html(payload: Dict[str, Any], embed_plotly: bool) -> str:
    """Bettet JSON-Daten und Plotly-Script sicher in die HTML-Vorlage ein."""
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Schützt davor, dass "</script>" innerhalb eines Anime-Titels das Script-Tag schließt
    json_str = json_str.replace("</", "<\\/")
    script_tag = build_plotly_script_tag(embed_plotly)

    html = HTML_TEMPLATE.replace("__PLOTLY_SCRIPT_TAG__", script_tag)
    html = html.replace("__DASHBOARD_DATA_JSON__", json_str)
    return html


def write_text_atomic(content: str, output_path: Path) -> None:
    """Schreibt die HTML-Datei atomar über eine temporäre Datei."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".html.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(output_path)


# =============================================================================
# CLI & Einstiegspunkt
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Erstellt ein interaktives Franchise-Dominanz-Dashboard (HTML) aus mal_master.parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optionaler Pfad zur Master-Datei (Standard: automatische Erkennung in data/processed/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Zielpfad der HTML-Datei (Standard: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--power-exponent",
        type=float,
        default=DEFAULT_POWER_EXPONENT,
        help=f"Exponent für den Macht-Index (Standard: {DEFAULT_POWER_EXPONENT}).",
    )
    parser.add_argument(
        "--max-rank",
        type=int,
        default=MAX_SUPPORTED_RANK,
        help=f"Maximal berücksichtigter Rang (Standard: {MAX_SUPPORTED_RANK}).",
    )
    parser.add_argument(
        "--embed-plotly",
        action="store_true",
        help="Bettet Plotly.js direkt in die HTML-Datei ein (funktioniert dann komplett offline).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Öffnet das erzeugte Dashboard anschließend direkt im Standardbrowser.",
    )
    return parser.parse_args()


def main() -> None:
    configure_console_encoding()
    args = parse_args()

    print(f"[INFO] Projekt-Wurzelverzeichnis: {PROJECT_ROOT}")

    try:
        input_path = resolve_input_path(args.input)
        print(f"[INFO] Lade Master-Datensatz: {input_path}")
        df = load_dataframe(input_path)
    except Exception as exc:
        raise SystemExit(f"[FEHLER] {exc}") from exc

    try:
        payload = build_dashboard_payload(
            df=df,
            source_name=input_path.name,
            power_exponent=args.power_exponent,
            max_rank=args.max_rank,
        )
    except Exception as exc:
        raise SystemExit(f"[FEHLER] Datenaufbereitung fehlgeschlagen: {exc}") from exc

    output_path = args.output
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    try:
        html = render_html(payload=payload, embed_plotly=args.embed_plotly)
        write_text_atomic(html, output_path)
    except Exception as exc:
        raise SystemExit(f"[FEHLER] Konnte HTML nicht schreiben: {exc}") from exc

    size_kb = output_path.stat().st_size / 1024.0
    meta = payload["meta"]
    print(
        f"[OK] Dashboard gespeichert: {output_path} ({size_kb:.1f} KB)\n"
        f"     Zeitraum   : {meta['min_date'][:7]} bis {meta['max_date'][:7]} ({meta['total_months']} Monate)\n"
        f"     Franchises : {meta['total_franchises']} | Einträge: {meta['total_entries']}\n"
        f"     Cutoffs    : {meta['available_cutoffs']}"
    )

    if args.open:
        try:
            webbrowser.open(output_path.resolve().as_uri())
            print("[INFO] Dashboard im Browser geöffnet.")
        except Exception as exc:
            print(f"[WARN] Konnte Browser nicht automatisch öffnen: {exc}")


if __name__ == "__main__":
    main()