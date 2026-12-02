"""Persistent user-local historical results store. Never modifies model files."""
from __future__ import annotations
import sqlite3
from pathlib import Path
import pandas as pd
from results_parser import RESULT_COLUMNS

# models/ is directly under the project root, so parent.parent is the project root.
DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "race_history.sqlite3"


def save_results(df: pd.DataFrame, db_path: Path = DEFAULT_DB) -> tuple[int, int]:
    """Return (new rows, duplicate rows); duplicate imports are skipped."""
    if df.empty: return 0,0
    if not set(RESULT_COLUMNS).issubset(df.columns):
        raise ValueError("Historical result columns are missing; review the extraction first.")
    if df[["race_date", "track", "race_number", "horse", "program_number", "finish_position"]].isna().any().any():
        raise ValueError("Fix missing date, track, race, horse, program or finish before saving.")
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    created=0
    ignored=0
    with sqlite3.connect(db_path) as cx:
        cx.execute('''CREATE TABLE IF NOT EXISTS race_results (
            race_date TEXT NOT NULL, track TEXT NOT NULL, track_name TEXT,
            race_number INTEGER NOT NULL, race_type TEXT, distance_furlongs REAL,
            surface TEXT, purse_usd INTEGER, weather TEXT, track_condition TEXT,
            final_time TEXT, fractional_times TEXT, horse TEXT NOT NULL,
            program_number INTEGER NOT NULL, post_position INTEGER, finish_position INTEGER NOT NULL,
            jockey TEXT, trainer TEXT, weight_lbs INTEGER, equipment TEXT,
            last_raced TEXT, last_race_track TEXT, start_position INTEGER,
            quarter_call TEXT, half_call TEXT, three_quarter_call TEXT, stretch_call TEXT,
            finish_call TEXT, final_odds REAL, comments TEXT,
            source_page INTEGER, source_sha256 TEXT,
            PRIMARY KEY (race_date, track, race_number, program_number)
        )''')
        query = ("INSERT OR IGNORE INTO race_results (" + ", ".join(RESULT_COLUMNS) + ") VALUES (" + ",".join("?" for _ in RESULT_COLUMNS) + ")")
        for entry in df[RESULT_COLUMNS].itertuples(index=False,name=None):
            clean = [None if pd.isna(v) else (v.item() if hasattr(v,"item") else v) for v in entry]
            cursor=cx.execute(query,clean)
            if cursor.rowcount==1: created+=1
            else: ignored+=1
    return created,ignored


def load_results(db_path: Path = DEFAULT_DB) -> pd.DataFrame:
    if not Path(db_path).exists(): return pd.DataFrame(columns=RESULT_COLUMNS)
    with sqlite3.connect(db_path) as cx:
        return pd.read_sql_query("SELECT * FROM race_results ORDER BY race_date, track, race_number, finish_position", cx)


def save_source_chart(data: bytes, expected_digest: str, db_path: Path = DEFAULT_DB) -> Path:
    """Keep original chart (including unstructured footnotes and payouts) alongside data."""
    import hashlib
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError("PDF has changed since extraction. Re-extract before saving.")
    folder = Path(db_path).parent / "source_charts"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{expected_digest}.pdf"
    if not dest.exists():
        dest.write_bytes(data)
    return dest
