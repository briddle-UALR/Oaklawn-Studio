"""Equibase-style *completed race charts* -> historical result rows.

Charts contain post-race target labels. They MUST NOT be passed to a pre-race
prediction routine as if they were a current race card. Parse only text-backed
charts; keep per-page raw text for audit. Not an unrestricted general PDF parser.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from typing import Any
import hashlib
import re

import pymupdf as fitz
import pandas as pd
import pdfplumber

# Used by local SQLite archive and CSV export; never mapped to model input fields.
RESULT_COLUMNS = [
    "race_date", "track", "track_name", "race_number", "race_type", "distance_furlongs",
    "surface", "purse_usd", "weather", "track_condition", "final_time",
    "fractional_times", "horse", "program_number", "post_position", "finish_position",
    "jockey", "trainer", "weight_lbs", "equipment", "last_raced", "last_race_track",
    "start_position", "quarter_call", "half_call", "three_quarter_call", "stretch_call",
    "finish_call", "final_odds", "comments", "source_page", "source_sha256",
]

MONTH = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
DATE = re.compile(rf"\b(?:{MONTH})\s+\d{{1,2}},?\s+20\d{{2}}\b", re.I)
RACE_ID = re.compile(r"\bRace\s*(\d{1,2})\b", re.I)
TRAINER_PAIR = re.compile(r"(?:^|;)\s*(\d{1,2})\s*[-–]\s*([^;]+)")


@dataclass
class ResultsExtraction:
    entries: pd.DataFrame
    races: list[dict[str, Any]]
    pages: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


def is_race_results_chart(data: bytes) -> bool:
    """Distinguish a completed chart from a pre-race program."""
    if not data.startswith(b"%PDF"):
        return False
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            for page in list(doc)[:5]:
                s = page.get_text("text")
                compact = re.sub(r"\s+", "", s).upper()
                if ("LASTRACED" in compact and "HORSE" in compact and "FIN" in compact
                        and ("FRACTIONALTIMES" in compact or "FINALTIME" in compact)):
                    return True
    except (RuntimeError, ValueError, OSError):
        return False
    return False


def _date(text: str) -> str | None:
    m = DATE.search(text)
    if not m:
        return None
    try:
        return datetime.strptime(re.sub(r"\s+", " ", m.group(0)).replace(",", ""), "%B %d %Y").strftime("%Y-%m-%d")
    except ValueError:
        try:
            return pd.to_datetime(m.group(0)).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            return None


def _distance(text: str) -> float | None:
    text = text.lower()
    if "mile" in text:
        # Equibase's written-out fractions
        frac = {"sixteenth": 1/16, "eighth": 1/8, "quarter": 1/4, "half": 1/2,
                "three eighths": 3/8, "three quarters": 3/4}
        m = re.search(r"\b(\d+)\s*(?:and\s*(\d+)\s*/\s*(\d+))?\s*miles?\b", text)
        if m:
            return 8*(int(m.group(1))+(int(m.group(2))/int(m.group(3)) if m.group(2) else 0))
        if re.search(r"\bone\b", text):
            for word, amount in frac.items():
                if word in text:
                    return 8*(1+amount)
            return 8.0
        if "two" in text: return 16.0
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*furlongs?\b", text)
    if m: return float(m.group(1))
    words = {"four":4, "five":5, "six":6, "seven":7, "eight":8, "nine":9, "ten":10}
    for word, n in words.items():
        if re.search(rf"\b{word}\s+furlongs?\b", text): return float(n)
    return None


def _parse_race_metadata(text: str, source_page: int) -> dict[str, Any] | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    heading = next((line for line in lines[:12] if RACE_ID.search(line) and DATE.search(line)), None)
    if not heading: return None
    race_m = RACE_ID.search(heading)
    racedate = _date(heading)
    if not race_m or not racedate: return None
    track_raw = re.split(r"\s+-\s+", heading, maxsplit=1)[0].strip().upper()
    clean = re.sub(r"[^A-Z]", "", track_raw)
    track = "BEL" if "BELMONT" in clean else "OP" if "OAKLAWN" in clean else clean[:16]
    distance_line = next((line.split(":",1)[1].strip() for line in lines if line.lower().startswith("distance:")), "")
    dist = _distance(distance_line)
    surf = "Dirt" if "dirt" in distance_line.lower() else "Turf" if "turf" in distance_line.lower() else (
        "Synthetic" if "synthetic" in distance_line.lower() or "tapeta" in distance_line.lower() else None)
    purse = next((re.search(r"\$([\d,]+)", l) for l in lines if l.lower().startswith("purse:")), None)
    wt = next((l for l in lines if l.lower().startswith("weather:")), "")
    weather = re.search(r"Weather:\s*(.*?)\s*Track:", wt, re.I)
    condition = re.search(r"\bTrack:\s*(\w+)", wt, re.I)
    final = re.search(r"Final\s*Time:\s*([\d:.]+)", text, re.I)
    fraction = next((l for l in lines if l.lower().startswith("fractional times:")), "")
    fractions = re.split(r"\bFinal\s*Time\s*:", fraction, flags=re.I)[0]
    frac_times = re.findall(r"\b\d+(?::\d+)?\.\d+\b", fractions)
    return {
        "race_date": racedate, "track": track, "track_name": "BELMONT PARK" if track == "BEL" else track_raw,
        "race_number": int(race_m.group(1)), "race_type": next((l for l in lines[1:5] if " - Thoroughbred" in l), None),
        "distance_furlongs": dist, "surface": surf,
        "purse_usd": int(purse.group(1).replace(",", "")) if purse else None,
        "weather": weather.group(1).strip() if weather else None,
        "track_condition": condition.group(1) if condition else None,
        "final_time": final.group(1) if final else None,
        "fractional_times": ", ".join(frac_times), "source_page": source_page,
    }


def _parse_trainers(text: str) -> dict[int, str]:
    line = next((l for l in text.splitlines() if l.strip().startswith("Trainers:")), "")
    return {int(num): name.strip() for num, name in TRAINER_PAIR.findall(line.split("Trainers:",1)[-1])}


def _read_chart_table(page: fitz.Page, meta: dict[str, Any], digest: str, trainers: dict[int, str]) -> list[dict[str, Any]]:
    words = page.get_text("words")
    headers = [w for w in words if w[4].strip().lower() == "pgm" and w[0] < 150]
    if not headers: return []
    header = next((w for w in headers if any(x[4].lower() == "raced" and abs(x[1]-w[1]) < 2 for x in words)), None)
    if header is None: return []
    y_head = header[1]
    ends = [w[1] for w in words if w[4].lower() == "fractional" and w[1] > y_head]
    y_end = min(ends) if ends else min(page.rect.height, y_head + 220)
    # Template-independent left column starts: determine x positions using printed headers.
    header_words = [w for w in words if abs(w[1]-y_head) < 2]
    labels = {}
    for w in header_words:
        label = w[4].lower().strip()
        if label in {"pgm", "horse", "wgt", "m/e", "pp", "start", "1/4", "1/2", "3/4", "str", "fin", "odds", "comments"}:
            labels[label] = w[0]
    required = {"pgm", "horse", "wgt", "pp", "start", "fin", "odds", "comments"}
    if not required.issubset(labels): return []
    cols = ["last_raced", "program_number", "horse_jockey", "weight_lbs", "equipment", "post_position",
            "start_position", "quarter_call", "half_call", "three_quarter_call", "stretch_call", "finish_call",
            "final_odds", "comments"]
    keys = ["pgm", "horse", "wgt", "m/e", "pp", "start", "1/4", "1/2", "3/4", "str", "fin", "odds", "comments"]
    # One col before Pgm (Last Raced) and one boundary after last column.
    edges = [0.0] + [labels.get(k, -1) - 2.0 for k in keys] + [page.rect.width + 1]
    if -1 in edges or any(b<=a for a,b in zip(edges,edges[1:])): return []
    candidate_pgms = sorted([w for w in words if y_head+5 < w[1] < y_end-2
                             and labels["pgm"] <= w[0] < labels["horse"] and re.fullmatch(r"\d{1,2}", w[4])],
                            key=lambda w:w[1])
    results=[]
    for pidx, prog in enumerate(candidate_pgms):
        baseline = prog[1]
        row_words = sorted([w for w in words if y_head+5 < w[1] < y_end
                             and abs(w[1]-baseline) < 4.1], key=lambda w:w[0])
        values = {}
        for idx,col in enumerate(cols):
            cell = [w[4] for w in row_words if edges[idx] <= w[0] < edges[idx+1]]
            values[col] = " ".join(cell).strip()
        name_raw = values["horse_jockey"]
        horse_jockey = re.match(r"^(.*?)\s*\((.*)\)\s*$", name_raw)
        if not horse_jockey: continue
        horse, jockey = (s.strip() for s in horse_jockey.groups())
        if not horse: continue
        def pos_int(name: str) -> int | None:
            val = values.get(name, "")
            return int(val) if re.fullmatch(r"\d{1,2}", val) else None
        try:
            final_odds = float(values["final_odds"].rstrip("*"))
        except ValueError:
            final_odds = None
        # Equibase official result charts list finishers in placing order. Do not
        # mistake "14 1/4" for finishing 14th: it means 1st by 4 1/4 lengths.
        # Confirm each row's finishing-call prefix agrees with its display order.
        rank = pidx + 1
        finish_call = values["finish_call"]
        if not finish_call.startswith(str(rank)):
            rank = None  # dead heat / DQ / layout variation -> human review
        last_raced = values["last_raced"]
        old_track = re.search(r"\d{1,2}([A-Z]{2,4})\d+", last_raced)
        row = dict(meta)
        row.update({"horse": horse, "program_number": pos_int("program_number"),
                    "post_position": pos_int("post_position"), "finish_position": rank,
                    "jockey": jockey, "trainer": trainers.get(pos_int("program_number")),
                    "weight_lbs": pos_int("weight_lbs"),
                    "equipment": values["equipment"], "last_raced": last_raced,
                    "last_race_track": old_track.group(1) if old_track else None,
                    "start_position": pos_int("start_position"),
                    "quarter_call": values["quarter_call"], "half_call": values["half_call"],
                    "three_quarter_call": values["three_quarter_call"],
                    "stretch_call": values["stretch_call"], "finish_call": finish_call,
                    "final_odds": final_odds, "comments": values["comments"],
                    "source_page": meta["source_page"], "source_sha256": digest})
        results.append(row)
    return results


def extract_results(data: bytes) -> ResultsExtraction:
    if not data or not data.startswith(b"%PDF"):
        raise ValueError("Upload an Equibase-style text PDF of completed race results.")
    if len(data) > 25*1024*1024:
        raise ValueError("File exceeds 25 MB.")
    digest = hashlib.sha256(data).hexdigest()
    pages=[]
    race_info=[]
    records=[]
    warnings=[]
    with fitz.open(stream=data, filetype="pdf") as doc:
        if len(doc) > 80: raise ValueError("PDF is over 80 pages. Split the file first.")
        with pdfplumber.open(BytesIO(data)) as pdf:
            for i, (page, ppage) in enumerate(zip(doc, pdf.pages), start=1):
                text = ppage.extract_text(x_tolerance=1) or page.get_text("text", sort=True)
                pages.append({"page":i, "text":text})
                meta = _parse_race_metadata(text, i)
                if not meta:
                    warnings.append(f"Page {i}: no supported completed-race chart heading detected.")
                    continue
                race_info.append(meta)
                parsed = _read_chart_table(page,meta,digest,_parse_trainers(text))
                if not parsed: warnings.append(f"Page {i}: race found but no horse rows parsed; examine the chart layout.")
                if parsed and any(p["finish_position"] is None for p in parsed):
                    warnings.append(f"Page {i}: finish calls did not match row order; verify finishing positions.")
                records.extend(parsed)
    df = pd.DataFrame(records, columns=RESULT_COLUMNS)
    if df.empty:
        warnings.append("No rows extracted. This chart layout may need a custom parser or OCR.")
    return ResultsExtraction(entries=df, races=race_info, pages=pages, warnings=warnings)
