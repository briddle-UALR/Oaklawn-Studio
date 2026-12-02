"""Feature preparation shared by Oaklawn Studio (Flask) and the training pipeline.

IMPORTANT: This is a suggested schema, not a trained model. Training must use
exactly the same columns, definitions, scales and preprocessing.
"""

from __future__ import annotations

import pandas as pd

BASE_COLUMNS = [
    "race_date", "track", "race_number", "horse", "post_position",
    "jockey", "trainer", "morning_line", "distance_furlongs", "surface",
    "days_since_last", "last_speed_figure", "avg_speed_last_3",
    "avg_finish_last_3", "career_win_pct", "jockey_win_pct",
    "trainer_win_pct",
]

NUMERIC_COLUMNS = [
    "post_position", "distance_furlongs", "days_since_last",
    "last_speed_figure", "avg_speed_last_3", "avg_finish_last_3",
    "career_win_pct", "jockey_win_pct", "trainer_win_pct",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + ["is_dirt", "is_turf", "is_synthetic"]


def normalize_card(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep expected columns and standardize types without inventing data."""
    frame = frame.copy()
    for col in BASE_COLUMNS:
        if col not in frame.columns:
            frame[col] = None
    frame = frame[BASE_COLUMNS]
    for col in NUMERIC_COLUMNS + ["race_number"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in ["race_date", "track", "horse", "jockey", "trainer", "morning_line", "surface"]:
        frame[col] = frame[col].fillna("").astype(str).str.strip()
    frame["surface"] = frame["surface"].str.title()
    frame["track"] = frame["track"].str.upper()
    # Only rows with a horse name are considered active.
    return frame[frame["horse"].str.len() > 0].reset_index(drop=True)


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build numeric features in a stable order, without filling missing values."""
    frame = normalize_card(frame)
    feats = frame[NUMERIC_COLUMNS].copy()
    for surface in ["Dirt", "Turf", "Synthetic"]:
        feats[f"is_{surface.lower()}"] = (frame["surface"] == surface).astype(float)
    return feats[FEATURE_COLUMNS].astype(float)


def validate_card(frame: pd.DataFrame, required_features: list[str]) -> list[str]:
    """Return issues that should block prediction rather than silently guessing."""
    frame = normalize_card(frame)
    issues: list[str] = []
    if len(frame) < 2:
        issues.append("Enter at least two horses in the selected race.")
    if frame["horse"].str.casefold().duplicated().any():
        issues.append("Each horse name must be unique within a race.")
    if not bool(frame["surface"].isin(["Dirt", "Turf", "Synthetic"]).all()):
        issues.append("Surface must be Dirt, Turf, or Synthetic for each horse.")
    feats = make_features(frame)
    missing = [col for col in required_features if col not in feats.columns]
    if missing:
        issues.append("Unsupported model features: " + ", ".join(missing))
    for col in required_features:
        if col in feats.columns and feats[col].isna().any():
            issues.append(f"Missing or invalid values in {col}.")
    for col in ["career_win_pct", "jockey_win_pct", "trainer_win_pct"]:
        if col in feats.columns and ((feats[col].dropna() < 0) | (feats[col].dropna() > 1)).any():
            issues.append(f"{col} must be decimal fractions between 0 and 1 (e.g., 0.18 for 18%).")
    if "post_position" in feats.columns and (feats["post_position"].dropna() < 1).any():
        issues.append("Post position must be 1 or greater.")
    return issues
