"""
data_prep.py
============
Stage 1 of the analysis pipeline for:

    "Phase-Dependent Reciprocal Associations Between Sleep Disturbance and
     Subjective Readiness in Elite Female Football (Soccer) Players Across the
     Competitive Microcycle: Implications for Sleep-Based Athlete Monitoring"

Purpose
-------
Ingest the raw REST dataset (Boeker et al., *Scientific Data* 13:546, 2026;
Zenodo DOI 10.5281/zenodo.16937033, CC BY 4.0), clean it, and assemble a single
tidy athlete-day panel that every downstream stage consumes. This module is the
*schema authority*: canonical column names, categorical encodings, and the data
quirks documented below are defined here and imported elsewhere.

Verified data quirks handled here (confirmed against the raw bytes, not the paper)
---------------------------------------------------------------------------------
1. `daily_responses.csv` is comma-delimited but `initial_questionnaire.csv` is
   SEMICOLON-delimited.
2. `handgrip_kg` uses European comma decimals inside quoted fields (e.g. "46,8")
   and occasional leading whitespace (e.g. "  50"); naive splitting shifts columns.
3. `coffee` contains the categorical token "4 or more" (hence read as string).
4. Three columns carry spaces in their names ("sleep period mean", ...).
5. Dates were removed for anonymisation; only `weekday` remains. Chronology is
   therefore recovered from FILE ROW ORDER (see microcycle.py), which we validate.
6. 13 duplicated nights exist: consecutive rows for the same athlete sharing the
   same weekday AND a byte-identical objective (actigraphy) block, sometimes with
   a differing subjective rating. Removing them yields exactly 21 x 17 = 357
   athlete-days with strictly consecutive calendar days for every athlete.
7. `initial_questionnaire.csv` has one extra row with a missing `id` (unlinkable);
   after dropping it the 21 questionnaire ids match the 21 daily ids exactly.

Outputs
-------
- data/processed/panel.parquet        : 357-row athlete-day panel (daily + trait)
- data/processed/initial_clean.parquet : 21-row baseline/trait table
- outputs/tables/data_quality.json     : provenance + missingness + dedup report

Design notes
------------
- No network access, deterministic, side-effect-free except explicit file writes.
- Nothing is silently imputed or clipped; out-of-range values are reported, kept.
- Depends only on the standard library, pandas, and numpy for portability.

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import utils

__all__ = [
    "WEEKDAYS", "WEEKDAY_TO_INT", "DAILY_RENAME", "OBJECTIVE_SLEEP_COLS",
    "SUBJECTIVE_SLEEP_COLS", "STRAIN_COLS", "CAFFEINE_UNIT_COLS",
    "LIKERT_MAP", "load_daily", "deduplicate_nights", "load_initial",
    "assemble_panel", "run",
]

logger = utils.get_logger("data_prep")

# --------------------------------------------------------------------------- #
# Canonical schema (single source of truth for the whole project)             #
# --------------------------------------------------------------------------- #

WEEKDAYS: List[str] = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]
WEEKDAY_TO_INT: Dict[str, int] = {w: i for i, w in enumerate(WEEKDAYS)}

# Raw -> canonical (snake_case, no embedded spaces) for the daily file.
DAILY_RENAME: Dict[str, str] = {
    "sleep period mean": "sleep_period_mean",
    "sleep period standard deviation": "sleep_period_sd",
    "sleep period msd": "sleep_period_msd",
    "Comments (optional)": "comment",
}

# Objective (actigraphy-derived) block. Also the key used to detect duplicate
# nights: two consecutive same-weekday rows with an identical block are one night.
OBJECTIVE_SLEEP_COLS: List[str] = [
    "sleep_onset", "sleep_offset", "total_sleep_time", "sleep_intervals",
    "longest_interval_start", "longest_interval_end", "longest_interval_duration",
    "sleep_period_mean", "sleep_period_sd", "sleep_period_msd",
]
# Numeric subset of the objective block (clock-time columns stay as strings).
OBJECTIVE_SLEEP_NUMERIC: List[str] = [
    "total_sleep_time", "sleep_intervals", "longest_interval_duration",
    "sleep_period_mean", "sleep_period_sd", "sleep_period_msd",
]
SUBJECTIVE_SLEEP_COLS: List[str] = ["sleepquality", "sleepdura_sr"]
STRAIN_COLS: List[str] = ["readiness", "fatigue", "soreness"]
CAFFEINE_UNIT_COLS: List[str] = ["energy", "cola", "coffee", "tea", "espresso"]

# Plausible-range checks (reported, never enforced by clipping).
VALUE_RANGES: Dict[str, Tuple[float, float]] = {
    "sleepquality": (1, 5), "fatigue": (1, 5), "soreness": (1, 5),
    "readiness": (1, 10), "sleepdura_sr": (0, 24),
    "total_sleep_time": (0, 1440), "sleep_intervals": (0, 100),
}

# Screen-time is ordinal; only "Medium" and "Long" occur in the data.
SCREENTIME_ORDER: Dict[str, int] = {"Short": 1, "Medium": 2, "Long": 3}

# ASBQ (Athlete Sleep Behaviour Questionnaire, Driller et al. 2018): 18 items,
# each 1 (Never) .. 5 (Always); higher total = more maladaptive sleep behaviour.
LIKERT_MAP: Dict[str, int] = {
    "Never": 1, "Rarely": 2, "Sometimes": 3, "Frequently": 4, "Always": 5,
}
ASBQ_PREFIX = "Athlete Sleep Behaviour Questionnaire (ASBQ)"
# Derived 2-item pre-sleep cognitive-arousal index (ASBQ worry-in-bed items):
# our only baseline psychological anchor (trait-level). NOTE: this is a
# purpose-built index, NOT one of Driller et al.'s three validated ASBQ factors
# (routine/environmental, behavioural, sport-related). Report it as such.
# Matched by substring to avoid brittleness.
ASBQ_WORRY_SUBSTRINGS = ["think, plan and worry about my sporting performance",
                         "think, plan and worry about issues not related"]

N_ATHLETES_EXPECTED = 21
N_DAYS_PER_ATHLETE_EXPECTED = 17


@dataclass
class Paths:
    """Resolved input/output locations."""
    raw_dir: Path
    processed_dir: Path
    tables_dir: Path
    daily_csv: Path = field(init=False)
    initial_csv: Path = field(init=False)
    actigraphy_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.daily_csv = self.raw_dir / "daily_responses.csv"
        self.initial_csv = self.raw_dir / "initial_questionnaire.csv"
        self.actigraphy_dir = self.raw_dir / "actigraphy"


# --------------------------------------------------------------------------- #
# Small typed helpers                                                         #
# --------------------------------------------------------------------------- #

def _to_float_eu(s: pd.Series) -> pd.Series:
    """Parse a possibly comma-decimal / whitespace-padded numeric string column."""
    cleaned = (
        s.astype("string")
        .str.strip()
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _to_count(s: pd.Series) -> pd.Series:
    """Parse caffeine-unit counts, mapping the categorical '4 or more' -> 4."""
    cleaned = (
        s.astype("string")
        .str.strip()
        .str.replace("4 or more", "4", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _require_columns(df: pd.DataFrame, cols: List[str], where: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"[{where}] expected columns are missing: {missing}")


def _report_out_of_range(df: pd.DataFrame) -> Dict[str, int]:
    """Count (do not alter) values outside plausible ranges; warn if any."""
    report: Dict[str, int] = {}
    for col, (lo, hi) in VALUE_RANGES.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(((vals < lo) | (vals > hi)).sum())
        report[col] = n_bad
        if n_bad:
            logger.warning("%s: %d value(s) outside [%s, %s]", col, n_bad, lo, hi)
    return report


# --------------------------------------------------------------------------- #
# Loaders                                                                     #
# --------------------------------------------------------------------------- #

def load_daily(csv_path: Path) -> pd.DataFrame:
    """Load and type-clean daily_responses.csv (comma-delimited).

    Preserves original within-file order via ``_source_row`` so that microcycle.py
    can reconstruct chronology. Returns canonical column names.
    """
    logger.info("Loading daily responses: %s", csv_path)
    # `coffee` and `handgrip_kg` are read as strings then converted explicitly.
    df = pd.read_csv(csv_path, dtype={"coffee": "string", "handgrip_kg": "string"})
    df = df.rename(columns=DAILY_RENAME)

    _require_columns(
        df,
        ["id", "weekday", "matchday", "caffeine_mg", "caffeine_time", "screentime"]
        + OBJECTIVE_SLEEP_NUMERIC + SUBJECTIVE_SLEEP_COLS + STRAIN_COLS,
        where="daily",
    )

    # Stable chronological key = file row order.
    df = df.reset_index(drop=True)
    df["_source_row"] = np.arange(len(df), dtype=int)

    # Numeric coercions for the quirky columns.
    df["handgrip_kg"] = _to_float_eu(df["handgrip_kg"])
    for c in CAFFEINE_UNIT_COLS:
        if c in df.columns:
            df[c] = _to_count(df[c])

    # Weekday integer (Mon=0..Sun=6); assert the vocabulary is exactly as expected.
    unknown_wd = set(df["weekday"].dropna().unique()) - set(WEEKDAYS)
    if unknown_wd:
        raise ValueError(f"Unexpected weekday label(s): {sorted(unknown_wd)}")
    df["weekday_int"] = df["weekday"].map(WEEKDAY_TO_INT).astype("Int64")

    # Ordinal screen-time and an evening-caffeine flag (missing preserved as <NA>).
    df["screentime_ord"] = df["screentime"].map(SCREENTIME_ORDER).astype("Int64")
    df["evening_caffeine"] = (
        df["caffeine_time"].where(df["caffeine_time"].notna()).eq("Evening")
    ).astype("boolean")
    df.loc[df["caffeine_time"].isna(), "evening_caffeine"] = pd.NA

    _report_out_of_range(df)

    n_ath = df["id"].nunique()
    if n_ath != N_ATHLETES_EXPECTED:
        logger.warning("Expected %d athletes, found %d", N_ATHLETES_EXPECTED, n_ath)
    logger.info("Daily loaded: %d rows, %d athletes", len(df), n_ath)
    return df


def deduplicate_nights(
    daily: pd.DataFrame, resolution: str = "first"
) -> Tuple[pd.DataFrame, Dict]:
    """Remove duplicated nights.

    A duplicate is a row whose *immediately preceding* row (within the same
    athlete, in file order) has the same ``weekday`` AND a byte-identical
    objective actigraphy block (``OBJECTIVE_SLEEP_COLS``). This is deliberately
    conservative: it never merges rows that differ objectively, and it cannot
    fire across different weekdays.

    Parameters
    ----------
    resolution : {"first", "last"}
        Which member of a duplicate pair to keep. Objective values are identical
        by construction; the choice only affects the (differing) subjective
        ratings. "first" keeps the earliest submission (default).

    Returns
    -------
    (clean_df, report)
    """
    if resolution not in {"first", "last"}:
        raise ValueError("resolution must be 'first' or 'last'")

    # Work on a clean 0..n-1 RangeIndex so group indices are absolute positions.
    daily = daily.reset_index(drop=True)
    obj_present = [c for c in OBJECTIVE_SLEEP_COLS if c in daily.columns]
    keep_mask = np.ones(len(daily), dtype=bool)
    per_athlete: Dict[str, int] = {}

    for aid, g in daily.groupby("id", sort=False):
        pos = g.index.to_numpy()  # absolute row positions, in file order
        # Stringify the objective block once so NaNs compare equal to NaNs.
        obj = g[obj_present].astype("string").fillna("<NA>").to_numpy()
        wd = g["weekday"].astype("string").to_numpy()
        dropped_here = 0
        for k in range(1, len(pos)):
            same_weekday = wd[k] == wd[k - 1]
            same_objective = np.array_equal(obj[k], obj[k - 1])
            if same_weekday and same_objective:
                keep_mask[pos[k] if resolution == "first" else pos[k - 1]] = False
                dropped_here += 1
        if dropped_here:
            per_athlete[aid] = dropped_here

    clean = daily.loc[keep_mask].reset_index(drop=True)

    report = {
        "rows_before": int(len(daily)),
        "rows_after": int(len(clean)),
        "n_duplicate_rows_removed": int(len(daily) - len(clean)),
        "athletes_affected": len(per_athlete),
        "per_athlete_removed": {k[:8]: v for k, v in per_athlete.items()},
        "resolution": resolution,
    }
    logger.info(
        "Dedup: %d -> %d rows (removed %d across %d athletes)",
        report["rows_before"], report["rows_after"],
        report["n_duplicate_rows_removed"], report["athletes_affected"],
    )

    # Post-condition: every athlete should now have the nominal day count.
    counts = clean.groupby("id", sort=False).size()
    if not (counts == N_DAYS_PER_ATHLETE_EXPECTED).all():
        logger.warning(
            "After dedup, per-athlete day counts vary: %s",
            counts.value_counts().to_dict(),
        )
    return clean, report


def load_initial(csv_path: Path) -> pd.DataFrame:
    """Load and score initial_questionnaire.csv (SEMICOLON-delimited).

    Drops the single unlinkable row (missing id), scores the 18 ASBQ items to a
    total and a derived 2-item pre-sleep cognitive-arousal index (the two ASBQ
    worry-in-bed items; not an official ASBQ subscale), and
    parses demographics. Returns one row per athlete keyed by ``id``.
    """
    logger.info("Loading initial questionnaire: %s", csv_path)
    q = pd.read_csv(csv_path, sep=";")
    _require_columns(q, ["id"], where="initial")

    n_nan_id = int(q["id"].isna().sum())
    if n_nan_id:
        logger.info("Dropping %d questionnaire row(s) with missing id", n_nan_id)
        q = q.dropna(subset=["id"]).copy()

    # Locate ASBQ items by prefix; score Likert text -> 1..5.
    asbq_cols = [c for c in q.columns if c.startswith(ASBQ_PREFIX)]
    if len(asbq_cols) != 18:
        logger.warning("Expected 18 ASBQ items, found %d", len(asbq_cols))
    unknown = set(pd.unique(q[asbq_cols].values.ravel())) - set(LIKERT_MAP) - {np.nan}
    unknown = {u for u in unknown if pd.notna(u)}
    if unknown:
        raise ValueError(f"Unexpected ASBQ response label(s): {sorted(unknown)}")
    asbq_scored = q[asbq_cols].apply(lambda s: s.map(LIKERT_MAP))

    worry_cols = [
        c for c in asbq_cols if any(sub in c for sub in ASBQ_WORRY_SUBSTRINGS)
    ]
    if len(worry_cols) != 2:
        logger.warning("Expected 2 ASBQ worry items, found %d", len(worry_cols))

    out = pd.DataFrame({"id": q["id"].to_numpy()})
    # Total only where the full instrument was completed (avoids partial sums).
    out["asbq_total"] = asbq_scored.sum(axis=1, min_count=len(asbq_cols)).to_numpy()
    out["asbq_presleep_arousal"] = (
        asbq_scored[worry_cols].mean(axis=1).to_numpy()
    )

    # Demographics, located by substring to tolerate minor header variation.
    def find(sub: str) -> str | None:
        hits = [c for c in q.columns if sub.lower() in c.lower()]
        return hits[0] if hits else None

    age_c, h_c, w_c = find("age"), find("height"), find("weight")
    nic_c, con_c = find("nicotine"), find("contracept")
    med_c, place_c = find("sleep medication"), find("placement of the sensor")

    if age_c:   out["age"] = pd.to_numeric(q[age_c], errors="coerce").to_numpy()
    if h_c:     out["height_cm"] = pd.to_numeric(q[h_c], errors="coerce").to_numpy()
    if w_c:     out["weight_kg"] = pd.to_numeric(q[w_c], errors="coerce").to_numpy()
    if nic_c:   out["nicotine"] = q[nic_c].astype("string").str.strip().to_numpy()
    if con_c:   out["contraceptive"] = q[con_c].astype("string").str.strip().to_numpy()
    if med_c:   out["sleep_medication"] = q[med_c].astype("string").str.strip().to_numpy()
    if place_c: out["sensor_placement"] = q[place_c].astype("string").str.strip().to_numpy()

    logger.info("Initial loaded & scored: %d athletes", out["id"].nunique())
    return out.reset_index(drop=True)


def assemble_panel(daily_clean: pd.DataFrame, initial: pd.DataFrame) -> pd.DataFrame:
    """Left-merge cleaned daily rows with per-athlete baseline traits on ``id``.

    Validates that every daily id has exactly one questionnaire match (or none),
    and that the merge does not duplicate rows.
    """
    dup_q = initial["id"].duplicated().sum()
    if dup_q:
        raise ValueError(f"initial table has {dup_q} duplicate id(s); cannot merge")

    daily_ids, q_ids = set(daily_clean["id"]), set(initial["id"])
    only_daily = daily_ids - q_ids
    if only_daily:
        logger.warning("%d athlete(s) lack a questionnaire match", len(only_daily))
    if not daily_ids.issubset(q_ids) and daily_ids != q_ids:
        logger.info("Daily ids not fully covered by questionnaire (see above).")

    n_before = len(daily_clean)
    panel = daily_clean.merge(initial, on="id", how="left", validate="many_to_one")
    if len(panel) != n_before:
        raise RuntimeError("Merge changed row count; check id integrity.")

    logger.info("Panel assembled: %d rows x %d cols", panel.shape[0], panel.shape[1])
    return panel


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def _missingness(df: pd.DataFrame, cols: List[str]) -> Dict[str, float]:
    present = [c for c in cols if c in df.columns]
    return {c: round(float(df[c].isna().mean()), 4) for c in present}


def run(raw_dir: Path, out_dir: Path, resolution: str = "first") -> Dict:
    """End-to-end Stage 1. Returns the data-quality report dict."""
    paths = Paths(
        raw_dir=raw_dir,
        processed_dir=out_dir / "processed",
        tables_dir=out_dir / "tables",
    )

    daily = load_daily(paths.daily_csv)
    daily_clean, dedup_report = deduplicate_nights(daily, resolution=resolution)
    initial = load_initial(paths.initial_csv)
    panel = assemble_panel(daily_clean, initial)

    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    utils.save_table(panel, paths.processed_dir / "panel.parquet")
    utils.save_table(initial, paths.processed_dir / "initial_clean.parquet")

    report = {
        "provenance": {
            "dataset": "REST (Boeker et al., Sci Data 13:546, 2026)",
            "zenodo_doi": "10.5281/zenodo.16937033",
            "license": "CC BY 4.0",
        },
        "n_athletes": int(panel["id"].nunique()),
        "n_athlete_days": int(len(panel)),
        "dedup": dedup_report,
        "daily_missingness": _missingness(
            panel,
            SUBJECTIVE_SLEEP_COLS + STRAIN_COLS
            + ["total_sleep_time", "sleep_intervals", "matchday",
               "handgrip_kg", "caffeine_mg", "screentime_ord"],
        ),
        "phase_raw_counts": panel["matchday"].value_counts(dropna=False)
        .rename(index={np.nan: "NaN(training)"}).to_dict(),
        "baseline_missingness": _missingness(
            initial, ["asbq_total", "asbq_presleep_arousal", "age",
                      "height_cm", "weight_kg"]),
    }
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    with open(paths.tables_dir / "data_quality.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False,
                  default=lambda o: int(o) if isinstance(o, np.integer) else str(o))

    logger.info("Stage 1 complete. Wrote panel.parquet (%d rows).", len(panel))
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="REST data preparation (Stage 1).")
    p.add_argument("--raw-dir", type=Path, required=True,
                   help="Directory containing daily_responses.csv, "
                        "initial_questionnaire.csv, and actigraphy/.")
    p.add_argument("--out-dir", type=Path, default=Path("data"),
                   help="Base output directory (creates processed/ and tables/).")
    p.add_argument("--resolution", choices=["first", "last"], default="first",
                   help="Which member of a duplicate night pair to keep.")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    report = run(args.raw_dir, args.out_dir, resolution=args.resolution)
    print(json.dumps(report, indent=2, ensure_ascii=False,
                     default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))


if __name__ == "__main__":
    main()
