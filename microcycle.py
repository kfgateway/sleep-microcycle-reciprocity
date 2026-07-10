"""
microcycle.py
=============
Stage 2 of the analysis pipeline.

Turns the cleaned athlete-day panel from ``data_prep.py`` into a *temporally
ordered, phase-annotated* panel ready for the multilevel vector-autoregression
in ``model_mlvar.py``. Concretely it:

1. Reconstructs within-athlete chronology from file row order (the REST data are
   anonymised to weekday only) and **validates** it against weekday progression.
2. Encodes the competitive-microcycle phase from the MD-X labels, at two
   granularities (fine and coarse), with a configurable reference level.
3. Builds day-to-day lag-1 design frames (t-1 -> t) that never bridge a gap,
   attributing each transition to a chosen phase (origin night by default).

Why file row order is trustworthy here
---------------------------------------
After ``data_prep.deduplicate_nights`` every athlete has exactly 17 rows, and the
recorded weekday advances by +1 (mod 7) at every step with zero exceptions; the
MD-X labels also march forward coherently (MD-3 -> MD-2 -> MD-1 -> MD -> MD+1,
and the congested "MD+1 / MD-2" is always followed by MD-1). Both facts are
verified programmatically in :func:`validate_chronology`, which raises if a
future data revision violates them. We therefore treat consecutive rows as
consecutive calendar days.

MD-X phase semantics
--------------------
- MD    : match day
- MD-1/-2/-3 : 1/2/3 days before a match (anticipatory/tapering)
- MD+1  : 1 day after a match (acute recovery)
- "MD+1 / MD-2" : a congested-fixture day that is simultaneously post-match and
  pre-next-match; kept as its own token ``MD+1|MD-2``.
- missing label : a training day with no nearby match -> token ``TRAIN`` (reference).

Coarse scheme (for interaction power with N=21, T=17):
    TRAIN | PRE (MD-3/-2/-1) | MATCH (MD) | POST (MD+1) | CONGESTED (MD+1|MD-2)

Outputs
-------
- data/processed/panel_microcycle.parquet : panel + day_index, weekday_step,
  phase_fine, phase_coarse
- outputs/tables/phase_distribution.csv    : counts per phase (both schemes)
- outputs/tables/microcycle_timeline.csv   : athlete x day_index grid of phase
  (tidy long form; feeds the Figure-1 microcycle schematic)

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import utils
from data_prep import (
    N_DAYS_PER_ATHLETE_EXPECTED,
    WEEKDAY_TO_INT,
)

__all__ = [
    "PHASE_RAW_TO_TOKEN", "PHASE_FINE_ORDER", "PHASE_COARSE_MAP",
    "PHASE_COARSE_ORDER", "assign_day_index", "validate_chronology",
    "build_phase", "build_lagged_frame", "run",
]

logger = utils.get_logger("microcycle")

# --------------------------------------------------------------------------- #
# Phase vocabulary                                                            #
# --------------------------------------------------------------------------- #

TRAIN_TOKEN = "TRAIN"
CONGESTED_TOKEN = "MD+1|MD-2"

# Raw MD-X label (as it appears in daily_responses.csv) -> analysis token.
PHASE_RAW_TO_TOKEN: Dict[str, str] = {
    "MD-3": "MD-3",
    "MD-2": "MD-2",
    "MD-1": "MD-1",
    "MD": "MD",
    "MD+1": "MD+1",
    "MD+1 / MD-2": CONGESTED_TOKEN,
}
# Fine-grained ordered levels; TRAIN is the natural reference (a match-free day).
PHASE_FINE_ORDER: List[str] = [
    TRAIN_TOKEN, "MD-3", "MD-2", "MD-1", "MD", "MD+1", CONGESTED_TOKEN,
]
# Coarse collapse for models where 7 phases would over-fragment the data.
PHASE_COARSE_MAP: Dict[str, str] = {
    TRAIN_TOKEN: "TRAIN",
    "MD-3": "PRE", "MD-2": "PRE", "MD-1": "PRE",
    "MD": "MATCH",
    "MD+1": "POST",
    CONGESTED_TOKEN: "CONGESTED",
}
PHASE_COARSE_ORDER: List[str] = ["TRAIN", "PRE", "MATCH", "POST", "CONGESTED"]


# --------------------------------------------------------------------------- #
# Chronology                                                                  #
# --------------------------------------------------------------------------- #

def assign_day_index(panel: pd.DataFrame) -> pd.DataFrame:
    """Add a 0-based ``day_index`` per athlete using stable chronological order.

    Order key is ``_source_row`` (original file order) when present, else the
    current row order. Also (re)derives ``weekday_int`` if absent.
    """
    df = panel.copy()
    if "_source_row" not in df.columns:
        logger.warning("_source_row missing; falling back to current row order.")
        df["_source_row"] = np.arange(len(df), dtype=int)
    if "weekday_int" not in df.columns:
        df["weekday_int"] = df["weekday"].map(WEEKDAY_TO_INT).astype("Int64")

    df = df.sort_values(["id", "_source_row"], kind="stable").reset_index(drop=True)
    df["day_index"] = df.groupby("id", sort=False).cumcount().astype(int)
    return df


def validate_chronology(df: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """Validate day ordering and annotate the weekday step between rows.

    Adds:
      - ``weekday_step``            : (weekday_int[t] - weekday_int[t-1]) mod 7,
                                      <NA> for each athlete's first day.
      - ``is_consecutive_with_prev``: True where ``weekday_step == 1``.

    In ``strict`` mode, raises if any within-athlete step != 1 (i.e. a gap or an
    undetected duplicate), or if any athlete's day count deviates from the
    nominal 17. Set ``strict=False`` to only warn (e.g. on revised data).
    """
    df = df.sort_values(["id", "day_index"], kind="stable").reset_index(drop=True)
    wd = df["weekday_int"].astype("Float64")
    prev_wd = df.groupby("id", sort=False)["weekday_int"].shift(1).astype("Float64")
    step = (wd - prev_wd) % 7
    df["weekday_step"] = step.astype("Int64")
    df["is_consecutive_with_prev"] = (df["weekday_step"] == 1)

    # Athlete-level day counts.
    counts = df.groupby("id", sort=False)["day_index"].size()
    bad_counts = counts[counts != N_DAYS_PER_ATHLETE_EXPECTED]

    # Non-consecutive interior steps (ignore each athlete's first row -> <NA>).
    interior = df["weekday_step"].notna()
    n_bad_steps = int(((df["weekday_step"] != 1) & interior).sum())

    if n_bad_steps or len(bad_counts):
        msg = (f"Chronology check: {n_bad_steps} non-consecutive step(s); "
               f"{len(bad_counts)} athlete(s) with off-nominal day counts "
               f"{bad_counts.to_dict()}.")
        if strict:
            raise ValueError(msg + " (run data_prep.deduplicate_nights first, "
                             "or pass strict=False to override)")
        logger.warning(msg)
    else:
        logger.info("Chronology validated: all steps consecutive; all athletes "
                    "have %d days.", N_DAYS_PER_ATHLETE_EXPECTED)
    return df


# --------------------------------------------------------------------------- #
# Phase encoding                                                              #
# --------------------------------------------------------------------------- #

def build_phase(
    df: pd.DataFrame, reference: str = TRAIN_TOKEN
) -> pd.DataFrame:
    """Encode ``phase_fine`` and ``phase_coarse`` as ordered categoricals.

    Missing MD-X labels become ``TRAIN``. Any unrecognised raw label raises,
    rather than being silently bucketed.
    """
    df = df.copy()
    raw = df["matchday"].astype("string")

    unknown = set(raw.dropna().unique()) - set(PHASE_RAW_TO_TOKEN)
    if unknown:
        raise ValueError(f"Unrecognised MD-X label(s): {sorted(unknown)}")

    fine = raw.map(PHASE_RAW_TO_TOKEN).fillna(TRAIN_TOKEN)
    coarse = fine.map(PHASE_COARSE_MAP)

    df["phase_fine"] = pd.Categorical(
        fine, categories=PHASE_FINE_ORDER, ordered=False)
    df["phase_coarse"] = pd.Categorical(
        coarse, categories=PHASE_COARSE_ORDER, ordered=False)

    # Put the requested reference level first so downstream dummy-coding treats
    # it as baseline (statsmodels/patsy and most Bayesian design builders honour
    # the first category as reference when using an explicit ordering).
    for col, order in (("phase_fine", PHASE_FINE_ORDER),
                       ("phase_coarse", PHASE_COARSE_ORDER)):
        if reference in order:
            reordered = [reference] + [c for c in order if c != reference]
            df[col] = df[col].cat.reorder_categories(reordered, ordered=False)
        else:
            logger.warning("Reference '%s' not a level of %s; leaving as-is.",
                           reference, col)
    return df


# --------------------------------------------------------------------------- #
# Lagged design                                                               #
# --------------------------------------------------------------------------- #

def build_lagged_frame(
    df: pd.DataFrame,
    variables: List[str],
    phase_col: str = "phase_coarse",
    phase_attribution: str = "origin",
    require_consecutive: bool = True,
    drop_missing: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Construct lag-1 (t-1 -> t) modelling rows for a multilevel VAR(1).

    For each athlete and each day ``t >= 1`` this emits one row containing, for
    every variable ``v`` in ``variables``:
        - ``v``       : value on day t   (the outcome side)
        - ``v_lag1``  : value on day t-1  (the predictor side)
    plus ``id``, ``day_index`` (= t), and ``phase`` for the transition.

    Parameters
    ----------
    phase_attribution : {"origin", "destination"}
        Attribute the transition's phase to the predictor night t-1 ("origin",
        default -- e.g. "poor sleep *on MD-1 night* predicts next-day readiness")
        or to the outcome day t ("destination").
    require_consecutive : bool
        If True (default), only pairs where day ``t`` immediately follows day
        ``t-1`` (``day_index`` differs by 1 and weekday step is 1) are kept, so
        no lag ever bridges a gap. Relies on ``is_consecutive_with_prev`` from
        :func:`validate_chronology`.
    drop_missing : sequence of column names, optional
        If None (default), rows with missing values in ``v``/``v_lag1`` are
        RETAINED -- the caller decides whether to enforce complete cases. This
        lets a full-likelihood / latent-centering model consume every transition,
        while complete-case consumers (e.g. the frequentist cross-checks) pass the
        columns they require here to drop incomplete rows.

    Returns
    -------
    Long DataFrame with one row per valid athlete-day transition.
    """
    if phase_attribution not in {"origin", "destination"}:
        raise ValueError("phase_attribution must be 'origin' or 'destination'")
    missing = [v for v in variables if v not in df.columns]
    if missing:
        raise KeyError(f"Variables absent from panel: {missing}")

    df = df.sort_values(["id", "day_index"], kind="stable").reset_index(drop=True)
    g = df.groupby("id", sort=False)

    out = pd.DataFrame({
        "id": df["id"].to_numpy(),
        "day_index": df["day_index"].to_numpy(),
    })
    for v in variables:
        out[v] = df[v].to_numpy()
        out[f"{v}_lag1"] = g[v].shift(1).to_numpy()

    # Phase of the transition.
    if phase_attribution == "origin":
        out["phase"] = g[phase_col].shift(1).to_numpy()
    else:
        out["phase"] = df[phase_col].to_numpy()

    # Keep only genuine lag pairs (drop each athlete's first day, and any gap).
    valid = g.cumcount().to_numpy() >= 1
    if require_consecutive:
        if "is_consecutive_with_prev" not in df.columns:
            raise KeyError("is_consecutive_with_prev missing; call "
                           "validate_chronology() before build_lagged_frame().")
        valid &= df["is_consecutive_with_prev"].fillna(False).to_numpy()

    out = out.loc[valid].reset_index(drop=True)
    # Preserve categorical dtype/ordering for the phase column.
    if isinstance(df[phase_col].dtype, pd.CategoricalDtype):
        out["phase"] = pd.Categorical(
            out["phase"], categories=df[phase_col].cat.categories, ordered=False)

    if drop_missing is not None:
        cols = [c for c in drop_missing if c in out.columns]
        out = out.dropna(subset=cols).reset_index(drop=True)

    logger.info("Lagged frame: %d transitions over %d variables (phase=%s, %s).",
                len(out), len(variables), phase_col, phase_attribution)
    return out


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def _phase_distribution(df: pd.DataFrame) -> pd.DataFrame:
    fine = (df["phase_fine"].value_counts()
            .reindex(PHASE_FINE_ORDER).rename("count").rename_axis("phase")
            .reset_index().assign(scheme="fine"))
    coarse = (df["phase_coarse"].value_counts()
              .reindex(PHASE_COARSE_ORDER).rename("count").rename_axis("phase")
              .reset_index().assign(scheme="coarse"))
    return pd.concat([coarse, fine], ignore_index=True)[["scheme", "phase", "count"]]


def run(out_dir: Path, reference: str = TRAIN_TOKEN, strict: bool = True) -> Dict:
    """End-to-end Stage 2. Returns a small summary dict."""
    processed_dir = out_dir / "processed"
    tables_dir = out_dir / "tables"

    panel = utils.read_table(processed_dir, "panel")
    panel = assign_day_index(panel)
    panel = validate_chronology(panel, strict=strict)
    panel = build_phase(panel, reference=reference)

    utils.save_table(panel, processed_dir / "panel_microcycle.parquet")

    dist = _phase_distribution(panel)
    utils.save_table(dist, tables_dir / "phase_distribution.csv")

    timeline = (panel[["id", "day_index", "weekday", "phase_fine", "phase_coarse"]]
                .sort_values(["id", "day_index"]).reset_index(drop=True))
    utils.save_table(timeline, tables_dir / "microcycle_timeline.csv")

    summary = {
        "n_athletes": int(panel["id"].nunique()),
        "n_athlete_days": int(len(panel)),
        "reference_phase": reference,
        "phase_fine_counts": panel["phase_fine"].value_counts()
        .reindex(PHASE_FINE_ORDER).to_dict(),
        "phase_coarse_counts": panel["phase_coarse"].value_counts()
        .reindex(PHASE_COARSE_ORDER).to_dict(),
    }
    logger.info("Stage 2 complete. Wrote panel_microcycle.parquet (%d rows).",
                len(panel))
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Microcycle phase & chronology (Stage 2).")
    p.add_argument("--out-dir", type=Path, default=Path("data"),
                   help="Base dir holding processed/ (from Stage 1) and tables/.")
    p.add_argument("--reference", default=TRAIN_TOKEN,
                   help="Reference phase level for dummy-coding (default TRAIN).")
    p.add_argument("--no-strict", action="store_true",
                   help="Warn instead of raising on chronology violations.")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    summary = run(args.out_dir, reference=args.reference, strict=not args.no_strict)
    import json
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
