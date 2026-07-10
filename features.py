"""
features.py
===========
Stage 3 of the analysis pipeline.

Turns the ordered, phase-annotated athlete-day panel from ``microcycle.py`` into
a *model-ready* feature table for the Bayesian multilevel vector-autoregression
in ``model_mlvar.py``. It constructs the three scientific constructs of the study
and, crucially, performs the within-/between-person decomposition that lets a
multilevel VAR separate day-to-day *state* dynamics from stable athlete *traits*.

Constructs built here (design decisions, locked)
------------------------------------------------
1. OBJECTIVE SLEEP DISTURBANCE  (higher = more disturbed)
   Primary: a standardized composite of three actigraphy-derived components,
     - total_sleep_time      (reversed: less sleep -> more disturbance)
     - sleep_intervals        (fragmentation: more intervals -> more disturbance)
     - sleep_period_mean      (restlessness: more movement in sleep -> more)
   Reported internal consistency (Cronbach's alpha + mean inter-item r). Two
   single-indicator variants (TST-only, fragmentation-only) are emitted for the
   sensitivity analysis; if the composite fails to cohere, fragmentation-only is
   the pre-registered fallback (it is the most direct index of *disturbance* as
   opposed to *duration*).

2. SUBJECTIVE READINESS  (primary outcome; higher = more ready, native 1-10)
   ``fatigue`` (1-5, higher = less fatigued) is retained as a secondary outcome.
   Note the polarity: in REST all wellness items are scored so that HIGHER = better.

3. SUBJECTIVE-OBJECTIVE SLEEP DISCORDANCE / MISPERCEPTION  (featured secondary)
   Signed standardized difference between self-reported and actigraphy sleep
   duration; positive = overestimation ("slept more than measured"). Also emitted
   in raw minutes for interpretability. Validated with a Bland-Altman summary.

Within-/between-person decomposition (Curran & Bauer, 2011; Hamaker et al., 2015)
---------------------------------------------------------------------------------
Each time-varying model variable ``v`` is standardized to the pooled scale
(``v_z``; mean 0, SD 1 across all athlete-days), then split into
   - ``v_between`` : the athlete's mean of ``v_z``  (level-2 trait; grand-centred
                     automatically because ``v_z`` has grand mean 0)
   - ``v_within``  : ``v_z - v_between``            (level-1 within-athlete state)
Lagging (t-1 -> t) is NOT done here; ``microcycle.build_lagged_frame`` performs it
on the ``*_within`` columns at the modelling stage, so the two concerns stay
separate. Missing values are propagated (never imputed) for the model to handle.

Outputs
-------
- data/processed/model_ready.parquet   : one row per athlete-day, all features
- outputs/tables/feature_dictionary.json: definition/formula/direction per column
- outputs/tables/feature_report.json    : composite reliability, ICCs, Bland-Altman,
                                           missingness (feeds Methods + Table 1)

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import utils

__all__ = [
    "OBJECTIVE_COMPONENTS", "TIME_VARYING_VARS", "TRAIT_VARS",
    "build_objective_sleep", "build_readiness", "build_discordance",
    "decompose_within_between", "center_traits", "feature_report", "run",
]

logger = utils.get_logger("features")

# --------------------------------------------------------------------------- #
# Construct definitions                                                       #
# --------------------------------------------------------------------------- #

# Objective sleep components: (source column, sign so that + => more disturbance)
OBJECTIVE_COMPONENTS: Dict[str, int] = {
    "total_sleep_time": -1,   # more sleep -> less disturbance
    "sleep_intervals": +1,    # more fragmentation -> more disturbance
    "sleep_period_mean": +1,  # more movement during sleep -> more disturbance
}

# Physiological plausibility floor for an actigraphy main-sleep period (minutes).
# Nights below this are treated as MISSING objective sleep (sensor-off/non-wear
# artifacts), not as genuine severe disturbance. Configurable; reported.
MIN_TST_MIN_DEFAULT: float = 120.0

# Time-varying variables decomposed into within/between (standardized) parts.
# PRIMARY objective node is fragmentation: the three components do not form a
# reliable unidimensional composite (reported), so per the pre-registered
# fallback the single most direct disturbance indicator is used.
TIME_VARYING_VARS: List[str] = [
    "sleep_disturbance",            # PRIMARY objective node = +z(fragmentation)
    "sleep_disturbance_tst",        # sensitivity: -z(total_sleep_time)
    "sleep_disturbance_restless",   # sensitivity: +z(restlessness)
    "sleep_disturbance_composite",  # reported (low reliability), sensitivity only
    "readiness",                    # primary outcome
    "fatigue",                      # secondary outcome
    "discordance",                  # featured secondary construct
    "caffeine_mg",                  # time-varying covariate (complete in REST)
]

# Baseline traits (level-2) that are grand-mean-centred for interpretable use.
TRAIT_VARS: List[str] = [
    "asbq_total", "asbq_presleep_arousal", "age", "height_cm", "weight_kg",
]


# --------------------------------------------------------------------------- #
# Numeric helpers                                                             #
# --------------------------------------------------------------------------- #

def _cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach's alpha on complete cases; items must be direction-aligned."""
    d = items.dropna()
    k = d.shape[1]
    if k < 2 or len(d) < 3:
        return float("nan")
    item_var = d.var(axis=0, ddof=1).sum()
    total_var = d.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return (k / (k - 1)) * (1.0 - item_var / total_var)


def _mean_inter_item_r(items: pd.DataFrame) -> float:
    """Mean off-diagonal Pearson correlation among (aligned) items."""
    corr = items.corr()
    m = corr.to_numpy()
    off = m[~np.eye(m.shape[0], dtype=bool)]
    return float(np.nanmean(off)) if off.size else float("nan")


# --------------------------------------------------------------------------- #
# Construct builders                                                          #
# --------------------------------------------------------------------------- #

def flag_valid_objective_sleep(
    df: pd.DataFrame, min_tst_min: float = MIN_TST_MIN_DEFAULT
) -> pd.DataFrame:
    """Add ``objective_sleep_valid``: False where actigraphy TST is missing or
    implausibly short (< ``min_tst_min``), i.e. sensor-off/non-wear artifacts."""
    df = df.copy()
    tst = df["total_sleep_time"].astype(float)
    df["objective_sleep_valid"] = tst.notna() & (tst >= float(min_tst_min))
    n_bad = int((tst.notna() & (tst < float(min_tst_min))).sum())
    logger.info("Objective-sleep validity: %d night(s) below %.0f min flagged "
                "invalid (treated as missing).", n_bad, min_tst_min)
    return df


def build_objective_sleep(
    df: pd.DataFrame, min_tst_min: float = MIN_TST_MIN_DEFAULT
) -> pd.DataFrame:
    """Build objective sleep-disturbance features on VALID nights only.

    Emits disturbance-aligned pooled-z components (``sd_tst`` = -z(TST),
    ``sd_frag`` = +z(fragmentation), ``sd_restless`` = +z(restlessness)); the
    reliability-checked (but multidimensional) ``sleep_disturbance_composite``;
    and the PRIMARY node ``sleep_disturbance`` = ``sd_frag``. Duration and
    restlessness are retained as explicit sensitivity nodes.
    """
    df = flag_valid_objective_sleep(df, min_tst_min=min_tst_min)
    valid = df["objective_sleep_valid"]

    for col in OBJECTIVE_COMPONENTS:
        if col not in df.columns:
            raise KeyError(f"Objective component '{col}' missing from panel.")

    # Standardize on valid nights only, aligned so higher => more disturbed.
    df["sd_tst"] = utils.zscore(df["total_sleep_time"].astype(float).where(valid)) * -1
    df["sd_frag"] = utils.zscore(df["sleep_intervals"].astype(float).where(valid)) * +1
    df["sd_restless"] = utils.zscore(df["sleep_period_mean"].astype(float).where(valid)) * +1

    aligned = df[["sd_tst", "sd_frag", "sd_restless"]]
    df["sleep_disturbance_composite"] = aligned.mean(axis=1).where(
        aligned.notna().sum(axis=1) >= 2
    )

    # PRIMARY node: fragmentation (see module docstring / feature_report).
    df["sleep_disturbance"] = df["sd_frag"]
    # Sensitivity nodes.
    df["sleep_disturbance_tst"] = df["sd_tst"]
    df["sleep_disturbance_restless"] = df["sd_restless"]

    logger.info("Objective sleep features built (primary=fragmentation; n=%d "
                "valid nights).", int(df["sleep_disturbance"].notna().sum()))
    return df


def build_readiness(df: pd.DataFrame) -> pd.DataFrame:
    """Pass through the readiness/strain outcomes with explicit polarity notes.

    ``readiness`` (1-10) and ``fatigue`` (1-5) are kept in their native direction
    (higher = better). A negative sleep-disturbance -> readiness cross-lag therefore
    means disturbance *reduces* next-day readiness. No transformation is applied
    here; standardization happens in :func:`decompose_within_between`.
    """
    for col in ("readiness", "fatigue"):
        if col not in df.columns:
            raise KeyError(f"Outcome '{col}' missing from panel.")
    return df.copy()


def build_discordance(
    df: pd.DataFrame, min_tst_min: float = MIN_TST_MIN_DEFAULT,
    method: str = "zdiff",
) -> pd.DataFrame:
    """Build the subjective-objective sleep discordance (misperception) index.

    Always emits, for nights with BOTH a self-report and a valid objective measure:
    - ``obj_sleep_min`` / ``subj_sleep_min`` : sleep duration (minutes)
    - ``discordance_min``       : subj - obj (raw minutes; + = overestimation)
    - ``discordance_zdiff``     : z(subj_hours) - z(obj_hours)  (signed, scale-free)
    - ``discordance_ratio``     : subj / obj  (perceived : measured; >1 = over-est.)
    - ``discordance_logratio``  : ln(subj / obj)  (symmetric, centred near 0)
    - ``discordance_residual``  : residual of a pooled OLS of subjective on objective
                                  sleep (removes systematic scaling/bias)

    The primary ``discordance`` column is set from ``method``:
        "zdiff"    -> discordance_zdiff   (default; matches earlier behaviour)
        "ratio"    -> discordance_logratio
        "residual" -> discordance_residual
    Its scale is left as-is because downstream ``decompose_within_between`` restandardizes
    it (via ``discordance_z``); the alternatives support the sensitivity analysis and the
    clinical-convention comparison (Sleep Medicine literature).
    """
    valid_methods = {"zdiff", "ratio", "residual"}
    if method not in valid_methods:
        raise ValueError(f"misperception method must be one of {sorted(valid_methods)}")

    df = df.copy()
    if "sleepdura_sr" not in df.columns or "total_sleep_time" not in df.columns:
        raise KeyError("Need 'sleepdura_sr' and 'total_sleep_time' for discordance.")

    tst = df["total_sleep_time"].astype(float)
    valid = tst.notna() & (tst >= float(min_tst_min))  # exclude artifact nights
    both = df["sleepdura_sr"].notna() & valid

    df["obj_sleep_min"] = tst.where(valid)
    df["subj_sleep_min"] = df["sleepdura_sr"].astype(float) * 60.0
    df["discordance_min"] = df["subj_sleep_min"] - df["obj_sleep_min"]

    # (1) z-difference
    z_subj = utils.zscore(df["sleepdura_sr"])
    z_obj = utils.zscore(df["obj_sleep_min"] / 60.0)  # valid-only by construction
    df["discordance_zdiff"] = (z_subj - z_obj).where(both)

    # (2) ratio / log-ratio (perceived : measured)
    ratio = df["subj_sleep_min"] / df["obj_sleep_min"]
    df["discordance_ratio"] = ratio.where(both)
    df["discordance_logratio"] = np.log(ratio.where(both))

    # (3) pooled regression residual of subjective on objective (scaling-free)
    subj_h = df["sleepdura_sr"].astype(float)
    obj_h = df["obj_sleep_min"] / 60.0
    resid = pd.Series(np.nan, index=df.index)
    pair = pd.DataFrame({"s": subj_h, "o": obj_h}).loc[both].dropna()
    if len(pair) >= 3:
        slope, intercept = np.polyfit(pair["o"].to_numpy(), pair["s"].to_numpy(), 1)
        resid = (subj_h - (intercept + slope * obj_h)).where(both)
    df["discordance_residual"] = resid

    primary = {"zdiff": "discordance_zdiff",
               "ratio": "discordance_logratio",
               "residual": "discordance_residual"}[method]
    df["discordance"] = df[primary]

    n = int(df["discordance"].notna().sum())
    logger.info("Discordance built (method=%s) for %d athlete-nights.", method, n)
    return df


def decompose_within_between(
    df: pd.DataFrame, variables: List[str], group: str = "id"
) -> pd.DataFrame:
    """Standardize then split each variable into within- and between-person parts.

    For each ``v``: ``v_z`` (pooled z), ``v_between`` (athlete mean of v_z),
    ``v_within`` (v_z - v_between). Person means use available days only. ``v_z`` is
    retained as the raw standardized series that the latent-centering model consumes
    (it centres on latent athlete means internally rather than on ``v_within``).
    """
    df = df.copy()
    for v in variables:
        if v not in df.columns:
            raise KeyError(f"Cannot decompose missing variable '{v}'.")
        z = utils.zscore(df[v])
        df[f"{v}_z"] = z
        pm = z.groupby(df[group]).transform("mean")  # skips NaN
        df[f"{v}_between"] = pm
        df[f"{v}_within"] = z - pm

    # Diagnostic: within components must average ~0 within each athlete.
    for v in variables:
        wc = df.groupby(group)[f"{v}_within"].mean().abs().max()
        if pd.notna(wc) and wc > 1e-8:
            logger.warning("Within-centering residual for %s: max |mean|=%.2e", v, wc)
    logger.info("Decomposed %d variables into within/between parts.", len(variables))
    return df


def center_traits(df: pd.DataFrame, traits: List[str]) -> pd.DataFrame:
    """Grand-mean-centre level-2 traits so their coefficients are interpretable.

    Because traits are constant within an athlete, centring uses the athlete-level
    (one-value-per-athlete) mean, not the row mean, to avoid weighting by the
    number of days.
    """
    df = df.copy()
    per_ath = df.groupby("id").first()
    for t in traits:
        if t not in df.columns:
            logger.warning("Trait '%s' absent; skipping.", t)
            continue
        grand = per_ath[t].astype(float).mean()
        df[f"{t}_c"] = df[t].astype(float) - grand
    return df


# --------------------------------------------------------------------------- #
# Reporting                                                                   #
# --------------------------------------------------------------------------- #

def feature_report(df: pd.DataFrame) -> Dict:
    """Assemble reliability, ICCs, Bland-Altman, and missingness for the paper."""
    aligned = df[["sd_tst", "sd_frag", "sd_restless"]]
    report: Dict = {
        "primary_objective_node": "sleep_disturbance = +z(sleep_intervals) "
                                  "(fragmentation)",
        "objective_sleep_valid_nights": int(df["objective_sleep_valid"].sum())
        if "objective_sleep_valid" in df.columns else None,
        "objective_composite_reliability": {
            "note": "Composite reported but NOT primary due to low reliability "
                    "(components are distinct sleep dimensions).",
            "components": list(OBJECTIVE_COMPONENTS.keys()),
            "cronbach_alpha": round(_cronbach_alpha(aligned), 3),
            "mean_inter_item_r": round(_mean_inter_item_r(aligned), 3),
            "n_nights": int(df["sleep_disturbance_composite"].notna().sum()),
        },
        "icc_between_athlete": {
            v: round(utils.icc1_oneway(df[v], df["id"]), 3)
            for v in ["sleep_disturbance", "readiness", "fatigue",
                      "discordance", "caffeine_mg"] if v in df.columns
        },
    }

    # Bland-Altman for the misperception construct (subjective vs objective min).
    ba = df[["subj_sleep_min", "obj_sleep_min"]].dropna()
    if len(ba) >= 3:
        diff = ba["subj_sleep_min"] - ba["obj_sleep_min"]
        bias, sd = float(diff.mean()), float(diff.std(ddof=1))
        report["bland_altman_sleep_min"] = {
            "n_pairs": int(len(ba)),
            "bias_subj_minus_obj_min": round(bias, 1),
            "sd_diff_min": round(sd, 1),
            "loa_lower_min": round(bias - 1.96 * sd, 1),
            "loa_upper_min": round(bias + 1.96 * sd, 1),
        }

    model_cols = [f"{v}_within" for v in TIME_VARYING_VARS]
    report["engineered_missingness"] = {
        c: round(float(df[c].isna().mean()), 4)
        for c in model_cols + ["discordance", "sleep_disturbance"] if c in df.columns
    }
    return report


def _feature_dictionary() -> Dict[str, str]:
    return {
        "objective_sleep_valid": "False where actigraphy TST < plausibility floor "
                                 "(non-wear artifact); excluded from objective features.",
        "sleep_disturbance": "PRIMARY objective node = +z(sleep_intervals) "
                             "(fragmentation; higher=more disturbed).",
        "sleep_disturbance_tst": "Sensitivity node: -z(total_sleep_time).",
        "sleep_disturbance_restless": "Sensitivity node: +z(sleep_period_mean).",
        "sleep_disturbance_composite": "Reported-only mean of the three aligned "
                                       "components (low reliability; not primary).",
        "readiness": "Primary outcome, self-reported readiness-to-train (1-10, "
                     "higher=more ready).",
        "fatigue": "Secondary outcome (1-5, higher=less fatigued).",
        "discordance": "PRIMARY misperception index (per config 'misperception': "
                       "zdiff|ratio|residual); +=overestimation.",
        "discordance_min": "Raw misperception: subjective minus objective sleep "
                           "(minutes); +=overestimation.",
        "discordance_zdiff": "z(subjective h) - z(objective h) (signed, scale-free).",
        "discordance_ratio": "subjective/objective sleep (>1 = overestimation).",
        "discordance_logratio": "ln(subjective/objective) (symmetric, centred ~0).",
        "discordance_residual": "residual of pooled OLS subjective~objective sleep.",
        "<v>_z": "Pooled standardization of v (mean 0, SD 1 across athlete-days); the raw standardized series consumed by the latent-centering model.",
        "<v>_between": "Athlete mean of <v>_z (level-2 trait; grand-centred).",
        "<v>_within": "<v>_z minus athlete mean (level-1 within-athlete state).",
        "<trait>_c": "Grand-mean-centred baseline trait (one value per athlete).",
    }


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def run(out_dir: Path, min_tst_min: float = MIN_TST_MIN_DEFAULT,
        misperception: str = "zdiff") -> Dict:
    """End-to-end Stage 3. Returns the feature report dict."""
    processed_dir = out_dir / "processed"
    tables_dir = out_dir / "tables"

    panel = utils.read_table(processed_dir, "panel_microcycle")
    logger.info("Loaded microcycle panel: %s", panel.shape)

    panel = build_objective_sleep(panel, min_tst_min=min_tst_min)
    panel = build_readiness(panel)
    panel = build_discordance(panel, min_tst_min=min_tst_min,
                              method=misperception)
    panel = decompose_within_between(panel, TIME_VARYING_VARS)
    panel = center_traits(panel, TRAIT_VARS)

    utils.save_table(panel, processed_dir / "model_ready.parquet")

    report = feature_report(panel)
    tables_dir.mkdir(parents=True, exist_ok=True)
    with open(tables_dir / "feature_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    with open(tables_dir / "feature_dictionary.json", "w", encoding="utf-8") as fh:
        json.dump(_feature_dictionary(), fh, indent=2, ensure_ascii=False)

    logger.info("Stage 3 complete. Wrote model_ready (%d rows, %d cols).",
                panel.shape[0], panel.shape[1])
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Feature engineering (Stage 3).")
    p.add_argument("--out-dir", type=Path, default=Path("data"),
                   help="Base dir holding processed/ (from Stages 1-2) and tables/.")
    p.add_argument("--min-tst-min", type=float, default=MIN_TST_MIN_DEFAULT,
                   help="Objective-sleep plausibility floor in minutes "
                        f"(default {MIN_TST_MIN_DEFAULT:.0f}; try 180 for sensitivity).")
    p.add_argument("--misperception", default="zdiff",
                   choices=["zdiff", "ratio", "residual"],
                   help="Primary misperception index (default zdiff).")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    report = run(args.out_dir, min_tst_min=args.min_tst_min,
                 misperception=args.misperception)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
