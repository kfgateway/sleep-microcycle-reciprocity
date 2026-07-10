"""
descriptives.py
===============
Stage 0/1.5 (manuscript front matter) of the analysis pipeline.

Produces the reader-facing descriptive layer for the paper:

1. TABLE 1a - Baseline athlete characteristics (n = 21): demographics, body size,
   substance use, sleep medication, and the ASBQ (total + pre-sleep cognitive
   arousal subscale).
2. TABLE 1b - Athlete-day descriptives: central tendency, spread, and missingness
   for every daily variable, on interpretable raw scales (minutes, counts, Likert),
   plus reporting compliance.
3. ICC TABLE - Between-athlete intraclass correlations for the key model variables,
   which justify the multilevel approach (non-trivial clustering) and show where
   variance is predominantly within-person (rich state dynamics).
4. PHASE DESCRIPTIVES - Key variables stratified by competitive-microcycle phase.
5. BLAND-ALTMAN FIGURE - Agreement between self-reported and actigraphy sleep
   duration, validating the sleep-misperception (discordance) construct.

All summaries are computed on the cleaned artifacts from Stages 1-3
(``initial_clean`` and ``model_ready``); nothing is recomputed from raw so the
descriptives are guaranteed consistent with the modelling inputs.

Design notes
------------
- Continuous variables are summarized as mean +/- SD and median [IQR]; the paper
  can use whichever suits each variable's distribution.
- Bland-Altman uses only nights with a valid objective measure (guaranteed because
  ``obj_sleep_min`` is already NaN on artifact/non-wear nights from features.py).
- ICC(1) uses the standard one-way ANOVA estimator with unequal cluster sizes.

Outputs
-------
- outputs/tables/table1a_baseline.csv
- outputs/tables/table1b_daily_descriptives.csv
- outputs/tables/icc_table.csv
- outputs/tables/phase_descriptives.csv
- outputs/tables/compliance.csv
- outputs/figures/fig_bland_altman.png
- outputs/tables/descriptives_report.json

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import utils
from microcycle import PHASE_COARSE_ORDER

logger = utils.get_logger("descriptives")

# --------------------------------------------------------------------------- #
# Variable catalogues (label, unit) for interpretable reporting               #
# --------------------------------------------------------------------------- #

DAILY_CONTINUOUS: Dict[str, Tuple[str, str]] = {
    "total_sleep_time": ("Total sleep time (actigraphy)", "min"),
    "sleep_intervals": ("Sleep fragmentation (no. of intervals)", "count"),
    "sleep_period_mean": ("Movement during sleep (restlessness)", "a.u."),
    "sleepquality": ("Subjective sleep quality", "1-5"),
    "sleepdura_sr": ("Self-reported sleep duration", "h"),
    "readiness": ("Subjective readiness to train", "1-10"),
    "fatigue": ("Fatigue (higher = less fatigued)", "1-5"),
    "soreness": ("Muscle soreness (higher = less sore)", "1-5"),
    "discordance_min": ("Sleep misperception (self-report - actigraphy)", "min"),
    "caffeine_mg": ("Caffeine intake", "mg"),
    "handgrip_kg": ("Handgrip strength", "kg"),
}

BASELINE_CONTINUOUS: Dict[str, Tuple[str, str]] = {
    "age": ("Age", "years"),
    "height_cm": ("Height", "cm"),
    "weight_kg": ("Weight", "kg"),
    "bmi": ("Body mass index", "kg/m^2"),
    "asbq_total": ("ASBQ total score", "18-90"),
    "asbq_presleep_arousal": ("ASBQ pre-sleep cognitive arousal", "1-5"),
}
BASELINE_CATEGORICAL = ["nicotine", "contraceptive", "sleep_medication",
                        "sensor_placement"]

# Variables whose between-athlete ICC is reported (raw scales; ICC is affine-invariant).
ICC_VARS = ["readiness", "total_sleep_time", "sleep_intervals", "sleep_disturbance",
            "fatigue", "soreness", "sleepquality", "discordance", "caffeine_mg"]

# Variables shown stratified by microcycle phase.
PHASE_VARS = ["readiness", "total_sleep_time", "sleep_intervals",
              "discordance_min", "sleepquality"]


# --------------------------------------------------------------------------- #
# Small statistics helpers                                                    #
# --------------------------------------------------------------------------- #

def _continuous_summary(s: pd.Series) -> Dict[str, float]:
    x = pd.to_numeric(s, errors="coerce")
    n = int(x.notna().sum())
    return {
        "n": n,
        "mean": float(x.mean()) if n else float("nan"),
        "sd": float(x.std(ddof=1)) if n > 1 else float("nan"),
        "median": float(x.median()) if n else float("nan"),
        "q1": float(x.quantile(0.25)) if n else float("nan"),
        "q3": float(x.quantile(0.75)) if n else float("nan"),
        "min": float(x.min()) if n else float("nan"),
        "max": float(x.max()) if n else float("nan"),
        "missing_pct": round(float(x.isna().mean()) * 100, 1),
    }


def _fmt_mean_sd(d: Dict[str, float]) -> str:
    return f"{d['mean']:.1f} \u00b1 {d['sd']:.1f}" if d["n"] > 1 else "-"


def _fmt_median_iqr(d: Dict[str, float]) -> str:
    return f"{d['median']:.1f} [{d['q1']:.1f}, {d['q3']:.1f}]" if d["n"] else "-"


# --------------------------------------------------------------------------- #
# Table 1a - baseline                                                         #
# --------------------------------------------------------------------------- #

def table1a_baseline(initial: pd.DataFrame) -> pd.DataFrame:
    df = initial.copy()
    if {"height_cm", "weight_kg"}.issubset(df.columns):
        h_m = pd.to_numeric(df["height_cm"], errors="coerce") / 100.0
        df["bmi"] = pd.to_numeric(df["weight_kg"], errors="coerce") / (h_m ** 2)

    rows: List[Dict] = []
    n_ath = len(df)
    rows.append({"characteristic": "Athletes, n", "summary": str(n_ath)})

    for col, (label, unit) in BASELINE_CONTINUOUS.items():
        if col not in df.columns:
            continue
        d = _continuous_summary(df[col])
        rows.append({
            "characteristic": f"{label} ({unit})",
            "summary": f"{_fmt_mean_sd(d)}  (range {d['min']:.1f}-{d['max']:.1f})"
            if d["n"] else "-",
            "n": d["n"], "mean": round(d["mean"], 2) if d["n"] else None,
            "sd": round(d["sd"], 2) if d["n"] > 1 else None,
        })

    for col in BASELINE_CATEGORICAL:
        if col not in df.columns:
            continue
        vc = df[col].astype("string").fillna("Missing").value_counts()
        label = col.replace("_", " ").capitalize()
        for level, cnt in vc.items():
            rows.append({
                "characteristic": f"{label}: {level}",
                "summary": f"{int(cnt)} ({100 * cnt / n_ath:.0f}%)",
                "n": int(cnt),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Table 1b - daily descriptives + compliance                                  #
# --------------------------------------------------------------------------- #

def table1b_daily(model_ready: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_days = len(model_ready)
    for col, (label, unit) in DAILY_CONTINUOUS.items():
        if col not in model_ready.columns:
            continue
        d = _continuous_summary(model_ready[col])
        rows.append({
            "variable": f"{label} ({unit})",
            "n_observed": d["n"],
            "mean_sd": _fmt_mean_sd(d),
            "median_iqr": _fmt_median_iqr(d),
            "missing_pct": d["missing_pct"],
            "mean": round(d["mean"], 2) if d["n"] else None,
            "sd": round(d["sd"], 2) if d["n"] > 1 else None,
        })
    logger.info("Daily descriptives over %d athlete-days.", n_days)
    return pd.DataFrame(rows)


def compliance(model_ready: pd.DataFrame,
               key_vars=("readiness", "sleepquality", "total_sleep_time")) -> pd.DataFrame:
    """Per-variable reporting rate and per-athlete reporting distribution."""
    rows = []
    for v in key_vars:
        if v not in model_ready.columns:
            continue
        per_ath = (model_ready.groupby("id")[v]
                   .apply(lambda s: s.notna().mean()))
        rows.append({
            "variable": v,
            "overall_reporting_rate": round(float(model_ready[v].notna().mean()), 3),
            "athlete_reporting_rate_median": round(float(per_ath.median()), 3),
            "athlete_reporting_rate_min": round(float(per_ath.min()), 3),
            "athletes_with_any": int((per_ath > 0).sum()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# ICC table                                                                   #
# --------------------------------------------------------------------------- #

def icc_table(model_ready: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in ICC_VARS:
        if v not in model_ready.columns:
            continue
        icc = utils.icc1_oneway(model_ready[v], model_ready["id"])
        interp = ("negligible clustering" if icc < 0.05 else
                  "modest clustering" if icc < 0.25 else
                  "substantial clustering")
        rows.append({
            "variable": v,
            "icc_between_athlete": round(icc, 3),
            "within_person_share": round(1 - icc, 3) if np.isfinite(icc) else None,
            "interpretation": interp,
            "n_obs": int(pd.to_numeric(model_ready[v], errors="coerce").notna().sum()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Phase-stratified descriptives                                               #
# --------------------------------------------------------------------------- #

def phase_descriptives(model_ready: pd.DataFrame) -> pd.DataFrame:
    df = model_ready.copy()
    if not isinstance(df["phase_coarse"].dtype, pd.CategoricalDtype):
        df["phase_coarse"] = pd.Categorical(df["phase_coarse"],
                                            categories=PHASE_COARSE_ORDER, ordered=False)
    rows = []
    for ph in PHASE_COARSE_ORDER:
        sub = df[df["phase_coarse"] == ph]
        row = {"phase": ph, "n_athlete_days": int(len(sub))}
        for v in PHASE_VARS:
            if v not in df.columns:
                continue
            d = _continuous_summary(sub[v])
            row[v] = _fmt_mean_sd(d)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Bland-Altman agreement                                                      #
# --------------------------------------------------------------------------- #

def bland_altman_stats(model_ready: pd.DataFrame) -> Dict[str, float]:
    d = model_ready[["subj_sleep_min", "obj_sleep_min"]].dropna()
    if len(d) < 3:
        return {"n_pairs": int(len(d))}
    subj = d["subj_sleep_min"].to_numpy(float)
    obj = d["obj_sleep_min"].to_numpy(float)
    diff = subj - obj
    mean_pair = (subj + obj) / 2.0
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    corr = float(np.corrcoef(subj, obj)[0, 1])
    return {
        "n_pairs": int(len(d)),
        "bias_min": round(bias, 1),
        "sd_diff_min": round(sd, 1),
        "loa_lower_min": round(bias - 1.96 * sd, 1),
        "loa_upper_min": round(bias + 1.96 * sd, 1),
        "mean_abs_discordance_min": round(float(np.abs(diff).mean()), 1),
        "pearson_r_subj_obj": round(corr, 3),
        "_mean_pair": mean_pair, "_diff": diff, "_bias": bias, "_sd": sd,  # for plot
    }


def make_bland_altman_fig(stats: Dict, path: Path) -> None:
    if "_diff" not in stats:
        logger.warning("Too few paired nights for Bland-Altman; skipping figure.")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.warning("matplotlib unavailable (%s); skipping figure.", exc)
        return

    mean_pair, diff = stats["_mean_pair"], stats["_diff"]
    bias, sd = stats["_bias"], stats["_sd"]
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.scatter(mean_pair / 60.0, diff, s=18, alpha=0.5, color="#1b6ca8",
               edgecolor="none")
    ax.axhline(bias, color="black", lw=1.2, label=f"bias {bias:.0f} min")
    ax.axhline(lo, color="#c8553d", ls="--", lw=1.0,
               label=f"95% LoA [{lo:.0f}, {hi:.0f}] min")
    ax.axhline(hi, color="#c8553d", ls="--", lw=1.0)
    ax.axhline(0.0, color="grey", lw=0.6)
    ax.set_xlabel("Mean of self-reported and actigraphy sleep (h)")
    ax.set_ylabel("Self-report - actigraphy (min)")
    ax.set_title("Agreement between perceived and measured sleep duration")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Bland-Altman figure written to %s", path)


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def run(out_dir: Path) -> Dict:
    processed_dir = out_dir / "processed"
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    initial = utils.read_table(processed_dir, "initial_clean")
    model_ready = utils.read_table(processed_dir, "model_ready")

    t1a = table1a_baseline(initial)
    t1a.to_csv(tables_dir / "table1a_baseline.csv", index=False)

    t1b = table1b_daily(model_ready)
    t1b.to_csv(tables_dir / "table1b_daily_descriptives.csv", index=False)

    comp = compliance(model_ready)
    comp.to_csv(tables_dir / "compliance.csv", index=False)

    icc = icc_table(model_ready)
    icc.to_csv(tables_dir / "icc_table.csv", index=False)

    phase = phase_descriptives(model_ready)
    phase.to_csv(tables_dir / "phase_descriptives.csv", index=False)

    ba = bland_altman_stats(model_ready)
    make_bland_altman_fig(ba, figures_dir / "fig_bland_altman.png")
    ba_public = {k: v for k, v in ba.items() if not k.startswith("_")}

    report = {
        "n_athletes": int(len(initial)),
        "n_athlete_days": int(len(model_ready)),
        "bland_altman": ba_public,
        "icc": icc.set_index("variable")["icc_between_athlete"].to_dict(),
        "compliance": comp.set_index("variable")["overall_reporting_rate"].to_dict(),
    }
    with open(tables_dir / "descriptives_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    logger.info("Stage descriptives complete: Table 1 (%d baseline rows, %d daily "
                "vars), ICCs, phase table, Bland-Altman.", len(t1a), len(t1b))
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Descriptives / Table 1 (front matter).")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    report = run(args.out_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
