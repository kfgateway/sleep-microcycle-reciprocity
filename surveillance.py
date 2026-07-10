"""
surveillance.py
===============
Stage 5 (translational pillar) of the analysis pipeline.

Turns the multilevel-VAR results into the study's monitoring contribution and
asks, honestly, whether a *sleep-based* signal carries prospective early-warning
value for next-day subjective readiness in elite female footballers. It has two
parts, deliberately kept separate to avoid circularity:

A. INDIVIDUAL COUPLING HETEROGENEITY (descriptive; from the posterior)
   Reconstructs each athlete's sleep-disturbance -> readiness random slope from
   ``mlvar_draws.npz`` (posterior mean + HDI) and ranks athletes. This identifies
   *whose* readiness is most sensitive to their own sleep disturbance -- the
   people a practitioner would monitor most closely. Random effects are used here
   only to describe heterogeneity (their proper purpose), never to predict the
   same outcomes they were fit on.

B. PROSPECTIVE EARLY-WARNING EVALUATION (leakage-free)
   Predicts a personalized next-day low-readiness flag from signals available
   strictly *before* the day in question:
     - sleep signal      : within-person sleep disturbance on the prior night (t-1)
     - discordance signal: magnitude of sleep misperception on the prior night
     - readiness-AR (benchmark): the athlete's own prior-day readiness
     - combined          : mean of standardized sleep + discordance signals
   Discrimination is summarized by the area under the ROC curve (AUC), with 95%
   confidence intervals from a *by-athlete cluster bootstrap* (within-athlete
   dependence is respected), plus sensitivity at a fixed specificity. The benchmark
   answers the key question: does sleep add anything beyond yesterday's readiness?

Honesty / scope
---------------
- Signals are lagged, so the evaluation is genuinely prospective (no same-morning
  circularity). Outcome thresholds use each athlete's study-period distribution
  (disclosed simplification; a deployed system would use a rolling baseline).
- With 17-21 athletes over 17 days this is proof-of-concept, not a validated tool;
  AUCs are reported with wide CIs and interpreted cautiously.

Outputs
-------
- outputs/tables/athlete_coupling.csv        : per-athlete SD->RD slope (mean, HDI)
- outputs/tables/surveillance_signal_auc.csv : AUC + cluster-bootstrap CI per signal
- outputs/tables/surveillance_operating_point.csv : sensitivity @ target specificity
- outputs/figures/fig4_surveillance.png      : coupling caterpillar + AUC-by-signal
- outputs/tables/surveillance_report.json    : settings, base rates, headline numbers

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import utils
from microcycle import build_lagged_frame, PHASE_COARSE_ORDER, PHASE_FINE_ORDER

logger = utils.get_logger("surveillance")

# Names must match features.py / model_mlvar.py.
SLEEP_WITHIN = "sleep_disturbance_within"
READY_WITHIN = "readiness_within"
READY_RAW = "readiness"
DISCORD = "discordance"


@dataclass
class SurveillanceConfig:
    seed: int = 20260531
    n_boot: int = 2000
    low_readiness_method: str = "tercile"   # {"tercile","median","zcut"}
    low_readiness_q: float = 1.0 / 3.0      # bottom tercile (method="tercile")
    zcut: float = -0.5                      # used if method="zcut" (readiness_within)
    target_specificity: float = 0.80
    hdi_prob: float = 0.94


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #

def _auc(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney); tolerant of ties and NaNs.

    Score is oriented so that HIGHER => higher predicted risk of low readiness.
    Returns NaN if either class is absent.
    """
    y = np.asarray(y, float)
    s = np.asarray(score, float)
    keep = ~(np.isnan(y) | np.isnan(s))
    y, s = y[keep], s[keep]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
# A. Individual coupling heterogeneity (from posterior draws)                 #
# --------------------------------------------------------------------------- #

def reconstruct_athlete_coupling(
    npz_path: Path, prob: float = 0.94
) -> pd.DataFrame:
    """Per-athlete sleep-disturbance -> readiness slope: aRD_cl + u_j[3].

    Rebuilds the random effects from the non-centred draws:
        u = z_u @ (diag(tau) L)^T,  slope_j = aRD_cl + u[:, j, 3]
    Returns a table sorted by posterior-mean coupling.
    """
    z = np.load(npz_path, allow_pickle=True)
    z_u = z["z_u"]                       # (S, n_ath, 4)
    tau = z["tau_u"]                     # (S, 4)
    L = z["L_u"]                         # (S, 4, 4)
    aRD_cl = z["aRD_cl"]                 # (S,)
    athletes = list(z["athletes"])
    scale = tau[:, :, None] * L                                    # diag(tau) L
    u = np.einsum("sad,sdb->sab", z_u, np.transpose(scale, (0, 2, 1)))  # (S,n_ath,4)
    slope = aRD_cl[:, None] + u[:, :, 3]                           # (S, n_ath)

    rows = []
    for j, aid in enumerate(athletes):
        draws = slope[:, j]
        lo, hi = utils.hdi(draws, prob)
        rows.append({"id": aid,
                     "coupling_sd_to_rd_mean": float(np.mean(draws)),
                     "hdi_low": lo, "hdi_high": hi,
                     "p_negative": float(np.mean(draws < 0))})
    out = pd.DataFrame(rows).sort_values("coupling_sd_to_rd_mean").reset_index(drop=True)
    logger.info("Reconstructed SD->RD coupling for %d athletes (pop. mean=%.3f).",
                len(out), float(out["coupling_sd_to_rd_mean"].mean()))
    return out


# --------------------------------------------------------------------------- #
# B. Prospective early-warning evaluation                                     #
# --------------------------------------------------------------------------- #

def build_surveillance_frame(model_ready: pd.DataFrame) -> pd.DataFrame:
    """Lagged frame with next-day raw readiness (outcome) and prior-night signals."""
    df = utils.rehydrate_dtypes(
        model_ready,
        {"phase_coarse": PHASE_COARSE_ORDER, "phase_fine": PHASE_FINE_ORDER},
        ["is_consecutive_with_prev"])
    lag = build_lagged_frame(
        df,
        variables=[READY_RAW, SLEEP_WITHIN, DISCORD, READY_WITHIN],
        phase_col="phase_coarse",
        phase_attribution="origin",
        require_consecutive=True,
    )
    return lag


def personalized_low_readiness(
    frame: pd.DataFrame, cfg: SurveillanceConfig
) -> pd.DataFrame:
    """Add ``y_low`` (1 = personalized low-readiness day).

    Readiness is discrete (1-10) with heavy ties, so a raw percentile cut swallows
    whole tied clumps. The default ``tercile`` method therefore uses the
    *rank-based* percentile within each athlete (average ranks), targeting the
    lowest ~third of that athlete's days. Athletes with no readiness variation are
    excluded (a within-person "low" is undefined for them) and their exclusion is
    logged.
    """
    df = frame.copy()
    r = df[READY_RAW].astype(float)
    g = df.groupby("id")

    if cfg.low_readiness_method == "median":
        thr = g[READY_RAW].transform("median")
        flag = (r <= thr)
        obs_mask = r.notna()
    elif cfg.low_readiness_method == "zcut":
        wc = df[READY_WITHIN].astype(float)
        flag = (wc <= cfg.zcut)
        obs_mask = wc.notna()
    else:  # rank-based bottom tercile (default)
        pct = g[READY_RAW].transform(
            lambda s: s.rank(method="average", pct=True))
        flag = (pct <= cfg.low_readiness_q)
        obs_mask = r.notna()

    y = flag.astype(float).where(obs_mask)

    # Exclude athletes whose readiness never varies (outcome undefined).
    n_distinct = g[READY_RAW].transform("nunique")
    degenerate = (n_distinct < 2)
    n_deg = int(df.loc[degenerate, "id"].nunique())
    if n_deg:
        logger.info("Excluding %d athlete(s) with no readiness variation.", n_deg)
    y = y.where(~degenerate)

    df["y_low"] = y
    base = float(np.nanmean(df["y_low"]))
    logger.info("Personalized low-readiness base rate: %.3f (method=%s, n=%d days).",
                base, cfg.low_readiness_method, int(df["y_low"].notna().sum()))
    return df


def compute_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Oriented prior-night risk signals (higher => more risk of low readiness)."""
    df = frame.copy()
    df["risk_sleep"] = df[f"{SLEEP_WITHIN}_lag1"].astype(float)          # more disturbed
    df["risk_discord"] = df[f"{DISCORD}_lag1"].astype(float).abs()       # misperception load
    df["risk_ar"] = -df[f"{READY_WITHIN}_lag1"].astype(float)           # lower prior readiness
    stacked = np.column_stack([utils.zscore(df["risk_sleep"].to_numpy()),
                               utils.zscore(df["risk_discord"].to_numpy())])
    with np.errstate(invalid="ignore", divide="ignore"):
        total = np.nansum(stacked, axis=1)
        count = np.sum(~np.isnan(stacked), axis=1)
        combined = np.where(count > 0, total / count, np.nan)
    df["risk_combined"] = combined
    return df


def cluster_bootstrap_auc(
    df: pd.DataFrame, score_col: str, y_col: str, id_col: str,
    n_boot: int, seed: int
) -> Dict[str, float]:
    """Point AUC plus 95% CI from a by-athlete cluster bootstrap."""
    sub = df.dropna(subset=[score_col, y_col])
    point = _auc(sub[y_col].to_numpy(), sub[score_col].to_numpy())
    ids = sub[id_col].unique()
    groups = {i: sub[sub[id_col] == i] for i in ids}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        dd = pd.concat([groups[i] for i in pick], ignore_index=True)
        a = _auc(dd[y_col].to_numpy(), dd[score_col].to_numpy())
        if not np.isnan(a):
            boot.append(a)
    lo, hi = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) \
        if boot else (float("nan"), float("nan"))
    return {"auc": point, "ci_low": lo, "ci_high": hi,
            "n_obs": int(len(sub)), "n_pos": int(sub[y_col].sum())}


def evaluate_signals(
    frame: pd.DataFrame, signals: List[str], cfg: SurveillanceConfig
) -> pd.DataFrame:
    rows = []
    for s in signals:
        res = cluster_bootstrap_auc(frame, s, "y_low", "id", cfg.n_boot, cfg.seed)
        res["signal"] = s
        rows.append(res)
    out = pd.DataFrame(rows)[["signal", "n_obs", "n_pos", "auc", "ci_low", "ci_high"]]
    return out.sort_values("auc", ascending=False).reset_index(drop=True)


def evaluate_signals_common(
    frame: pd.DataFrame, signals: List[str], cfg: SurveillanceConfig
) -> pd.DataFrame:
    """Fair head-to-head: every signal evaluated on the SAME rows (all signals and
    the outcome present), so AUC differences are not confounded by differing
    per-signal missingness. Cluster-bootstrap CIs as in :func:`evaluate_signals`.
    """
    common = frame.dropna(subset=list(signals) + ["y_low"])
    rows = []
    for sig in signals:
        res = cluster_bootstrap_auc(common, sig, "y_low", "id", cfg.n_boot, cfg.seed)
        res["signal"] = sig
        rows.append(res)
    out = pd.DataFrame(rows)[["signal", "n_obs", "n_pos", "auc", "ci_low", "ci_high"]]
    return out.sort_values("auc", ascending=False).reset_index(drop=True)


def sensitivity_at_specificity(
    frame: pd.DataFrame, score_col: str, spec: float
) -> Dict[str, float]:
    sub = frame.dropna(subset=[score_col, "y_low"])
    s = sub[score_col].to_numpy(float)
    y = sub["y_low"].to_numpy(float)
    neg = s[y == 0]
    if neg.size == 0 or (y == 1).sum() == 0:
        return {"threshold": float("nan"), "sensitivity": float("nan"),
                "achieved_specificity": float("nan")}
    thr = float(np.quantile(neg, spec))          # ~spec fraction of negatives below thr
    pred = s >= thr
    sens = float(pred[y == 1].mean())
    achieved_spec = float((~pred[y == 0]).mean())
    return {"threshold": thr, "sensitivity": sens,
            "achieved_specificity": achieved_spec}


# --------------------------------------------------------------------------- #
# Figure 4                                                                    #
# --------------------------------------------------------------------------- #

def make_figure4(coupling: pd.DataFrame, auc_tbl: pd.DataFrame, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.warning("matplotlib unavailable (%s); skipping Figure 4.", exc)
        return

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.6),
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: per-athlete SD->RD coupling caterpillar.
    y = np.arange(len(coupling))
    axA.errorbar(coupling["coupling_sd_to_rd_mean"], y,
                 xerr=[coupling["coupling_sd_to_rd_mean"] - coupling["hdi_low"],
                       coupling["hdi_high"] - coupling["coupling_sd_to_rd_mean"]],
                 fmt="o", capsize=2, color="#1b6ca8", markersize=4)
    axA.axvline(float(coupling["coupling_sd_to_rd_mean"].mean()),
                color="grey", ls="--", lw=0.8, label="population mean")
    axA.axvline(0.0, color="black", lw=0.6)
    axA.set_yticks(y)
    axA.set_yticklabels([a[:8] for a in coupling["id"]], fontsize=7)
    axA.set_xlabel("Sleep disturbance \u2192 readiness coupling (94% HDI)")
    axA.set_title("A. Individual coupling heterogeneity")
    axA.legend(frameon=False, fontsize=8)

    # Panel B: AUC by signal with cluster-bootstrap CI.
    order = auc_tbl.iloc[::-1].reset_index(drop=True)
    yb = np.arange(len(order))
    axB.errorbar(order["auc"], yb,
                 xerr=[order["auc"] - order["ci_low"],
                       order["ci_high"] - order["auc"]],
                 fmt="o", capsize=3, color="#c8553d")
    axB.axvline(0.5, color="grey", ls="--", lw=0.8, label="chance (0.5)")
    axB.set_yticks(yb)
    axB.set_yticklabels(order["signal"], fontsize=8)
    axB.set_xlabel("AUC for next-day low readiness (95% CI)")
    axB.set_title("B. Prospective early-warning discrimination")
    axB.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Figure 4 written to %s", path)


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def run(out_dir: Path, cfg: SurveillanceConfig) -> Dict:
    processed_dir = out_dir / "processed"
    models_dir = out_dir / "models"
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    for d in (tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    # A. Coupling heterogeneity from posterior.
    npz = models_dir / "mlvar_draws.npz"
    coupling = None
    if npz.exists():
        coupling = reconstruct_athlete_coupling(npz, prob=cfg.hdi_prob)
        coupling.to_csv(tables_dir / "athlete_coupling.csv", index=False)
    else:
        logger.warning("mlvar_draws.npz not found; run model_mlvar.py first. "
                       "Skipping coupling panel.")

    # B. Prospective evaluation.
    model_ready = utils.read_table(processed_dir, "model_ready")
    frame = build_surveillance_frame(model_ready)
    frame = personalized_low_readiness(frame, cfg)
    frame = compute_signals(frame)

    signals = ["risk_sleep", "risk_discord", "risk_combined", "risk_ar"]
    auc_tbl = evaluate_signals(frame, signals, cfg)
    auc_tbl.to_csv(tables_dir / "surveillance_signal_auc.csv", index=False)

    # Fair head-to-head on the common complete-case sample (all signals present).
    auc_common = evaluate_signals_common(frame, signals, cfg)
    auc_common.to_csv(tables_dir / "surveillance_signal_auc_common.csv", index=False)

    # Operating point for the best non-benchmark sleep-based signal.
    sleep_based = auc_tbl[auc_tbl["signal"] != "risk_ar"]
    best_signal = sleep_based.iloc[0]["signal"] if len(sleep_based) else "risk_sleep"
    op = sensitivity_at_specificity(frame, best_signal, cfg.target_specificity)
    op_row = {"signal": best_signal, "target_specificity": cfg.target_specificity, **op}
    pd.DataFrame([op_row]).to_csv(
        tables_dir / "surveillance_operating_point.csv", index=False)

    if coupling is not None:
        make_figure4(coupling, auc_tbl, figures_dir / "fig4_surveillance.png")

    report = {
        "n_athlete_days_evaluated": int(frame["y_low"].notna().sum()),
        "n_athletes_evaluated": int(frame.loc[frame["y_low"].notna(), "id"].nunique()),
        "n_athletes_total_in_panel": int(frame["id"].nunique()),
        "low_readiness_base_rate": float(np.nanmean(frame["y_low"])),
        "config": asdict(cfg),
        "signal_auc": auc_tbl.to_dict(orient="records"),
        "signal_auc_common_case": auc_common.to_dict(orient="records"),
        "n_common_case": int(auc_common["n_obs"].iloc[0]) if len(auc_common) else 0,
        "best_sleep_based_signal": best_signal,
        "operating_point": op_row,
        "coupling_available": coupling is not None,
        "coupling_population_mean": (float(coupling["coupling_sd_to_rd_mean"].mean())
                                     if coupling is not None else None),
    }
    with open(tables_dir / "surveillance_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    logger.info("Stage 5 complete. Best sleep-based AUC=%.3f (%s).",
                float(sleep_based.iloc[0]["auc"]) if len(sleep_based) else float("nan"),
                best_signal)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sleep-based early-warning (Stage 5).")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--n-boot", type=int, default=SurveillanceConfig.n_boot)
    p.add_argument("--low-method", default=SurveillanceConfig.low_readiness_method,
                   choices=["tercile", "median", "zcut"])
    p.add_argument("--target-specificity", type=float,
                   default=SurveillanceConfig.target_specificity)
    p.add_argument("--seed", type=int, default=SurveillanceConfig.seed)
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    cfg = SurveillanceConfig(seed=args.seed, n_boot=args.n_boot,
                             low_readiness_method=args.low_method,
                             target_specificity=args.target_specificity)
    report = run(args.out_dir, cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
