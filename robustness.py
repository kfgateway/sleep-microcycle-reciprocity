"""
robustness.py
=============
Stage 6 (sensitivity suite) of the analysis pipeline.

Systematically stress-tests every consequential analytic choice made in Stages
1-5, so that a reviewer's "but what if you had..." questions are pre-answered.
Each analysis is fast, runs in-memory where possible (no clobbering of the main
artifacts), and writes a tidy table; a summary JSON aggregates the headlines.

Analyses
--------
R1. Duplicate-night resolution ........ keep FIRST vs LAST of each duplicate pair.
R2. Objective-sleep validity floor .... min plausible TST = 60 / 120 / 180 min.
R3. Sleep-staging algorithm concordance CK / Oakley / Sadeh / fourier_HMM / LSTM,
                                        re-derived per night from raw actigraphy;
                                        within-person concordance is what matters
                                        for a standardized model (absolute levels
                                        differ, e.g. CK is liberal).
R4. Surveillance-signal robustness .... (a) fair common-complete-case AUC head-to-
                                        head, (b) low-readiness definition
                                        (tercile/median/zcut), (c) leave-one-
                                        athlete-out AUC stability.
R5. Cross-lag stability ............... frequentist MixedLM cross-lags under
                                        phase scheme (none/coarse/fine) x sleep
                                        node (fragmentation/TST/composite).

Design notes
------------
- R1/R2/R4/R5 reuse the already-verified functions from data_prep, features,
  microcycle and surveillance, so the sensitivity analyses use identical logic.
- R3 re-derives nightly metrics independently from the raw per-epoch labels; the
  reported metric is within-person rank concordance (Spearman) plus a one-way ICC,
  because the study's sleep node is within-person standardized.
- Nothing here re-writes processed/ artifacts.

Outputs
-------
- outputs/tables/robust_r1_duplicates.csv
- outputs/tables/robust_r2_tst_floor.csv
- outputs/tables/robust_r3_algorithm_concordance.csv
- outputs/tables/robust_r4_surveillance.csv
- outputs/tables/robust_r5_crosslag_specs.csv
- outputs/tables/robustness_summary.json

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import utils
import data_prep
import features
from microcycle import build_lagged_frame, PHASE_COARSE_ORDER, PHASE_FINE_ORDER
import surveillance as surv

logger = utils.get_logger("robustness")

ALGORITHMS = ["CK", "Oakley", "Sadeh", "fourier_HMM", "LSTM"]


# --------------------------------------------------------------------------- #
# Shared IO / hydration                                                       #
# --------------------------------------------------------------------------- #

def _rehydrate(df: pd.DataFrame) -> pd.DataFrame:
    """Restore phase categoricals and the boolean flag via the shared helper."""
    return utils.rehydrate_dtypes(
        df,
        {"phase_coarse": PHASE_COARSE_ORDER, "phase_fine": PHASE_FINE_ORDER},
        ["is_consecutive_with_prev"])


def _summ(x: pd.Series) -> Dict[str, float]:
    x = pd.to_numeric(x, errors="coerce")
    n = int(x.notna().sum())
    return {"n": n, "mean": round(float(x.mean()), 3) if n else None,
            "sd": round(float(x.std(ddof=1)), 3) if n > 1 else None}


# --------------------------------------------------------------------------- #
# R1. Duplicate-night resolution                                              #
# --------------------------------------------------------------------------- #

def r1_duplicate_resolution(raw_dir: Path) -> pd.DataFrame:
    daily = data_prep.load_daily(raw_dir / "daily_responses.csv")
    rows = []
    for res in ("first", "last"):
        clean, rep = data_prep.deduplicate_nights(daily, resolution=res)
        row = {"resolution": res, "n_rows": len(clean),
               "n_removed": rep["n_duplicate_rows_removed"]}
        for v in ("readiness", "sleepquality", "sleepdura_sr", "total_sleep_time"):
            s = _summ(clean[v])
            row[f"{v}_mean"] = s["mean"]
        rows.append(row)
    out = pd.DataFrame(rows)
    logger.info("R1 duplicate-resolution: readiness means %s",
                out.set_index("resolution")["readiness_mean"].to_dict())
    return out


# --------------------------------------------------------------------------- #
# R2. Objective-sleep validity floor                                          #
# --------------------------------------------------------------------------- #

def r2_tst_floor(processed_dir: Path, floors=(60.0, 120.0, 180.0)) -> pd.DataFrame:
    panel = _rehydrate(utils.read_table(processed_dir, "panel_microcycle"))
    rows = []
    for floor in floors:
        p = features.build_objective_sleep(panel, min_tst_min=floor)
        p = features.build_discordance(p, min_tst_min=floor)
        subj = pd.to_numeric(p["sleepdura_sr"], errors="coerce")
        obj = pd.to_numeric(p["obj_sleep_min"], errors="coerce") / 60.0
        pair = pd.DataFrame({"s": subj, "o": obj}).dropna()
        r = float(pair["s"].corr(pair["o"])) if len(pair) > 2 else float("nan")
        rows.append({
            "min_tst_min": floor,
            "n_valid_nights": int(p["objective_sleep_valid"].sum()),
            "sleep_disturbance_sd": _summ(p["sleep_disturbance"])["sd"],
            "discordance_n": int(p["discordance"].notna().sum()),
            "discordance_min_mean": _summ(p["discordance_min"])["mean"],
            "subj_obj_pearson_r": round(r, 3),
        })
    out = pd.DataFrame(rows)
    logger.info("R2 TST-floor: valid nights %s",
                out.set_index("min_tst_min")["n_valid_nights"].to_dict())
    return out


# --------------------------------------------------------------------------- #
# R3. Sleep-staging algorithm concordance                                     #
# --------------------------------------------------------------------------- #

def _sleep_runs(is_sleep: np.ndarray) -> List[Tuple[int, int]]:
    """Inclusive (start, end) index pairs of maximal sleep runs."""
    d = np.diff(np.r_[0, is_sleep.astype(int), 0])
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _main_sleep_metrics(is_sleep: np.ndarray, epoch_min: float = 0.5,
                        brief_wake_min: float = 5.0,
                        split_wake_min: float = 60.0) -> Dict[str, float]:
    """Consolidated main-sleep-period metrics from a per-epoch sleep mask.

    Brief awakenings (< ``brief_wake_min``) do not split a sleep episode; the main
    nocturnal period is the block of episodes with the most sleep, bounded by wake
    gaps >= ``split_wake_min`` (so daytime naps are excluded). Returns TST (min),
    the number of consolidated sleep intervals, and the longest interval (min).

    NOTE: a transparent approximation of REST's proprietary sleep metrics, not a
    reproduction (their exact definition is unpublished); used only to assess
    *construct* concordance across algorithms and to identify the likely source
    algorithm.
    """
    runs = _sleep_runs(is_sleep)
    if not runs:
        return {"tst": 0.0, "intervals": 0, "longest": 0.0}
    bg, sg = brief_wake_min / epoch_min, split_wake_min / epoch_min
    episodes = [list(runs[0])]
    for a, b in runs[1:]:
        if a - episodes[-1][1] - 1 < bg:
            episodes[-1][1] = b
        else:
            episodes.append([a, b])
    blocks = [[episodes[0]]]
    for ep in episodes[1:]:
        if ep[0] - blocks[-1][-1][1] - 1 >= sg:
            blocks.append([ep])
        else:
            blocks[-1].append(ep)
    sleep_in = lambda blk: sum(int(is_sleep[a:b + 1].sum()) for a, b in blk)
    main = max(blocks, key=sleep_in)
    return {"tst": float(sleep_in(main)) * epoch_min,
            "intervals": len(main),
            "longest": float(max(b - a + 1 for a, b in main)) * epoch_min}


def _night_index(acti: pd.DataFrame) -> np.ndarray:
    """Noon-anchored night index from the sequential epoch times."""
    sec = pd.to_timedelta(acti["time"]).dt.total_seconds().to_numpy()
    cross = (sec[:-1] < 12 * 3600) & (sec[1:] >= 12 * 3600)
    return np.concatenate([[0], np.cumsum(cross)])


def _nightly_metrics(acti: pd.DataFrame, athlete_id: str) -> pd.DataFrame:
    """Per-night consolidated TST and fragmentation per algorithm (main sleep period)."""
    acti = acti.assign(_night=_night_index(acti))
    recs = []
    for nid, g in acti.groupby("_night"):
        rec = {"id": athlete_id, "night": int(nid)}
        for alg in ALGORITHMS:
            m = _main_sleep_metrics(g[alg].to_numpy(dtype=object) == "s")
            rec[f"tst_{alg}"] = m["tst"]
            rec[f"frag_{alg}"] = m["intervals"]
        recs.append(rec)
    return pd.DataFrame(recs)


def _all_nightly_metrics(raw_dir: Path) -> pd.DataFrame:
    import glob
    files = sorted(glob.glob(str(raw_dir / "actigraphy" / "*.csv")))
    return pd.concat(
        [_nightly_metrics(pd.read_csv(fp, usecols=["time"] + ALGORITHMS), Path(fp).stem)
         for fp in files],
        ignore_index=True)


def r3_algorithm_concordance(raw_dir: Path) -> pd.DataFrame:
    """Cross-algorithm concordance of re-derived nightly sleep metrics.

    Absolute levels differ (e.g. CK is liberal), so the reported metric is the
    within-person rank concordance (mean pairwise Spearman) plus a one-way ICC,
    which is what matters for a within-person standardized model.
    """
    nights = _all_nightly_metrics(raw_dir)

    def within_person_z(col: str) -> pd.Series:
        g = nights.groupby("id")[col]
        return (nights[col] - g.transform("mean")) / g.transform("std")

    rows = []
    for metric in ("tst", "frag"):
        abs_mean = {a: round(float(nights[f"{metric}_{a}"].mean()), 1) for a in ALGORITHMS}
        z = pd.DataFrame({a: within_person_z(f"{metric}_{a}") for a in ALGORITHMS}).dropna()
        sp = z.corr(method="spearman").to_numpy()
        mean_offdiag = float(sp[np.triu_indices(len(ALGORITHMS), 1)].mean())
        icc = _icc_across_raters(z.to_numpy())
        rows.append({
            "metric": metric,
            "abs_mean_by_algorithm": json.dumps(abs_mean),
            "within_person_mean_spearman": round(mean_offdiag, 3),
            "within_person_icc_agreement": round(icc, 3),
            "n_nights": int(len(z)),
        })
    out = pd.DataFrame(rows)
    logger.info("R3 concordance (within-person Spearman): %s",
                out.set_index("metric")["within_person_mean_spearman"].to_dict())
    return out


def r3_identify_source_algorithm(raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """Identify the staging algorithm most likely behind REST's daily metrics by
    matching re-derived per-night TST to the provided ``total_sleep_time`` (the
    REST descriptor does not state which algorithm produced the daily columns)."""
    nights = _all_nightly_metrics(raw_dir)
    panel = utils.read_table(processed_dir, "panel_microcycle")[
        ["id", "day_index", "total_sleep_time"]]
    m = nights.merge(panel, left_on=["id", "night"], right_on=["id", "day_index"],
                     how="inner").dropna(subset=["total_sleep_time"])
    rows = []
    for alg in ALGORITHMS:
        r = float(np.corrcoef(m[f"tst_{alg}"], m["total_sleep_time"])[0, 1])
        mad = float(np.mean(np.abs(m[f"tst_{alg}"] - m["total_sleep_time"])))
        rows.append({"algorithm": alg, "pearson_r_vs_daily_tst": round(r, 3),
                     "mad_min": round(mad, 1), "n_nights": int(len(m))})
    out = pd.DataFrame(rows).sort_values("mad_min").reset_index(drop=True)
    out["likely_source"] = [i == 0 for i in range(len(out))]
    logger.info("R3 likely source algorithm (lowest MAD): %s (r=%.3f, MAD=%.1f).",
                out.iloc[0]["algorithm"], out.iloc[0]["pearson_r_vs_daily_tst"],
                out.iloc[0]["mad_min"])
    return out


def _icc_across_raters(mat: np.ndarray) -> float:
    """ICC(2,1)-style agreement across columns (algorithms) for the same nights."""
    n, k = mat.shape
    if n < 2 or k < 2:
        return float("nan")
    grand = mat.mean()
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_tot = np.sum((mat - grand) ** 2)
    ss_err = ss_tot - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    return float((ms_rows - ms_err) / denom) if denom else float("nan")


# --------------------------------------------------------------------------- #
# R4. Surveillance-signal robustness                                          #
# --------------------------------------------------------------------------- #

def r4_surveillance(processed_dir: Path, seed: int = 20260531) -> pd.DataFrame:
    model_ready = utils.read_table(processed_dir, "model_ready")
    cfg = surv.SurveillanceConfig(seed=seed, n_boot=1000)
    frame = surv.compute_signals(
        surv.personalized_low_readiness(surv.build_surveillance_frame(model_ready), cfg))
    signals = ["risk_sleep", "risk_discord", "risk_combined", "risk_ar"]
    rows = []

    # (a) Fair common-complete-case comparison (all signals + outcome present).
    common = frame.dropna(subset=signals + ["y_low"])
    for s in signals:
        a = surv._auc(common["y_low"].to_numpy(), common[s].to_numpy())
        rows.append({"analysis": "common_complete_case", "signal": s,
                     "n_obs": int(len(common)), "auc": round(a, 3)})

    # (b) Low-readiness definition sensitivity (discordance signal).
    for method in ("tercile", "median", "zcut"):
        c2 = surv.SurveillanceConfig(seed=seed, n_boot=1000, low_readiness_method=method)
        fr2 = surv.compute_signals(
            surv.personalized_low_readiness(surv.build_surveillance_frame(model_ready), c2))
        res = surv.cluster_bootstrap_auc(fr2, "risk_discord", "y_low", "id",
                                         c2.n_boot, seed)
        rows.append({"analysis": f"low_readiness={method}", "signal": "risk_discord",
                     "n_obs": res["n_obs"], "auc": round(res["auc"], 3),
                     "ci_low": round(res["ci_low"], 3), "ci_high": round(res["ci_high"], 3)})

    # (c) Leave-one-athlete-out stability of the discordance-signal AUC.
    sub = frame.dropna(subset=["risk_discord", "y_low"])
    ids = sub["id"].unique()
    loao = []
    for held in ids:
        d = sub[sub["id"] != held]
        a = surv._auc(d["y_low"].to_numpy(), d["risk_discord"].to_numpy())
        if not np.isnan(a):
            loao.append(a)
    rows.append({"analysis": "loao_discordance", "signal": "risk_discord",
                 "n_obs": int(len(sub)),
                 "auc": round(float(np.mean(loao)), 3),
                 "ci_low": round(float(np.min(loao)), 3),
                 "ci_high": round(float(np.max(loao)), 3)})
    out = pd.DataFrame(rows)
    logger.info("R4 surveillance: common-case discordance AUC=%.3f",
                out[(out.analysis == "common_complete_case") &
                    (out.signal == "risk_discord")]["auc"].iloc[0])
    return out


# --------------------------------------------------------------------------- #
# R5. Cross-lag stability across specifications                               #
# --------------------------------------------------------------------------- #

def _fit_crosslag(frame: pd.DataFrame, outcome: str, ar: str, cross: str,
                  phase_scheme: str) -> Dict:
    """One MixedLM equation; return the base cross-lag estimate/SE."""
    import statsmodels.formula.api as smf
    cols = [outcome, ar, cross, "id"]
    if phase_scheme != "none":
        cols.append("phase")
    d = frame.dropna(subset=[c for c in cols if c != "phase"]).copy()
    if phase_scheme == "none":
        formula = f"{outcome} ~ {ar} + {cross}"
    else:
        d = d.dropna(subset=["phase"])
        formula = f"{outcome} ~ {ar} + {cross}*C(phase, Treatment('TRAIN'))"
    for re_formula in (f"~{cross}", None):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = smf.mixedlm(formula, d, groups="id",
                                  re_formula=re_formula).fit(method="lbfgs", disp=False)
            return {"estimate": float(res.params.get(cross, np.nan)),
                    "se": float(res.bse.get(cross, np.nan)),
                    "n_obs": int(len(d)), "re_spec": re_formula or "~1"}
        except Exception:  # pragma: no cover
            continue
    return {"estimate": np.nan, "se": np.nan, "n_obs": int(len(d)), "re_spec": "failed"}


def r5_crosslag_specs(processed_dir: Path) -> pd.DataFrame:
    model_ready = _rehydrate(utils.read_table(processed_dir, "model_ready"))
    sleep_nodes = {
        "fragmentation": "sleep_disturbance_within",       # primary
        "tst": "sleep_disturbance_tst_within",             # sensitivity
        "composite": "sleep_disturbance_composite_within", # sensitivity
    }
    rows = []
    for node_label, node in sleep_nodes.items():
        if node not in model_ready.columns:
            continue
        for scheme in ("none", "coarse", "fine"):
            phase_col = ("phase_coarse" if scheme in ("none", "coarse")
                         else "phase_fine")
            lag = build_lagged_frame(
                model_ready, variables=[node, "readiness_within"],
                phase_col=phase_col, phase_attribution="origin",
                require_consecutive=True)
            # RD -> SD (readiness predicts next-day sleep disturbance)
            rd_sd = _fit_crosslag(lag, node, f"{node}_lag1",
                                  "readiness_within_lag1", scheme)
            # SD -> RD (sleep disturbance predicts next-day readiness)
            sd_rd = _fit_crosslag(lag, "readiness_within", "readiness_within_lag1",
                                  f"{node}_lag1", scheme)
            rows.append({"sleep_node": node_label, "phase_scheme": scheme,
                         "cross_lag": "RD_to_SD", **rd_sd})
            rows.append({"sleep_node": node_label, "phase_scheme": scheme,
                         "cross_lag": "SD_to_RD", **sd_rd})
    out = pd.DataFrame(rows)
    logger.info("R5 cross-lag specs: %d fits.", len(out))
    return out


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def r6_centering_sensitivity(out_dir: Path, seed: int, chains: int = 2,
                             warmup: int = 500, draws: int = 500) -> pd.DataFrame:
    """Observed vs latent centring: AR and base cross-lag estimates (DSEM de-biasing).

    Runs a reduced MCMC for each centring via the model's lower-level functions (no
    files are written/clobbered). Heavier than the other checks, so it is gated by
    the ``centering_sensitivity`` flag. Same priors for both, isolating the centring.
    """
    import model_mlvar as mm
    processed = out_dir / "processed"
    model_ready = utils.read_table(processed, "model_ready")
    params = ["aSD_ar", "aRD_ar", "aSD_cl", "aRD_cl"]
    labels = {"aSD_ar": "AR sleep", "aRD_ar": "AR readiness",
              "aSD_cl": "RD->SD base", "aRD_cl": "SD->RD base"}
    cols = {}
    for centering in ("observed", "latent"):
        cfg = mm.MCMCConfig(seed=seed, chains=chains, warmup=warmup, draws=draws,
                            centering=centering, crosslag_prior_sd=1.0)
        frame, dummies = mm.build_model_frame(model_ready, centering=centering)
        idata, _, _ = mm.fit_bayesian(frame, dummies, cfg)
        t2 = mm.table2_fixed_effects(idata, centering).set_index("parameter")["mean"]
        cols[centering] = {p: round(float(t2[p]), 3) for p in params}
    rows = [{"parameter": p, "meaning": labels[p],
             "observed": cols["observed"][p], "latent": cols["latent"][p],
             "abs_change": round(abs(cols["latent"][p] - cols["observed"][p]), 3)}
            for p in params]
    out = pd.DataFrame(rows)
    logger.info("R6 centring sensitivity: max |AR change| = %.3f",
                float(out[out.parameter.str.contains("ar")]["abs_change"].max()))
    return out


def run(out_dir: Path, raw_dir: Path, seed: int = 20260531,
        identify_source_algorithm: bool = True,
        centering_sensitivity: bool = False) -> Dict:
    processed_dir = out_dir / "processed"
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    r1 = r1_duplicate_resolution(raw_dir)
    r1.to_csv(tables_dir / "robust_r1_duplicates.csv", index=False)

    r2 = r2_tst_floor(processed_dir)
    r2.to_csv(tables_dir / "robust_r2_tst_floor.csv", index=False)

    r3 = r3_algorithm_concordance(raw_dir)
    r3.to_csv(tables_dir / "robust_r3_algorithm_concordance.csv", index=False)

    r3src = None
    if identify_source_algorithm:
        r3src = r3_identify_source_algorithm(raw_dir, processed_dir)
        r3src.to_csv(tables_dir / "robust_r3_source_algorithm.csv", index=False)

    r4 = r4_surveillance(processed_dir, seed=seed)
    r4.to_csv(tables_dir / "robust_r4_surveillance.csv", index=False)

    r5 = r5_crosslag_specs(processed_dir)
    r5.to_csv(tables_dir / "robust_r5_crosslag_specs.csv", index=False)

    r6 = None
    if centering_sensitivity:
        r6 = r6_centering_sensitivity(out_dir, seed)
        r6.to_csv(tables_dir / "robust_r6_centering.csv", index=False)

    summary = {
        "R1_duplicate_resolution_readiness_mean_stable": bool(
            np.isclose(r1["readiness_mean"].iloc[0], r1["readiness_mean"].iloc[1],
                       atol=0.05)),
        "R2_valid_nights_by_floor": r2.set_index("min_tst_min")["n_valid_nights"].to_dict(),
        "R2_subj_obj_r_by_floor": r2.set_index("min_tst_min")["subj_obj_pearson_r"].to_dict(),
        "R3_within_person_concordance": r3.set_index("metric")
        ["within_person_mean_spearman"].to_dict(),
        "R4_discordance_common_case_auc": float(
            r4[(r4.analysis == "common_complete_case") &
               (r4.signal == "risk_discord")]["auc"].iloc[0]),
        "R4_discordance_loao_auc_range": [
            float(r4[r4.analysis == "loao_discordance"]["ci_low"].iloc[0]),
            float(r4[r4.analysis == "loao_discordance"]["ci_high"].iloc[0])],
        "R5_crosslag_sign_stable": _crosslag_sign_stability(r5),
        "R3_likely_source_algorithm": (str(r3src[r3src.likely_source].iloc[0]["algorithm"])
                                       if r3src is not None else None),
        "R6_centering_sensitivity": (r6.to_dict(orient="records")
                                     if r6 is not None else None),
    }
    with open(tables_dir / "robustness_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)
    logger.info("Stage 6 complete. Robustness summary written.")
    return summary


def _crosslag_sign_stability(r5: pd.DataFrame) -> Dict[str, bool]:
    """Sign stability of each cross-lag ACROSS PHASE SCHEMES, within each sleep
    operationalization. (Comparing signs across different operationalizations is
    not meaningful, since e.g. fragmentation and reversed-TST are distinct
    constructs.)"""
    out = {}
    for node in r5["sleep_node"].unique():
        for cl in ("RD_to_SD", "SD_to_RD"):
            est = r5[(r5.sleep_node == node) & (r5.cross_lag == cl)]["estimate"].dropna()
            out[f"{node}:{cl}"] = bool(len(est) and
                                       ((est > 0).all() or (est < 0).all()))
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sensitivity / robustness suite (Stage 6).")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--raw-dir", type=Path, required=True,
                   help="Directory with daily_responses.csv and actigraphy/.")
    p.add_argument("--seed", type=int, default=20260531)
    p.add_argument("--no-identify-source", action="store_true",
                   help="skip matching algorithms to the daily TST (R3 source ID).")
    p.add_argument("--centering-sensitivity", action="store_true",
                   help="run R6: observed-vs-latent centring comparison (heavier).")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    summary = run(args.out_dir, args.raw_dir, seed=args.seed,
                  identify_source_algorithm=not args.no_identify_source,
                  centering_sensitivity=args.centering_sensitivity)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
