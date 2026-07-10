"""
model_mlvar.py
==============
Stage 4 (scientific core) of the analysis pipeline.

Fits a Bayesian multilevel first-order vector-autoregression (multilevel VAR(1),
a discrete-time DSEM) to the within-person day-to-day dynamics of objective sleep
disturbance and subjective readiness across the competitive microcycle, and tests
whether the *direction* of their coupling depends on microcycle phase.

Why this model
--------------
With N = 21 athletes and ~16 day-to-day transitions each, a classic RI-CLPM
(occasions-as-variables SEM) is not estimable. The correct tool for N-person x
T-day intensive longitudinal data is a multilevel VAR(1): two coupled regressions
with autoregressive and *cross-lagged* paths, estimated on within-person-centred
series so that day-level state dynamics are not contaminated by stable between-
athlete traits (Hamaker et al., 2015; Bringmann et al., 2013; Curran & Bauer 2011).

The two equations (per athlete j, transition day t, origin-phase p):

  SDw_t = (aSD0 + u0_j) + aSD_ar * SDw_{t-1}
        + (aSD_cl + dSD_p + uS_j) * RDw_{t-1}     # readiness -> sleep disturbance
        + gammaSD_p + aSD_caf * CAFw_{t-1} + eSD

  RDw_t = (aRD0 + v0_j) + aRD_ar * RDw_{t-1}
        + (aRD_cl + dRD_p + vS_j) * SDw_{t-1}     # sleep disturbance -> readiness
        + gammaRD_p + aRD_caf * CAFw_{t-1} + eRD

* Reciprocity = the two cross-lags {RD->SD, SD->RD}.
* Phase-dependence = the phase x cross-lag interactions {dSD_p, dRD_p} (coarse
  scheme, TRAIN as reference).
* Directional-dominance reversal (the headline) = the per-phase contrast
  (SD->RD effect) - (RD->SD effect); a sign flip across phases is the finding.
* Random intercepts (u0_j, v0_j) and random cross-lag slopes (uS_j, vS_j) form a
  4-dim MVN (LKJ prior); the random slopes quantify individual coupling
  heterogeneity used later as the surveillance signal.
* Residuals are bivariate normal (LKJ 2x2) to absorb contemporaneous coupling.

Estimation: NumPyro / JAX NUTS (GPU-capable, no system-compiler dependency).
Centering: ``latent`` (recommended) estimates each athlete's mean as a
parameter and centres the lagged predictors on it, removing the small-T
attenuation bias of ``observed``-mean centring (Asparouhov, Hamaker & Muthen,
2018); ``observed`` reproduces the pre-registered baseline. Cross-lags use an
informative Normal(0, crosslag_prior_sd) prior; optional Curran & Bauer (2011)
contextual (between-person) effects are available under latent centring.
Cross-check: two-equation statsmodels MixedLM (fast, frequentist) for robustness.

Honest power note
-----------------
POST (n=11 athlete-days) and CONGESTED (n=15) are sparse; their phase x cross-lag
terms are weakly identified and reported with wide credible intervals. Per-phase
transition counts are saved so the manuscript can be explicit. This analysis is
proof-of-concept / hypothesis-generating, not a deployable clinical rule.

Outputs
-------
- outputs/models/mlvar_posterior.nc         : full posterior (ArviZ NetCDF)
- outputs/tables/table2_fixed_effects.csv    : fixed-effect posterior summaries + R-hat/ESS
- outputs/tables/phase_crosslag_effects.csv  : per-phase cross-lags + reversal contrast (HDI)
- outputs/tables/mlvar_frequentist_check.csv : statsmodels MixedLM cross-check
- outputs/figures/fig2_phase_crosslags.png   : phase-stratified cross-lag figure (Fig 2)
- outputs/tables/mlvar_run_report.json       : N, per-phase counts, divergences, settings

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

import utils
from microcycle import build_lagged_frame, PHASE_COARSE_ORDER, PHASE_FINE_ORDER

logger = utils.get_logger("model_mlvar")

# --------------------------------------------------------------------------- #
# Variable / phase configuration                                             #
# --------------------------------------------------------------------------- #

SLEEP_NODE = "sleep_disturbance_within"    # primary objective node (fragmentation)
READY_NODE = "readiness_within"            # primary outcome
COVARIATE = "caffeine_mg_within"           # time-varying control (lagged)
PHASE_COL_DEFAULT = "phase_coarse"
PHASE_REF = "TRAIN"
# Non-reference coarse phase levels, in fixed column order for the design matrix.
PHASE_DUMMIES_COARSE = [p for p in PHASE_COARSE_ORDER if p != PHASE_REF]  # PRE,MATCH,POST,CONGESTED


@dataclass
class MCMCConfig:
    seed: int = 20260531
    chains: int = 4
    warmup: int = 1000
    draws: int = 1000
    target_accept: float = 0.95
    max_tree_depth: int = 12
    enable_x64: bool = True
    centering: str = "observed"        # {"observed","latent"}; latent = DSEM de-biased
    crosslag_prior_sd: float = 1.0     # informative cross-lag prior scale (Hrozanova ~0.3)
    include_contextual: bool = False   # Curran & Bauer between-person cross effects (latent)
    rhat_max: float = 1.01             # Vehtari et al. 2021 convergence thresholds
    ess_min: float = 400.0


# --------------------------------------------------------------------------- #
# Data hydration and design assembly                                          #
# --------------------------------------------------------------------------- #

def _node_columns(centering: str) -> Tuple[str, str, str]:
    """(sleep_node, ready_node, covariate) column names for the chosen centering.

    observed -> pre-centered within-person columns (predictors already centred).
    latent   -> raw pooled-standardized (_z) node columns (centred inside the model
                on estimated athlete means); caffeine stays observed-within (complete).
    """
    if centering == "latent":
        return "sleep_disturbance_z", "readiness_z", COVARIATE
    return SLEEP_NODE, READY_NODE, COVARIATE


def build_model_frame(
    model_ready: pd.DataFrame, phase_col: str = PHASE_COL_DEFAULT,
    centering: str = "observed",
) -> Tuple[pd.DataFrame, List[str]]:
    """Assemble the complete-case lag-1 design frame for the joint VAR.

    Returns the frame and the ordered list of non-reference phase levels used. The
    node columns depend on ``centering`` (observed -> _within; latent -> _z); both
    yield the same rows because _within is missing exactly where _z is.
    """
    df = utils.rehydrate_dtypes(
        model_ready,
        {"phase_coarse": PHASE_COARSE_ORDER, "phase_fine": PHASE_FINE_ORDER},
        ["is_consecutive_with_prev"])
    phase_order = [p for p in (PHASE_COARSE_ORDER if phase_col == "phase_coarse"
                               else PHASE_FINE_ORDER)]
    dummies = [p for p in phase_order if p != PHASE_REF]

    sleep_node, ready_node, covariate = _node_columns(centering)
    lag = build_lagged_frame(
        df,
        variables=[sleep_node, ready_node, covariate],
        phase_col=phase_col,
        phase_attribution="origin",
        require_consecutive=True,
    )
    needed = [sleep_node, f"{sleep_node}_lag1",
              ready_node, f"{ready_node}_lag1",
              f"{covariate}_lag1", "phase"]
    n_all = len(lag)
    frame = lag.dropna(subset=needed).reset_index(drop=True)
    logger.info("Joint complete-case frame (%s): %d of %d transitions retained.",
                centering, len(frame), n_all)
    return frame, dummies


def _design_arrays(frame: pd.DataFrame, dummies: List[str],
                   sleep_node: str, ready_node: str, covariate: str) -> Dict:
    """Numpy arrays for NumPyro: outcomes, lagged predictors, phase dummies, ids."""
    SDlag = frame[f"{sleep_node}_lag1"].to_numpy(float)
    RDlag = frame[f"{ready_node}_lag1"].to_numpy(float)
    CAFlag = frame[f"{covariate}_lag1"].to_numpy(float)
    ySD = frame[sleep_node].to_numpy(float)
    yRD = frame[ready_node].to_numpy(float)
    Y = np.stack([ySD, yRD], axis=-1)

    phase = frame["phase"].astype(str).to_numpy()
    Xphase = np.stack([(phase == d).astype(float) for d in dummies], axis=-1)

    ids = pd.Categorical(frame["id"])
    aidx = ids.codes.astype(int)
    return dict(SDlag=SDlag, RDlag=RDlag, CAFlag=CAFlag, Y=Y, Xphase=Xphase,
                aidx=aidx, n_ath=len(ids.categories), dummies=dummies,
                athletes=list(ids.categories))


# --------------------------------------------------------------------------- #
# NumPyro model                                                               #
# --------------------------------------------------------------------------- #

def _model_observed(SDlag, RDlag, CAFlag, Xphase, aidx, n_ath, Y=None):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    P = Xphase.shape[1]

    # ---- Fixed effects: sleep-disturbance equation ----
    aSD0 = numpyro.sample("aSD0", dist.Normal(0.0, 1.0))
    aSD_ar = numpyro.sample("aSD_ar", dist.Normal(0.0, 1.0))
    aSD_cl = numpyro.sample("aSD_cl", dist.Normal(0.0, 1.0))      # RD->SD base (TRAIN)
    aSD_caf = numpyro.sample("aSD_caf", dist.Normal(0.0, 1.0))
    gammaSD = numpyro.sample("gammaSD", dist.Normal(0.0, 1.0).expand([P]))
    dSD = numpyro.sample("dSD", dist.Normal(0.0, 1.0).expand([P]))  # phase x (RD->SD)

    # ---- Fixed effects: readiness equation ----
    aRD0 = numpyro.sample("aRD0", dist.Normal(0.0, 1.0))
    aRD_ar = numpyro.sample("aRD_ar", dist.Normal(0.0, 1.0))
    aRD_cl = numpyro.sample("aRD_cl", dist.Normal(0.0, 1.0))      # SD->RD base (TRAIN)
    aRD_caf = numpyro.sample("aRD_caf", dist.Normal(0.0, 1.0))
    gammaRD = numpyro.sample("gammaRD", dist.Normal(0.0, 1.0).expand([P]))
    dRD = numpyro.sample("dRD", dist.Normal(0.0, 1.0).expand([P]))  # phase x (SD->RD) [headline]

    # ---- Random effects: [intSD, intRD, slope RD->SD, slope SD->RD], non-centred ----
    tau = numpyro.sample("tau_u", dist.HalfNormal(1.0).expand([4]))
    L_u = numpyro.sample("L_u", dist.LKJCholesky(4, concentration=2.0))
    z_u = numpyro.sample("z_u", dist.Normal(0.0, 1.0).expand([n_ath, 4]))
    scale_tril_u = tau[:, None] * L_u                 # diag(tau) @ L
    u = z_u @ scale_tril_u.T                          # (n_ath, 4)

    # ---- Linear predictors ----
    clSD = aSD_cl + Xphase @ dSD + u[aidx, 2]         # RD->SD, per row
    muSD = (aSD0 + u[aidx, 0] + aSD_ar * SDlag + clSD * RDlag
            + Xphase @ gammaSD + aSD_caf * CAFlag)

    clRD = aRD_cl + Xphase @ dRD + u[aidx, 3]         # SD->RD, per row
    muRD = (aRD0 + u[aidx, 1] + aRD_ar * RDlag + clRD * SDlag
            + Xphase @ gammaRD + aRD_caf * CAFlag)

    mu = jnp.stack([muSD, muRD], axis=-1)             # (N, 2)

    # ---- Bivariate residual ----
    sigma = numpyro.sample("sigma_r", dist.HalfNormal(1.0).expand([2]))
    L_r = numpyro.sample("L_r", dist.LKJCholesky(2, concentration=2.0))
    scale_tril_r = sigma[:, None] * L_r
    numpyro.sample("Y", dist.MultivariateNormal(mu, scale_tril=scale_tril_r), obs=Y)


def _model_latent(SDlag, RDlag, CAFlag, Xphase, aidx, n_ath, Y=None,
                  prior_sd=1.0, include_contextual=False):
    """DSEM latent-centering bivariate VAR(1).

    Lagged predictors are centred on *estimated* athlete means (muSD_j, muRD_j),
    which removes the small-T attenuation (Nickell's) bias that observed-mean
    centring incurs (Asparouhov, Hamaker & Muthen, 2018). Cross-lags use an
    informative Normal(0, prior_sd) prior (Hrozanova et al., 2020 magnitudes).
    Optional Curran & Bauer (2011) contextual effects let each athlete's readiness
    (sleep) level predict the other's level. Parameter names for the cross-lags and
    random effects match _model_observed so downstream code is unchanged.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    P = Xphase.shape[1]
    ps = prior_sd

    # Grand means of the latent athlete means.
    muSD0 = numpyro.sample("muSD0", dist.Normal(0.0, 1.0))
    muRD0 = numpyro.sample("muRD0", dist.Normal(0.0, 1.0))
    # Autoregressive (own-lag) effects: standard prior (may approach 1).
    aSD_ar = numpyro.sample("aSD_ar", dist.Normal(0.0, 1.0))
    aRD_ar = numpyro.sample("aRD_ar", dist.Normal(0.0, 1.0))
    # Cross-lag base effects and phase interactions: informative prior.
    aSD_cl = numpyro.sample("aSD_cl", dist.Normal(0.0, ps))      # RD->SD base (TRAIN)
    aRD_cl = numpyro.sample("aRD_cl", dist.Normal(0.0, ps))      # SD->RD base (TRAIN)
    dSD = numpyro.sample("dSD", dist.Normal(0.0, ps).expand([P]))  # phase x (RD->SD)
    dRD = numpyro.sample("dRD", dist.Normal(0.0, ps).expand([P]))  # phase x (SD->RD)
    # Phase main effects on level: standard prior.
    gammaSD = numpyro.sample("gammaSD", dist.Normal(0.0, 1.0).expand([P]))
    gammaRD = numpyro.sample("gammaRD", dist.Normal(0.0, 1.0).expand([P]))
    # Covariate (caffeine): informative prior.
    aSD_caf = numpyro.sample("aSD_caf", dist.Normal(0.0, ps))
    aRD_caf = numpyro.sample("aRD_caf", dist.Normal(0.0, ps))

    if include_contextual:
        cSD_ctx = numpyro.sample("cSD_ctx", dist.Normal(0.0, ps))  # muRD_j -> SD level
        cRD_ctx = numpyro.sample("cRD_ctx", dist.Normal(0.0, ps))  # muSD_j -> RD level

    # Random effects: [muSD_j offset, muRD_j offset, slope RD->SD, slope SD->RD].
    tau = numpyro.sample("tau_u", dist.HalfNormal(1.0).expand([4]))
    L_u = numpyro.sample("L_u", dist.LKJCholesky(4, concentration=2.0))
    z_u = numpyro.sample("z_u", dist.Normal(0.0, 1.0).expand([n_ath, 4]))
    u = z_u @ (tau[:, None] * L_u).T                  # (n_ath, 4)

    muSD_j = muSD0 + u[:, 0]                           # latent athlete means
    muRD_j = muRD0 + u[:, 1]
    clSD_j = aSD_cl + u[:, 2]                          # RD->SD per athlete
    clRD_j = aRD_cl + u[:, 3]                          # SD->RD per athlete

    mSD = muSD_j[aidx]                                 # per-row latent means
    mRD = muRD_j[aidx]
    SDlag_c = SDlag - mSD                              # LATENT centring
    RDlag_c = RDlag - mRD

    clSD = clSD_j[aidx] + Xphase @ dSD                 # RD->SD, per row
    muSD = (mSD + aSD_ar * SDlag_c + clSD * RDlag_c
            + Xphase @ gammaSD + aSD_caf * CAFlag)
    if include_contextual:
        muSD = muSD + cSD_ctx * mRD

    clRD = clRD_j[aidx] + Xphase @ dRD                 # SD->RD, per row
    muRD = (mRD + aRD_ar * RDlag_c + clRD * SDlag_c
            + Xphase @ gammaRD + aRD_caf * CAFlag)
    if include_contextual:
        muRD = muRD + cRD_ctx * mSD

    mu = jnp.stack([muSD, muRD], axis=-1)

    sigma = numpyro.sample("sigma_r", dist.HalfNormal(1.0).expand([2]))
    L_r = numpyro.sample("L_r", dist.LKJCholesky(2, concentration=2.0))
    scale_tril_r = sigma[:, None] * L_r
    numpyro.sample("Y", dist.MultivariateNormal(mu, scale_tril=scale_tril_r), obs=Y)


def fit_bayesian(frame: pd.DataFrame, dummies: List[str], cfg: MCMCConfig):
    """Run NUTS for the configured centering; return (idata, design, diagnostics)."""
    import jax
    if cfg.enable_x64:
        jax.config.update("jax_enable_x64", True)
    import numpyro
    from numpyro.infer import MCMC, NUTS
    import arviz as az

    numpyro.set_host_device_count(cfg.chains)
    sleep_node, ready_node, covariate = _node_columns(cfg.centering)
    d = _design_arrays(frame, dummies, sleep_node, ready_node, covariate)

    if cfg.centering == "latent":
        model_fn = _model_latent
        extra = {"prior_sd": cfg.crosslag_prior_sd,
                 "include_contextual": cfg.include_contextual}
    else:
        model_fn = _model_observed
        extra = {}

    kernel = NUTS(model_fn, target_accept_prob=cfg.target_accept,
                  max_tree_depth=cfg.max_tree_depth)
    mcmc = MCMC(kernel, num_warmup=cfg.warmup, num_samples=cfg.draws,
                num_chains=cfg.chains, chain_method="sequential",
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(cfg.seed),
             SDlag=d["SDlag"], RDlag=d["RDlag"], CAFlag=d["CAFlag"],
             Xphase=d["Xphase"], aidx=d["aidx"], n_ath=d["n_ath"], Y=d["Y"],
             **extra)

    idata = az.from_numpyro(mcmc)
    n_div = None
    if "diverging" in idata.sample_stats:
        n_div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    diagnostics = {"n_transitions": int(len(frame)),
                   "n_athletes": int(d["n_ath"]),
                   "centering": cfg.centering,
                   "divergences": n_div}
    return idata, d, diagnostics


# --------------------------------------------------------------------------- #
# Post-estimation: phase cross-lags and the directional-reversal contrast     #
# --------------------------------------------------------------------------- #

def _post(idata, name: str) -> np.ndarray:
    """Flattened posterior draws for a scalar/vector parameter."""
    arr = idata.posterior[name].to_numpy()  # (chain, draw, ...)
    return arr.reshape((-1,) + arr.shape[2:])


def phase_crosslag_effects(idata, dummies: List[str], prob: float = 0.94) -> pd.DataFrame:
    """Per-phase cross-lag effects for both directions plus the reversal contrast.

    SD->RD effect in phase p = aRD_cl + dRD[p]   (dRD[TRAIN]=0)
    RD->SD effect in phase p = aSD_cl + dSD[p]
    reversal_p = (SD->RD)_p - (RD->SD)_p
    """
    aRD_cl = _post(idata, "aRD_cl")           # (S,)
    aSD_cl = _post(idata, "aSD_cl")
    dRD = _post(idata, "dRD")                 # (S, P)
    dSD = _post(idata, "dSD")

    phases = [PHASE_REF] + list(dummies)
    rows = []
    for k, ph in enumerate(phases):
        add_rd = 0.0 if ph == PHASE_REF else dRD[:, k - 1]
        add_sd = 0.0 if ph == PHASE_REF else dSD[:, k - 1]
        sd_to_rd = aRD_cl + add_rd            # sleep disturbance -> readiness
        rd_to_sd = aSD_cl + add_sd            # readiness -> sleep disturbance
        reversal = sd_to_rd - rd_to_sd
        for label, draws in (("SD_to_RD", sd_to_rd),
                             ("RD_to_SD", rd_to_sd),
                             ("reversal(SDtoRD - RDtoSD)", reversal)):
            lo, hi = utils.hdi(draws, prob)
            rows.append({
                "phase": ph, "effect": label,
                "posterior_mean": float(np.mean(draws)),
                "hdi_low": lo, "hdi_high": hi,
                "p_direction": float(np.mean(np.asarray(draws) > 0)),
            })
    return pd.DataFrame(rows)


def table2_fixed_effects(idata, centering: str = "observed") -> pd.DataFrame:
    """Fixed-effect posterior summaries with R-hat, bulk-ESS and tail-ESS (Table 2)."""
    import arviz as az
    shared = ["aSD_ar", "aSD_cl", "aSD_caf", "gammaSD", "dSD",
              "aRD_ar", "aRD_cl", "aRD_caf", "gammaRD", "dRD", "tau_u", "sigma_r"]
    if centering == "latent":
        var_names = ["muSD0", "muRD0"] + shared
        for c in ("cSD_ctx", "cRD_ctx"):
            if c in idata.posterior:
                var_names.append(c)
    else:
        var_names = ["aSD0", "aRD0"] + shared
    try:
        summ = az.summary(idata, var_names=var_names, ci_prob=0.94,
                          ci_kind="hdi", round_to="auto")       # ArviZ >= 1.x
    except TypeError:
        summ = az.summary(idata, var_names=var_names, hdi_prob=0.94)  # legacy
    summ = summ.reset_index().rename(columns={"index": "parameter"})
    ren = {}
    for c in summ.columns:
        cl = str(c).lower().replace("-", "_")
        if cl in ("r_hat", "rhat"):
            ren[c] = "r_hat"
        elif cl in ("ess_bulk", "essbulk"):
            ren[c] = "ess_bulk"
        elif cl in ("ess_tail", "esstail"):
            ren[c] = "ess_tail"
    return summ.rename(columns=ren)


# --------------------------------------------------------------------------- #
# Frequentist cross-check (statsmodels MixedLM)                               #
# --------------------------------------------------------------------------- #

def fit_frequentist(frame: pd.DataFrame) -> pd.DataFrame:
    """Two-equation MixedLM cross-check with random intercept + random cross-slope.

    Uses equation-wise complete cases. Falls back to random-intercept-only if the
    random-slope model fails to converge. Never raises; returns a tidy table.
    """
    import statsmodels.formula.api as smf
    import warnings

    work = frame.rename(columns={
        SLEEP_NODE: "SDt", f"{SLEEP_NODE}_lag1": "SDlag",
        READY_NODE: "RDt", f"{READY_NODE}_lag1": "RDlag",
        f"{COVARIATE}_lag1": "CAFlag",
    }).copy()
    work["phase"] = pd.Categorical(work["phase"], categories=PHASE_COARSE_ORDER)

    def _one(outcome: str, ar: str, cross: str) -> pd.DataFrame:
        cols = [outcome, ar, cross, "CAFlag", "phase", "id"]
        d = work.dropna(subset=cols).copy()
        formula = (f"{outcome} ~ {ar} + {cross}*C(phase, Treatment('{PHASE_REF}')) "
                   f"+ CAFlag")
        for re_formula in (f"~{cross}", None):  # try random slope, then intercept-only
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    md = smf.mixedlm(formula, d, groups="id", re_formula=re_formula)
                    res = md.fit(method="lbfgs", maxiter=400, disp=False)
                out = pd.DataFrame({
                    "equation": outcome, "term": res.params.index,
                    "estimate": res.params.values,
                    "se": res.bse.reindex(res.params.index).values,
                })
                out["re_spec"] = re_formula or "~1"
                out["n_obs"] = len(d)
                return out
            except Exception as exc:  # pragma: no cover
                logger.warning("MixedLM(%s, re=%s) failed: %s", outcome, re_formula, exc)
        return pd.DataFrame()

    sd = _one("SDt", "SDlag", "RDlag")   # readiness -> sleep disturbance
    rd = _one("RDt", "RDlag", "SDlag")   # sleep disturbance -> readiness
    return pd.concat([sd, rd], ignore_index=True)


# --------------------------------------------------------------------------- #
# Figure 2                                                                    #
# --------------------------------------------------------------------------- #

def make_figure2(phase_effects: pd.DataFrame, path: Path, dummies: List[str]) -> None:
    """Phase-stratified cross-lag figure: SD->RD and RD->SD across phases."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.warning("matplotlib unavailable (%s); skipping Figure 2.", exc)
        return

    phases = [PHASE_REF] + list(dummies)
    x = np.arange(len(phases))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for eff, dx, color in (("SD_to_RD", -0.10, "#1b6ca8"),
                           ("RD_to_SD", +0.10, "#c8553d")):
        sub = (phase_effects[phase_effects["effect"] == eff]
               .set_index("phase").reindex(phases))
        ax.errorbar(x + dx, sub["posterior_mean"],
                    yerr=[sub["posterior_mean"] - sub["hdi_low"],
                          sub["hdi_high"] - sub["posterior_mean"]],
                    fmt="o", capsize=3, color=color,
                    label=("Sleep disturbance \u2192 readiness" if eff == "SD_to_RD"
                           else "Readiness \u2192 sleep disturbance"))
    ax.axhline(0.0, color="grey", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(phases)
    ax.set_ylabel("Cross-lag coefficient (94% HDI)")
    ax.set_xlabel("Competitive-microcycle phase (origin night)")
    ax.set_title("Phase-dependent reciprocal coupling of sleep and readiness")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("Figure 2 written to %s", path)


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def _save_posterior(idata, design: Dict, models_dir: Path) -> None:
    """Always save a portable .npz of all posterior draws (used by surveillance.py);
    additionally try NetCDF for the full InferenceData (best-effort)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    post = idata.posterior
    arrs = {}
    for v in post.data_vars:
        a = np.asarray(post[v])                       # (chain, draw, ...)
        arrs[v] = a.reshape((-1,) + a.shape[2:])      # (chain*draw, ...)
    np.savez_compressed(
        models_dir / "mlvar_draws.npz",
        athletes=np.array(design["athletes"], dtype=object),
        dummies=np.array(design["dummies"], dtype=object),
        **arrs,
    )
    logger.info("Posterior draws saved to mlvar_draws.npz (%d params).", len(arrs))
    try:
        idata.to_netcdf(models_dir / "mlvar_posterior.nc")
    except Exception as exc:  # pragma: no cover
        logger.warning("NetCDF save skipped (%s); .npz draws are the portable copy.",
                       exc)


def run(out_dir: Path, cfg: MCMCConfig, phase_col: str = PHASE_COL_DEFAULT) -> Dict:
    processed_dir = out_dir / "processed"
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    models_dir = out_dir / "models"
    for d in (tables_dir, figures_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    p_mr = utils.find_table(processed_dir, "model_ready")
    if p_mr is None:
        raise FileNotFoundError(f"model_ready.(parquet|csv) not found in {processed_dir}")
    model_ready = utils.load_table(p_mr)
    frame, dummies = build_model_frame(model_ready, phase_col=phase_col,
                                       centering=cfg.centering)

    # Per-phase transition counts (honesty about identifiability).
    phase_counts = frame["phase"].astype(str).value_counts().to_dict()
    logger.info("Per-phase transition counts: %s", phase_counts)

    idata, design, diag = fit_bayesian(frame, dummies, cfg)

    # Save posterior (portable .npz always; NetCDF best-effort).
    _save_posterior(idata, design, models_dir)

    tbl2 = table2_fixed_effects(idata, cfg.centering)
    tbl2.to_csv(tables_dir / "table2_fixed_effects.csv", index=False)

    ph_eff = phase_crosslag_effects(idata, dummies)
    ph_eff.to_csv(tables_dir / "phase_crosslag_effects.csv", index=False)

    make_figure2(ph_eff, figures_dir / "fig2_phase_crosslags.png", dummies)

    if cfg.centering == "observed":
        freq = fit_frequentist(frame)
    else:  # keep the frequentist reference on observed within-person columns
        freq_frame, _ = build_model_frame(model_ready, phase_col=phase_col,
                                          centering="observed")
        freq = fit_frequentist(freq_frame)
    freq.to_csv(tables_dir / "mlvar_frequentist_check.csv", index=False)

    # Convergence (Vehtari et al. 2021: R-hat < rhat_max, bulk/tail-ESS > ess_min).
    max_rhat = float(np.nanmax(tbl2["r_hat"])) if "r_hat" in tbl2.columns else None
    min_ess = float(np.nanmin(tbl2["ess_bulk"])) if "ess_bulk" in tbl2.columns else None
    min_ess_tail = float(np.nanmin(tbl2["ess_tail"])) if "ess_tail" in tbl2.columns else None
    converged = bool(max_rhat is not None and max_rhat <= cfg.rhat_max
                     and min_ess is not None and min_ess >= cfg.ess_min)

    report = {
        "centering": cfg.centering,
        "phase_scheme": phase_col,
        "phase_levels": [PHASE_REF] + list(dummies),
        "per_phase_transition_counts": phase_counts,
        "n_transitions_used": int(len(frame)),
        "n_athletes": int(design["n_ath"]),
        "divergences": diag["divergences"],
        "max_rhat_fixed": max_rhat,
        "min_ess_bulk_fixed": min_ess,
        "min_ess_tail_fixed": min_ess_tail,
        "converged": converged,
        "convergence_thresholds": {"rhat_max": cfg.rhat_max, "ess_min": cfg.ess_min},
        "mcmc": asdict(cfg),
        "reversal_by_phase": ph_eff[ph_eff["effect"].str.startswith("reversal")]
        [["phase", "posterior_mean", "hdi_low", "hdi_high", "p_direction"]]
        .to_dict(orient="records"),
    }
    with open(tables_dir / "mlvar_run_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    logger.info("Stage 4 complete. N=%d transitions, max R-hat=%.3f.",
                len(frame), max_rhat if max_rhat else float("nan"))
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multilevel VAR(1) (Stage 4, core).")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--phase-col", default=PHASE_COL_DEFAULT,
                   choices=["phase_coarse", "phase_fine"],
                   help="Primary uses coarse; fine is the supplementary analysis.")
    p.add_argument("--chains", type=int, default=MCMCConfig.chains)
    p.add_argument("--warmup", type=int, default=MCMCConfig.warmup)
    p.add_argument("--draws", type=int, default=MCMCConfig.draws)
    p.add_argument("--seed", type=int, default=MCMCConfig.seed)
    p.add_argument("--target-accept", type=float, default=MCMCConfig.target_accept)
    p.add_argument("--centering", default=MCMCConfig.centering,
                   choices=["observed", "latent"],
                   help="latent = DSEM de-biased (recommended primary); "
                        "observed = current baseline / sensitivity.")
    p.add_argument("--crosslag-prior-sd", type=float,
                   default=MCMCConfig.crosslag_prior_sd,
                   help="SD of the informative cross-lag prior (e.g. 0.3).")
    p.add_argument("--include-contextual", action="store_true",
                   help="add Curran & Bauer between-person cross effects (latent).")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    utils.configure_logging(level=args.log_level)
    cfg = MCMCConfig(seed=args.seed, chains=args.chains, warmup=args.warmup,
                     draws=args.draws, target_accept=args.target_accept,
                     centering=args.centering,
                     crosslag_prior_sd=args.crosslag_prior_sd,
                     include_contextual=args.include_contextual)
    report = run(args.out_dir, cfg, phase_col=args.phase_col)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
