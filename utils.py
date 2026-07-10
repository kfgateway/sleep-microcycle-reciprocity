"""
utils.py
========
Shared infrastructure for the analysis pipeline.

Centralizes the cross-cutting concerns the orchestrator (pipeline.py) needs, plus
the canonical implementations of the small numeric helpers used across stages:

- Configuration loading (YAML/JSON) with deep-merge over sane defaults.
- Logging configuration (console + optional rotating logfile).
- Global seeding for reproducibility (Python, NumPy; JAX is seeded per-run).
- Environment capture (interpreter, platform, package versions, git commit) for a
  reproducibility manifest that can accompany the paper's data-availability
  statement.
- Portable table IO (Parquet with transparent CSV fallback) and a find-then-load
  convenience (``read_table``).
- Canonical numeric helpers: ``zscore``, ``icc1_oneway``, ``hdi``,
  ``rehydrate_dtypes``.
- Bayesian convergence summary (``convergence_summary``) using the
  Vehtari et al. (2021) rank-normalized R-hat / bulk-ESS / tail-ESS thresholds.

Design note
-----------
This module is the single canonical home for the shared helpers. The Stage 1-6
modules import them from here; the implementations are pure and independently
testable. Domain-specific single-consumer helpers deliberately live in their own
stage (e.g. actigraphy non-wear in robustness.py, misperception indices in
features.py) to keep this module domain-agnostic infrastructure.

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import copy
import json
import logging
import logging.handlers
import os
import platform
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "get_logger", "configure_logging", "DEFAULT_CONFIG", "load_config",
    "set_global_seeds", "capture_environment", "write_manifest",
    "find_table", "load_table", "save_table", "read_table",
    "zscore", "icc1_oneway", "hdi", "rehydrate_dtypes", "convergence_summary",
]

logger = logging.getLogger("utils")


# --------------------------------------------------------------------------- #
# Logging                                                                     #
# --------------------------------------------------------------------------- #

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def configure_logging(level: str = "INFO",
                      logfile: Optional[Path] = None) -> None:
    """Configure the root logger for console and (optionally) a logfile."""
    lvl = getattr(logging, str(level).upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(lvl)
    # Clear pre-existing handlers so repeated calls don't duplicate lines.
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter(_LOG_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    if logfile is not None:
        logfile = Path(logfile)
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            logfile, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #

# Defaults always reflect CURRENT pipeline behaviour. Forward-looking keys for
# the paper-driven upgrades are present but set to current-behaviour values; each
# is flipped in the step that implements it, so the run manifest never claims an
# upgrade that is not yet wired in.
DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 20260531,
    "paths": {"raw_dir": "data/raw/REST", "out_dir": "data"},
    "run": {
        "stages": ["data_prep", "microcycle", "features", "descriptives",
                   "model_mlvar", "surveillance", "robustness"],
        "log_level": "INFO",
        "logfile": "data/pipeline.log",
        "fail_fast": True,
    },
    "data_prep": {"duplicate_resolution": "first"},
    "microcycle": {"phase_reference": "TRAIN", "strict_chronology": True},
    "features": {
        "min_tst_min": 120.0,
        "misperception": "zdiff",        # -> {"zdiff","ratio","residual"} (features step)
    },
    "model_mlvar": {
        "phase_col": "phase_coarse", "chains": 4, "warmup": 1000,
        "draws": 1000, "target_accept": 0.95, "max_tree_depth": 12,
        "enable_x64": True,
        "centering": "latent",            # PRIMARY (DSEM latent means; "observed" kept for R6)
        "crosslag_prior_sd": 0.3,         # informative prior on standardized cross-lags (Hrozanova)
        "include_contextual": True,       # Curran & Bauer contextual (between-athlete) effects
        "rhat_max": 1.01,                 # Vehtari et al. 2021 (reporting only)
        "ess_min": 400,
    },
    "surveillance": {"n_boot": 2000, "low_readiness_method": "tercile",
                     "low_readiness_q": 1.0 / 3.0, "zcut": -0.5,
                     "target_specificity": 0.80},
    "robustness": {
        "enabled": True,
        "identify_source_algorithm": True,   # R3: which algorithm produced daily total_sleep_time
        "nonwear_max_frac": None,            # optional non-wear valid-night filter
        "centering_sensitivity": False,      # R6: observed-vs-latent side-by-side (heavier; opt-in)
    },
}


def _deep_merge(base: Mapping, override: Mapping) -> Dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = dict(base)
    for k, v in (override or {}).items():
        if k in out and isinstance(out[k], Mapping) and isinstance(v, Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[Path]) -> Dict[str, Any]:
    """Load a YAML or JSON config and deep-merge it over ``DEFAULT_CONFIG``.

    If ``path`` is None or missing, returns a copy of the defaults. YAML requires
    PyYAML; a clear error is raised if it is unavailable. The returned config is
    fully isolated from ``DEFAULT_CONFIG`` (safe to mutate).
    """
    base = copy.deepcopy(DEFAULT_CONFIG)
    if path is None:
        return base
    path = Path(path)
    if not path.exists():
        logger.warning("Config %s not found; using built-in defaults.", path)
        return base

    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Reading a YAML config requires PyYAML (`pip install pyyaml`), "
                "or provide a .json config instead.") from exc
        user_cfg = yaml.safe_load(text) or {}
    elif suffix == ".json":
        user_cfg = json.loads(text) if text.strip() else {}
    else:
        raise ValueError(f"Unsupported config extension: {path.suffix}")

    merged = _deep_merge(base, user_cfg)
    logger.info("Loaded config from %s (merged over defaults).", path)
    return merged


# --------------------------------------------------------------------------- #
# Reproducibility: seeding, environment, manifest                             #
# --------------------------------------------------------------------------- #

def set_global_seeds(seed: int) -> None:
    """Seed Python and NumPy RNGs. (JAX is seeded per-run via an explicit key.)"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global seeds set to %d.", seed)


def _package_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    except Exception:  # pragma: no cover
        return None


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # pragma: no cover
        return None


def capture_environment() -> Dict[str, Any]:
    """Snapshot the runtime for the reproducibility manifest."""
    pkgs = ["numpy", "pandas", "scipy", "statsmodels", "numpyro", "jax",
            "jaxlib", "arviz", "matplotlib", "pyarrow", "pyyaml",
            "h5netcdf", "h5py"]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_commit": _git_commit(),
        "packages": {p: _package_version(p) for p in pkgs},
    }


def write_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, default=str)
    logger.info("Reproducibility manifest written to %s", path)


# --------------------------------------------------------------------------- #
# Portable table IO                                                           #
# --------------------------------------------------------------------------- #

def find_table(directory: Path, stem: str) -> Optional[Path]:
    """Return the Parquet path for ``stem`` if present, else the CSV, else None."""
    for ext in ("parquet", "csv"):
        p = Path(directory) / f"{stem}.{ext}"
        if p.exists():
            return p
    return None


def load_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def read_table(directory: Path, stem: str) -> pd.DataFrame:
    """Find (Parquet preferred, CSV fallback) and load a table by stem."""
    p = find_table(directory, stem)
    if p is None:
        raise FileNotFoundError(
            f"{stem}.(parquet|csv) not found in {directory}")
    return load_table(p)


def save_table(df: pd.DataFrame, path: Path) -> Path:
    """Write Parquet when possible; fall back to CSV. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            df.to_parquet(path, index=False)
            return path
        except Exception as exc:  # pragma: no cover
            alt = path.with_suffix(".csv")
            logger.warning("Parquet unavailable (%s); writing CSV to %s.", exc, alt)
            df.to_csv(alt, index=False)
            return alt
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# Canonical numeric helpers                                                   #
# --------------------------------------------------------------------------- #

def zscore(x: Union[pd.Series, np.ndarray, Sequence[float]]
           ) -> Union[pd.Series, np.ndarray]:
    """NaN-aware standardization to mean 0, SD 1 (ddof=1).

    Accepts a pandas Series or an array-like and returns the same container type.
    A constant (or single finite value) input is returned mean-centred; an all-NaN
    input is returned unchanged. Warning-free on any input.
    """
    is_series = isinstance(x, pd.Series)
    arr = np.asarray(x, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        out = arr
    else:
        mean = finite.mean()
        sd = finite.std(ddof=1) if finite.size > 1 else 0.0
        out = (arr - mean) / sd if (np.isfinite(sd) and sd > 0) else (arr - mean)
    if is_series:
        return pd.Series(out, index=x.index, name=x.name)
    return out


def icc1_oneway(values: pd.Series, groups: pd.Series) -> float:
    """One-way random-effects ICC(1) with unequal cluster sizes (ANOVA estimator).

    Between-group share of total variance; NaNs dropped pairwise. May be slightly
    negative when between-variance is negligible.
    """
    d = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"),
                      "g": groups}).dropna()
    k = d["g"].nunique()
    N = len(d)
    if k < 2 or N <= k:
        return float("nan")
    grand = d["v"].mean()
    grp = d.groupby("g")["v"]
    ni = grp.size().to_numpy(float)
    mi = grp.mean().to_numpy(float)
    ss_between = float((ni * (mi - grand) ** 2).sum())
    ss_within = float(((d["v"] - d.groupby("g")["v"].transform("mean")) ** 2).sum())
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (N - k)
    n0 = (N - (ni ** 2).sum() / N) / (k - 1)
    denom = ms_between + (n0 - 1) * ms_within
    return float((ms_between - ms_within) / denom) if denom else float("nan")


def hdi(draws: Sequence[float], prob: float = 0.94) -> Tuple[float, float]:
    """Highest-density interval of a 1-D sample via the sorted interval-scan
    (dependency-free; no ArviZ needed)."""
    x = np.sort(np.asarray(draws, float).ravel())
    n = x.size
    if n == 0:
        return float("nan"), float("nan")
    k = max(1, int(np.floor(prob * n)))
    if k >= n:
        return float(x[0]), float(x[-1])
    widths = x[k:] - x[:n - k]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k])


def rehydrate_dtypes(df: pd.DataFrame,
                     categorical_orders: Optional[Mapping[str, Sequence[str]]] = None,
                     bool_cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Restore ordered categoricals and boolean columns lost to a CSV round-trip.

    Parquet preserves dtypes; CSV does not. Idempotent and safe on missing columns.
    """
    df = df.copy()
    for col, order in (categorical_orders or {}).items():
        if col in df.columns and not isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = pd.Categorical(df[col], categories=list(order), ordered=False)
    for col in (bool_cols or []):
        if col in df.columns and df[col].dtype != bool:
            df[col] = (df[col]
                       .map({True: True, False: False, "True": True, "False": False})
                       .fillna(False).astype(bool))
    return df


# --------------------------------------------------------------------------- #
# Bayesian convergence                                                        #
# --------------------------------------------------------------------------- #

def convergence_summary(summary_df: pd.DataFrame,
                        rhat_max: float = 1.01,
                        ess_min: float = 400.0) -> Dict[str, Any]:
    """Summarize MCMC convergence from an ArviZ-style summary table.

    Locates r_hat / ess_bulk / ess_tail columns robustly and returns the worst-case
    values plus a boolean ``converged`` flag against the Vehtari et al. (2021)
    thresholds (default R-hat <= 1.01 and bulk/tail ESS >= 400).
    """
    cols = {str(c).lower().replace("-", "_"): c for c in summary_df.columns}

    def pick(*names: str) -> Optional[str]:
        for n in names:
            if n in cols:
                return cols[n]
        return None

    rc, eb, et = pick("r_hat", "rhat"), pick("ess_bulk"), pick("ess_tail")
    out: Dict[str, Any] = {"rhat_threshold": rhat_max, "ess_threshold": ess_min}
    if rc is not None:
        out["max_rhat"] = float(np.nanmax(pd.to_numeric(summary_df[rc], errors="coerce")))
    if eb is not None:
        out["min_ess_bulk"] = float(np.nanmin(pd.to_numeric(summary_df[eb], errors="coerce")))
    if et is not None:
        out["min_ess_tail"] = float(np.nanmin(pd.to_numeric(summary_df[et], errors="coerce")))
    out["converged"] = bool(
        out.get("max_rhat", np.inf) <= rhat_max
        and out.get("min_ess_bulk", 0.0) >= ess_min
        and out.get("min_ess_tail", 0.0) >= ess_min)
    return out
