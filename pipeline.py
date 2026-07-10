"""
pipeline.py
===========
One-command orchestrator for the full analysis.

Reads a single ``config.yaml`` (the project's source of truth) and runs the
stages in order, timing each, capturing the runtime environment, and writing a
reproducibility manifest that can accompany the paper's data-availability
statement:

    Stage 1  data_prep     -> processed/panel.parquet, initial_clean
    Stage 2  microcycle    -> processed/panel_microcycle
    Stage 3  features      -> processed/model_ready
    Stage 0  descriptives  -> Table 1, ICCs, Bland-Altman   (front matter)
    Stage 4  model_mlvar   -> Bayesian multilevel VAR (core)
    Stage 5  surveillance  -> early-warning evaluation
    Stage 6  robustness    -> sensitivity suite

Usage
-----
    python -m pipeline --config config.yaml
    python -m pipeline --config config.yaml --stages data_prep microcycle features
    python -m pipeline --config config.yaml --raw-dir path/to/REST --out-dir data

Each stage is imported lazily, so a fast run (e.g. only Stages 1-3) does not load
the Bayesian stack. Stage modules remain independently runnable via their own
``python -m <module>`` entry points; this orchestrator simply calls their
``run()`` functions with parameters resolved from the config.

Author: (your name)   License: see repository LICENSE.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

import utils

logger = utils.get_logger("pipeline")

# Canonical stage order (a requested subset is always run in this order).
STAGE_ORDER: List[str] = [
    "data_prep", "microcycle", "features", "descriptives",
    "model_mlvar", "surveillance", "robustness",
]


# --------------------------------------------------------------------------- #
# Per-stage runners (lazy imports)                                            #
# --------------------------------------------------------------------------- #

def _run_data_prep(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    import data_prep
    return data_prep.run(paths["raw_dir"], paths["out_dir"],
                         resolution=cfg["data_prep"]["duplicate_resolution"])


def _run_microcycle(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    import microcycle
    return microcycle.run(paths["out_dir"],
                          reference=cfg["microcycle"]["phase_reference"],
                          strict=cfg["microcycle"]["strict_chronology"])


def _run_features(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    import features
    return features.run(paths["out_dir"],
                        min_tst_min=cfg["features"]["min_tst_min"],
                        misperception=cfg["features"].get("misperception", "zdiff"))


def _run_descriptives(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    import descriptives
    return descriptives.run(paths["out_dir"])


def _run_model_mlvar(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    import model_mlvar
    mc = cfg["model_mlvar"]
    mcfg = model_mlvar.MCMCConfig(
        seed=seed, chains=mc["chains"], warmup=mc["warmup"], draws=mc["draws"],
        target_accept=mc["target_accept"],
        max_tree_depth=mc.get("max_tree_depth", 12),
        enable_x64=mc.get("enable_x64", True),
        centering=mc.get("centering", "observed"),
        crosslag_prior_sd=mc.get("crosslag_prior_sd", 1.0),
        include_contextual=mc.get("include_contextual", False),
        rhat_max=mc.get("rhat_max", 1.01),
        ess_min=mc.get("ess_min", 400.0))
    return model_mlvar.run(paths["out_dir"], mcfg, phase_col=mc["phase_col"])


def _run_surveillance(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    import surveillance
    sc = cfg["surveillance"]
    scfg = surveillance.SurveillanceConfig(
        seed=seed, n_boot=sc["n_boot"],
        low_readiness_method=sc["low_readiness_method"],
        low_readiness_q=sc.get("low_readiness_q", 1.0 / 3.0),
        zcut=sc.get("zcut", -0.5),
        target_specificity=sc["target_specificity"])
    return surveillance.run(paths["out_dir"], scfg)


def _run_robustness(cfg: Dict, paths: Dict[str, Path], seed: int) -> Dict:
    if not cfg["robustness"].get("enabled", True):
        return {"skipped": True, "reason": "disabled in config"}
    import robustness
    rb = cfg["robustness"]
    return robustness.run(
        paths["out_dir"], paths["raw_dir"], seed=seed,
        identify_source_algorithm=rb.get("identify_source_algorithm", True),
        centering_sensitivity=rb.get("centering_sensitivity", False))


RUNNERS: Dict[str, Callable[[Dict, Dict[str, Path], int], Dict]] = {
    "data_prep": _run_data_prep,
    "microcycle": _run_microcycle,
    "features": _run_features,
    "descriptives": _run_descriptives,
    "model_mlvar": _run_model_mlvar,
    "surveillance": _run_surveillance,
    "robustness": _run_robustness,
}


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #

def _ordered(requested: List[str]) -> List[str]:
    unknown = [s for s in requested if s not in RUNNERS]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid: {STAGE_ORDER}")
    return [s for s in STAGE_ORDER if s in set(requested)]


def run_pipeline(config: Dict[str, Any], paths: Dict[str, Path],
                 stages: List[str], fail_fast: bool = True) -> Dict[str, Any]:
    """Run the requested stages in canonical order; return the run manifest."""
    seed = int(config["seed"])
    utils.set_global_seeds(seed)

    stages = _ordered(stages)
    logger.info("Pipeline start | seed=%d | stages=%s", seed, stages)

    manifest: Dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "paths": {k: str(v) for k, v in paths.items()},
        "requested_stages": stages,
        "environment": utils.capture_environment(),
        "config": config,
        "stages": {},
    }

    t_all = time.perf_counter()
    for name in stages:
        logger.info("=== Stage: %s ===", name)
        t0 = time.perf_counter()
        try:
            report = RUNNERS[name](config, paths, seed)
            dt = time.perf_counter() - t0
            manifest["stages"][name] = {
                "status": "ok", "seconds": round(dt, 2), "report": report}
            logger.info("Stage %s ok (%.1fs).", name, dt)
        except Exception as exc:  # pragma: no cover - surfaced in manifest
            dt = time.perf_counter() - t0
            manifest["stages"][name] = {
                "status": "failed", "seconds": round(dt, 2),
                "error": f"{type(exc).__name__}: {exc}"}
            logger.exception("Stage %s FAILED after %.1fs.", name, dt)
            if fail_fast:
                manifest["aborted_at_stage"] = name
                break

    manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
    manifest["total_seconds"] = round(time.perf_counter() - t_all, 2)
    manifest["all_ok"] = all(
        s.get("status") == "ok" for s in manifest["stages"].values())

    utils.write_manifest(paths["out_dir"] / "run_manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def _resolve_paths(config: Dict, args: argparse.Namespace) -> Dict[str, Path]:
    raw = Path(args.raw_dir) if args.raw_dir else Path(config["paths"]["raw_dir"])
    out = Path(args.out_dir) if args.out_dir else Path(config["paths"]["out_dir"])
    return {"raw_dir": raw, "out_dir": out}


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the full analysis pipeline.")
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--stages", nargs="+", default=None,
                   help="Subset of stages (run in canonical order). "
                        f"Choices: {STAGE_ORDER}")
    p.add_argument("--raw-dir", type=Path, default=None,
                   help="Override paths.raw_dir from the config.")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Override paths.out_dir from the config.")
    p.add_argument("--log-level", default=None, help="Override run.log_level.")
    return p


def main(argv: List[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    config = utils.load_config(args.config)

    run_cfg = config["run"]
    level = args.log_level or run_cfg.get("log_level", "INFO")
    utils.configure_logging(level=level, logfile=run_cfg.get("logfile"))

    paths = _resolve_paths(config, args)
    stages = args.stages or run_cfg.get("stages", STAGE_ORDER)

    manifest = run_pipeline(config, paths, stages,
                            fail_fast=run_cfg.get("fail_fast", True))

    # Concise console summary.
    print("\n=== Pipeline summary ===")
    for name, info in manifest["stages"].items():
        print(f"  {name:13s} {info['status']:7s} {info.get('seconds', 0):7.1f}s")
    print(f"  {'TOTAL':13s} {'':7s} {manifest['total_seconds']:7.1f}s | "
          f"all_ok={manifest['all_ok']}")


if __name__ == "__main__":
    main()
