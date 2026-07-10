# Sleep misperception and next-day readiness in elite female footballers

Reproducible analysis code for:

> **Zhao, Y.** Sleep misperception outperforms objective sleep fragmentation as an early-warning signal for next-day readiness in elite female football (soccer) players: a reproducible Bayesian dynamic analysis across the competitive microcycle. *Sleep Medicine* (under review), 2026.

This repository contains a single configuration-driven pipeline that reproduces every table and figure in the paper from the openly available REST dataset. It cleans the raw wrist-actigraphy and daily-wellness records, derives the sleep and readiness variables (including sleep misperception and perceived–actigraphic discordance), fits a Bayesian multilevel vector-autoregressive model (VAR(1)/DSEM) with latent within-person centering using NumPyro and the No-U-Turn sampler, and evaluates prior-night signals as prospective early-warning markers with leave-one-athlete-out cluster-bootstrap AUC.

## Main result

In 21 elite female footballers monitored across a competitive microcycle (357 athlete-days), the magnitude of perceived–actigraphic sleep discordance was the strongest prospective single-night warning signal for next-day low readiness (leave-one-athlete-out AUC 0.616, 95% CI [0.539, 0.687]), ahead of objective sleep fragmentation (0.499) and prior-day readiness (0.441). Discrimination was modest in absolute terms. The one robust within-person dynamic was readiness autoregression (posterior mean 0.308, 94% HDI [0.12, 0.51]).

## Repository layout

| File | Role |
| --- | --- |
| `config.yaml` | Single source of truth for input/output paths, feature definitions, MCMC settings, random seeds, event thresholds, and operating points. Every stage reads its parameters from here. |
| `environment.yml` | Conda specification pinning the Python / JAX / NumPyro stack. |
| `pipeline.py` | End-to-end orchestrator. Runs the stages in order from `config.yaml` and writes all tables and figures. |
| `data_prep.py` | Ingests the raw REST records, removes duplicate nights, aligns actigraphy with the daily wellness questionnaire, and builds the analysis-ready athlete-day panel. |
| `features.py` | Derives the modelling variables: sleep misperception (self-report minus actigraphy), sleep fragmentation, perceived–actigraphic discordance magnitude, and the within-person centering inputs. |
| `microcycle.py` | Assigns match-day-relative microcycle phases to each athlete-day for the phase-resolved analyses. |
| `descriptives.py` | Produces the cohort and daily descriptive statistics and the reproduction check against published REST values (Table 1). |
| `model_mlvar.py` | Defines and fits the Bayesian multilevel VAR(1)/DSEM generative model with latent within-person centering (NUTS in NumPyro) and summarises the posterior (Table 2). |
| `surveillance.py` | Defines next-day low-readiness events and evaluates each prior-night signal with leave-one-athlete-out cluster-bootstrap AUC and operating points (Table 3). |
| `robustness.py` | Sensitivity analyses, including the latent-versus-observed centering comparison and alternative sleep-marker specifications (supplementary tables). |
| `utils.py` | Shared helpers: deterministic seeding, posterior and HDI summaries, cluster-bootstrap resampling, and file I/O. |
| `LICENSE` | Terms of use for the code. |

## Data

The study is a secondary analysis of the openly available REST dataset of elite female football athletes (wrist actigraphy and daily wellness questionnaires across a competitive microcycle):

- Dataset: Boeker M., Thambawita V., Riegler M., Midoglu C. *Exploring sleep patterns and influencing factors in elite female football athletes.* Zenodo, 2024. DOI: [10.5281/zenodo.16937033](https://doi.org/10.5281/zenodo.16937033)
- Descriptor: Boeker M., Alexandersen A., Thambawita V., Midoglu C., Johansen D., Riegler M. A., Halvorsen P. *REST, exploring sleep patterns and influencing factors in elite female football athletes.* *Scientific Data*, 2026. DOI: [10.1038/s41597-025-06331-8](https://doi.org/10.1038/s41597-025-06331-8)

Download the dataset and point `config.yaml` to its location before running the pipeline. The data are de-identified and public, so no additional ethics approval was required for this secondary analysis.

## Installation

The environment is defined in `environment.yml` (Python with JAX, NumPyro, NumPy, SciPy, pandas, ArviZ, Matplotlib, and PyYAML). Create and activate it with conda:

```bash
conda env create -f environment.yml
conda activate <env-name>   # the name is set at the top of environment.yml
```

## Running the analysis

Run the full workflow from the repository root:

```bash
python pipeline.py --config config.yaml
```

This executes the stages in order — data preparation, feature construction, microcycle coding, descriptives, model fitting, surveillance, and robustness — and writes the tables and figures to the output paths defined in `config.yaml`. The stages are modular, so any single one can be re-run once its upstream artefacts exist.

### Where each result comes from

| Paper item | Produced by |
| --- | --- |
| Table 1 — descriptives and REST reproduction | `data_prep.py` → `features.py` → `descriptives.py` |
| Table 2 — multilevel VAR(1)/DSEM parameter estimates | `model_mlvar.py` |
| Table 3 — early-warning discrimination and operating points | `surveillance.py` |
| Fig. 1 — study and design schematic | `pipeline.py` |
| Fig. 2 — perceived versus measured sleep decoupling | `descriptives.py` / `features.py` |
| Fig. 3 — within-person dynamics | `model_mlvar.py` |
| Fig. 4 — phase-resolved cross-lags | `microcycle.py` + `model_mlvar.py` |
| Fig. 5 — early-warning performance | `surveillance.py` |
| Supplementary tables | `robustness.py` |

## Reproducibility

The workflow is deterministic. All randomness (MCMC initialisation and cluster-bootstrap resampling) is controlled by the fixed seeds in `config.yaml`, so every table and figure regenerates exactly from the raw data. The models are small (21 athletes, 357 athlete-days) and run on CPU in a modest amount of time; JAX will use a GPU automatically if one is available.

## Citation

If you use this code, please cite the paper and the dataset.

```bibtex
@article{Zhao2026SleepMisperception,
  author  = {Zhao, Yang},
  title   = {Sleep misperception outperforms objective sleep fragmentation
             as an early-warning signal for next-day readiness in elite
             female football (soccer) players: a reproducible Bayesian
             dynamic analysis across the competitive microcycle},
  journal = {Sleep Medicine},
  year    = {2026},
  note    = {Under review}
}

@misc{Boeker2024RESTdata,
  author = {Boeker, M. and Thambawita, V. and Riegler, M. and Midoglu, C.},
  title  = {Exploring sleep patterns and influencing factors in elite
            female football athletes},
  year   = {2024},
  note   = {[dataset]},
  doi    = {10.5281/zenodo.16937033}
}
```

## License

The analysis code is released under the terms in the [`LICENSE`](LICENSE) file.

## Contact

Yang Zhao — corresponding author
Menara City U, Petaling Jaya, Selangor, Malaysia
Email: zhaoyang19960519@gmail.com
ORCID: [0009-0007-0043-9557](https://orcid.org/0009-0007-0043-9557)
