# Toxicology-Aware Multimodal Data Fusion for Root-Zone Risk Interpretation

Code and results for the case study in the book chapter:

> Prajwal S P, Goutham T R, Bhagyalaxmi S Banakar. *Toxicology-Aware Multimodal Data Fusion for
> Explainable and Uncertainty-Quantified Root-Zone Risk Interpretation.* In: Rhizosphere Intelligence
> for Agriculture 5.0. Bentham Science (forthcoming).

## What it does

Using 4,813 sites from the USGS national soil geochemical and mineralogical survey (Data Series 801),
the code assigns each site a graded root-zone (A-horizon) risk class (Low / Moderate / High) from the
Finnish Government Decree 214/2007 threshold and lower-guideline values for ten elements
(As, Cd, Co, Cr, Cu, Hg, Ni, Pb, Sb, Zn). It then predicts that class from four data modalities,
none of which contains the A-horizon target elements:

| Modality | Content |
|---|---|
| M1 Proximal-sensing proxy | 13 major/minor elements in the A horizon (pXRF-type) |
| M2 Mineralogy + carbon | 16 XRD mineral phases; total, organic and inorganic C |
| M3 Context | Latitude, longitude, land cover, A-horizon depth |
| M4 Geogenic baseline | C-horizon concentrations of the 10 elements plus Fe and Al |

Models compared: single-modality baselines, early fusion, late fusion (stacking), Dempster–Shafer
evidence fusion, a knowledge-guided ordinal model (baseline toxic units, sorption proxy, monotonic
constraints) and the same model trained with modality dropout. Uncertainty is quantified with
class-conditional split conformal prediction (90% target coverage).

All evaluation uses 5-fold spatial block cross-validation (2° × 2° blocks).

## Main results

| Model | Macro-F1 | QWK | High recall | High precision |
|---|---|---|---|---|
| Best single modality (M4 geogenic baseline) | 0.671 | 0.586 | 0.474 | 0.448 |
| Early fusion | 0.725 | 0.694 | 0.424 | 0.654 |
| Knowledge-guided ordinal fusion | **0.751** | **0.710** | 0.467 | 0.749 |

Conformal sets for the knowledge-guided model: 90.6% overall coverage, 97.8% for true High sites,
mean set size 1.73. Full results are in `results/`.

## Repository layout

```
code/
  prep.py           clean and merge A- and C-horizon data -> data/merged.csv
  experiment.py     spatial CV, all models, conformal sets, missing-modality tests -> results/
  figs.py           Figures 2-6 -> figures/
  fig_framework.py  Figure 1 (framework diagram) -> figures/
data/               place the USGS files here (see data/README.md)
results/            CSV outputs used in the chapter
figures/            chapter figures (300 dpi PNG)
```

## How to run

```bash
pip install -r requirements.txt
python code/prep.py
python code/experiment.py      # about 8 minutes on 2 CPU cores
python code/figs.py
python code/fig_framework.py
```

Run the commands from the repository root. Random seeds are fixed; a clean rerun reproduces the
files in `results/` exactly (tested with Python 3, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3).

## Output files

| File | Content |
|---|---|
| `results/fold_metrics.csv` | Per-fold metrics for every model |
| `results/summary_metrics.csv` | Mean and SD across folds |
| `results/missing_modality.csv` | Metrics with modalities removed at test time |
| `results/modality_importance.csv` | Grouped permutation importance |
| `results/conformal_sets.csv` | Per-site conformal prediction sets and coverage |
| `results/geogenic_share.csv` | Share of exceedances also present in the C horizon |
| `results/sites.csv` | Site coordinates, land cover, risk class, spatial block |

## Data source and licence

Soil data: U.S. Geological Survey, Data Series 801, https://doi.org/10.3133/ds801 (not redistributed).
Code: MIT licence (see `LICENSE`).

## Citation

See `CITATION.cff`, or cite the Zenodo DOI for this release.
