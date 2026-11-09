# Gold Occurrence Classification, Taylor Park and Gunnison, Colorado

**Author:** Brian Ross
**Course project:** Machine Learning, Fall 2026 (current milestone: 2)

Which machine learning technique best ranks 1 km grid cells for documented
bedrock gold when the cells lie in ground the model has not seen? A second
question is whether stream-sediment chemistry and airborne geophysics improve
on geology alone for the same cells.

## Results (Milestone 2)

1,095 study cells, 48 with documented non-placer gold (4.4 %). One fifth of the
6 km spatial blocks is held out as a test set. On the remaining 871
development cells (32 gold cells), every model is scored on the same 25 outer
folds of repeated spatial-block cross-validation, with hyperparameters chosen
by inner spatial cross-validation. Values are mean ± standard deviation across
the 25 folds.

| Model | Configurations | Average precision | ROC-AUC | Recall in top 10 % | AP gap to logistic regression [95 % CI] |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (L1/L2) | 24 | 0.211 ± 0.089 | 0.721 ± 0.068 | 0.284 ± 0.125 | reference |
| Logistic regression + k-means features | 24 | 0.209 ± 0.093 | 0.734 ± 0.066 | 0.309 ± 0.138 | 0.002 [-0.066, 0.070] |
| Random forest | 16 | 0.196 ± 0.090 | 0.731 ± 0.058 | 0.369 ± 0.187 | 0.015 [-0.067, 0.097] |
| k-nearest neighbours | 20 | 0.152 ± 0.081 | 0.636 ± 0.116 | 0.215 ± 0.144 | 0.059 [-0.030, 0.148] |
| Logistic regression + degree-2 terms | 24 | 0.141 ± 0.087 | 0.608 ± 0.148 | 0.239 ± 0.159 | 0.070 [-0.027, 0.168] |
| AdaBoost (shallow trees) | 24 | 0.135 ± 0.092 | 0.635 ± 0.114 | 0.264 ± 0.144 | 0.076 [-0.035, 0.186] |
| Anomaly detection (GMM density) | 16 | 0.130 ± 0.042 | 0.625 ± 0.068 | 0.268 ± 0.122 | 0.082 [-0.027, 0.190] |
| GMM class-conditional densities | 18 | 0.115 ± 0.055 | 0.602 ± 0.119 | 0.243 ± 0.159 | 0.096 [-0.015, 0.207] |
| Decision tree | 24 | 0.074 ± 0.038 | 0.584 ± 0.097 | 0.192 ± 0.096 | 0.137 [0.035, 0.239] |
| Prevalence baseline | 1 | 0.037 ± 0.003 | 0.500 ± 0.000 | 0.103 ± 0.002 | 0.174 [0.076, 0.273] |

The top three models are tied within the measured variability. Logistic
regression is selected as the simplest of the tied models. Scored once on the
held-out test blocks (224 cells, 16 gold cells, all in one block), it reaches
an average precision of 0.467 against a chance level of 0.071, a ROC-AUC of
0.878 and a recall of 0.50 in the top 10 % of cells.

Source files: `results/model_comparison.csv`, `results/paired_differences.csv`,
`results/test_evaluation.json`. Sensitivity experiments (feature groups,
deposit-type uncertainty, unlabeled gold, background choice, airborne
footprint) are in `results/sensitivity.csv`.

## Data

See [data/README.md](data/README.md) for sources, access instructions, label
rules and feature definitions. The derived cell table
`data/processed/cells.csv` is committed, so the experiments run from a clean
clone. The raw downloads (about 135 MB) are not committed.

## Setup and run

Python 3.13.

```sh
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.run_experiments        # main comparison, about 25 min on 2 cores
python -m src.run_sensitivity        # sensitivity experiments, about 55 min
python -m src.final_test --force     # reproduces the committed test result
python -m src.make_figures
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

`src.final_test` scores the held-out test blocks. It refuses to run when
`results/test_evaluation.json` exists, so the test set is not consulted during
model development; `--force` is only for reproducing the committed number.

To rebuild `data/processed/cells.csv` from the raw sources, place the files as
described in `data/README.md` and run `python -m src.build_dataset`.

## Reproducibility

- Master seed `20261112` (`src/config.py`). The test split, every fold
  assignment and every estimator derive their seeds from it.
- Protocol constants (block size, folds, repeats) are in `src/config.py`.
- Library versions are pinned in `requirements.txt` (scikit-learn 1.9.1,
  pandas 3.0.5, numpy 2.5.3).
- All learned preprocessing is inside the scikit-learn pipelines in
  `src/models.py` and is refitted in every fold.

## Repository layout

```text
README.md
requirements.txt        pinned library versions
data/README.md          sources, access, label and feature definitions
data/processed/         cells.csv, the table every model reads
notebooks/              01 data audit, 02 model comparison
src/                    dataset build, splits, models, evaluation, figures
results/                result tables, saved metrics, figures
reports/                milestone PDFs as submitted
slides/                 Milestone 4 presentation
```

| Module | Purpose |
|---|---|
| `src/config.py` | study area, feature lists, protocol constants, seed |
| `src/build_dataset.py` | raw sources to `cells.csv` |
| `src/splits.py` | spatial blocks, held-out split, fold assignment |
| `src/models.py` | preprocessing pipeline and model grids |
| `src/evaluate.py` | metrics, nested spatial cross-validation, paired differences |
| `src/run_experiments.py` | main comparison and model selection |
| `src/run_sensitivity.py` | sensitivity experiments |
| `src/final_test.py` | single evaluation on the held-out blocks |
| `src/make_figures.py` | report figures |

## Visibility

This repository stays private until final grades are posted, as the course
requires. Before making it public, re-check the Colorado Geological Survey
terms for the RS-37-derived columns in `data/processed/cells.csv`.

## Milestones

| Milestone | Tag | Report |
|---|---|---|
| 1. Research problem and dataset proposal | `milestone-1` | `reports/Brian_Ross_Milestone_1_Proposal.pdf` |
| 2. Applied methods and model comparison | `milestone-2` | `reports/Brian_Ross_Milestone_2_Report.pdf` |
