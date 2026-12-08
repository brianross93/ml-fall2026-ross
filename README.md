# Gold Occurrence Classification, Taylor Park and Gunnison, Colorado

**Author:** Brian Ross
**Course project:** Machine Learning, Fall 2026

[Milestone 4 presentation (PowerPoint)](slides/Brian_Ross_Milestone_4_Presentation.pptx)

Which machine learning technique best ranks 1 km grid cells for documented
bedrock gold when the cells lie in ground the model has not seen? A second
question is whether stream-sediment chemistry and airborne geophysics improve
on geology alone for the same cells.

## Results (Milestone 3)

1,095 study cells, 48 with documented non-placer gold (4.4 %). One fifth of the
6 km spatial blocks is held out as a test set. On the remaining 871
development cells (32 gold cells), every model is scored on the same 25 outer
folds of repeated spatial-block cross-validation, with hyperparameters chosen
by inner spatial cross-validation. Values are mean ± standard deviation across
the 25 folds. The comparison covers 16 models (15 techniques plus a
prevalence baseline) across Milestones 2 and 3.

**Ranking metrics.** Average precision (AP) is the primary metric.

| Model | Configurations | Average precision | ROC AUC | AP gap to logistic regression [95 % CI] |
| --- | --- | --- | --- | --- |
| Logistic regression (L1/L2) | 24 | 0.211 ± 0.089 | 0.721 ± 0.068 | reference |
| Logistic regression + k-means features | 24 | 0.209 ± 0.093 | 0.734 ± 0.066 | 0.002 [-0.066, 0.070] |
| Random forest | 16 | 0.196 ± 0.090 | 0.731 ± 0.058 | 0.015 [-0.067, 0.097] |
| Logistic regression + PCA | 24 | 0.192 ± 0.077 | 0.715 ± 0.094 | 0.020 [-0.035, 0.075] |
| Support vector machine (RBF) | 24 | 0.183 ± 0.093 | 0.714 ± 0.069 | 0.028 [-0.056, 0.112] |
| Naïve Bayes (Gaussian / mixed) | 24 | 0.179 ± 0.096 | 0.681 ± 0.087 | 0.032 [-0.060, 0.123] |
| Shallow neural network (MLP) | 24 | 0.173 ± 0.090 | 0.705 ± 0.095 | 0.038 [-0.026, 0.102] |
| Support vector machine (linear) | 16 | 0.163 ± 0.091 | 0.691 ± 0.092 | 0.049 [-0.036, 0.133] |
| k-nearest neighbours | 20 | 0.152 ± 0.081 | 0.636 ± 0.116 | 0.059 [-0.030, 0.148] |
| Logistic regression + degree-2 terms | 24 | 0.141 ± 0.087 | 0.608 ± 0.148 | 0.070 [-0.027, 0.168] |
| AdaBoost (shallow trees) | 24 | 0.131 ± 0.090 | 0.637 ± 0.115 | 0.080 [-0.029, 0.189] |
| Gradient boosting | 24 | 0.130 ± 0.057 | 0.704 ± 0.080 | 0.081 [-0.005, 0.168] |
| Anomaly detection (GMM density) | 16 | 0.130 ± 0.042 | 0.625 ± 0.068 | 0.082 [-0.027, 0.190] |
| GMM class-conditional densities | 18 | 0.115 ± 0.055 | 0.602 ± 0.119 | 0.096 [-0.015, 0.207] |
| Decision tree | 24 | 0.074 ± 0.038 | 0.584 ± 0.097 | 0.137 [0.035, 0.239] |
| Prevalence baseline | 1 | 0.037 ± 0.003 | 0.500 ± 0.000 | 0.174 [0.076, 0.273] |

**Decision metrics.** A cell is called positive when it is in the top 10 % of
scores in its fold (precision@k with k = 10 %). Calling every cell negative
has an accuracy of 0.963.

| Model | Precision | Recall | F1 | Accuracy |
| --- | --- | --- | --- | --- |
| Logistic regression (L1/L2) | 0.103 ± 0.049 | 0.284 ± 0.125 | 0.151 ± 0.070 | 0.882 ± 0.009 |
| Logistic regression + k-means features | 0.112 ± 0.052 | 0.310 ± 0.138 | 0.165 ± 0.075 | 0.884 ± 0.010 |
| Random forest | 0.133 ± 0.070 | 0.369 ± 0.187 | 0.196 ± 0.101 | 0.888 ± 0.014 |
| Logistic regression + PCA | 0.119 ± 0.054 | 0.330 ± 0.146 | 0.174 ± 0.079 | 0.885 ± 0.011 |
| Support vector machine (RBF) | 0.125 ± 0.054 | 0.350 ± 0.154 | 0.184 ± 0.079 | 0.886 ± 0.012 |
| Naïve Bayes (Gaussian / mixed) | 0.127 ± 0.053 | 0.355 ± 0.147 | 0.187 ± 0.078 | 0.887 ± 0.011 |
| Shallow neural network (MLP) | 0.096 ± 0.049 | 0.267 ± 0.134 | 0.141 ± 0.072 | 0.880 ± 0.010 |
| Support vector machine (linear) | 0.111 ± 0.064 | 0.308 ± 0.168 | 0.163 ± 0.092 | 0.883 ± 0.013 |
| k-nearest neighbours | 0.079 ± 0.057 | 0.215 ± 0.144 | 0.115 ± 0.081 | 0.877 ± 0.011 |
| Logistic regression + degree-2 terms | 0.086 ± 0.055 | 0.239 ± 0.159 | 0.126 ± 0.081 | 0.878 ± 0.012 |
| AdaBoost (shallow trees) | 0.097 ± 0.058 | 0.264 ± 0.144 | 0.142 ± 0.083 | 0.880 ± 0.011 |
| Gradient boosting | 0.102 ± 0.056 | 0.286 ± 0.164 | 0.150 ± 0.083 | 0.881 ± 0.012 |
| Anomaly detection (GMM density) | 0.096 ± 0.044 | 0.268 ± 0.122 | 0.141 ± 0.064 | 0.880 ± 0.009 |
| GMM class-conditional densities | 0.086 ± 0.055 | 0.243 ± 0.159 | 0.127 ± 0.081 | 0.878 ± 0.013 |
| Decision tree | 0.070 ± 0.036 | 0.192 ± 0.095 | 0.102 ± 0.052 | 0.875 ± 0.007 |
| Prevalence baseline | 0.037 ± 0.003 | 0.103 ± 0.002 | 0.054 ± 0.003 | 0.868 ± 0.003 |

Logistic regression leads by mean AP, but its paired AP intervals overlap
zero against every other technique except the decision tree. It remains
selected as the simplest of the tied models; `test_evaluation.json` was not
re-scored for Milestone 3.
Scored once on the held-out test blocks (224 cells, 16 gold cells, all in one
block), it reaches an average precision of 0.467 against a chance level of
0.071 and a ROC AUC of 0.878. With the top 10 % of test cells called positive
it finds 8 of the 16 gold cells with 15 false positives (precision 0.35,
recall 0.50, F1 0.41).

Source files: `results/model_comparison.csv`, `results/paired_differences.csv`,
`results/course_metrics_cv.csv`, `results/course_metrics_test.json`,
`results/test_evaluation.json`. Sensitivity experiments (feature groups,
deposit-type uncertainty, unlabeled gold, background choice, airborne
footprint) are in `results/sensitivity.csv`.

## Data

See [data/README.md](data/README.md) for sources, access instructions, label
rules and feature definitions. The derived cell table
`data/processed/cells.csv` is committed, so the experiments run from a clean
clone. The raw downloads are not committed.

## Setup and run

Python 3.13.

```sh
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.run_experiments        # main comparison; optional --n-jobs
python -m src.run_sensitivity        # sensitivity experiments
python -m src.final_test --force     # reproduces the committed test result
python -m src.course_metrics         # precision, recall, F1, accuracy from saved scores
python -m src.diagnostics            # Milestone 3 diagnostics; optional --n-jobs
python -m src.make_figures
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_audit.ipynb notebooks/02_model_comparison.ipynb
pytest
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
src/diagnostics.py      hyperparameter, metric, split and feature diagnostics
tests/test_pipeline.py  pipeline unit tests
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
| `src/course_metrics.py` | confusion-matrix metrics and k-means diagnostics from saved scores |
| `src/diagnostics.py` | hyperparameter stability, metric robustness, split sensitivity, learning curves and model agreement |
| `src/make_figures.py` | report figures |
| `tests/test_pipeline.py` | pipeline unit tests |

## Visibility

This repository was made public following Milestone 2 instructor feedback
so the code and results can be inspected and reproduced from a clean clone.
Colorado Geological Survey (CGS) RS-37 remains attributed in
[data/README.md](data/README.md), including the source of the derived geology
columns in `data/processed/cells.csv`. Raw downloads are not redistributed.

## Milestones

| Milestone | Tag | Report |
|---|---|---|
| 1. Research problem and dataset proposal | `milestone-1` | `reports/Brian_Ross_Milestone_1_Proposal.pdf` |
| 2. Applied methods and model comparison | `milestone-2` | `reports/Brian_Ross_Milestone_2_Report.pdf` |
| 3. Final research methods paper | `milestone-3` | `reports/Brian_Ross_Milestone_3_Report.pdf` |
