# Predicting Documented Gold Occurrences in Colorado

**Author:** Brian Ross  
**Course project:** Machine Learning, Fall 2026

## Research summary

This study will compare multiple linear regression and logistic regression for identifying Colorado grid cells that contain documented gold occurrences from geological features. It will evaluate how well both models generalize to geographically separate areas, with the Gunnison and Cochetopa–Union Bell area serving as a local application.

## Research question

**How well do multiple linear regression and logistic regression identify Colorado grid cells containing documented gold occurrences, and how well do they generalize to geographically separate areas?**

Supporting questions:

1. Which model improves most over a constant baseline when ranking cells in held-out geographic areas?
2. How does performance change between random and spatially separated evaluation?

## Proposed study

- **Observation:** one geographic grid cell in Colorado. The initial plan uses 10 × 10-mile cells; the final resolution will be fixed before model fitting.
- **Predictors:** mapped rock-type proportions, geological age categories, fault density, and proximity to mapped intrusions or dikes. Features will come from geological map layers available across the study area.
- **Target:** 1 when a cell contains at least one qualifying MRDS gold-occurrence record; 0 when it contains no qualifying record. A zero describes the record coverage of the database.
- **Models:** ordinary least squares multiple linear regression on the binary target (a linear probability model), and logistic regression using the same predictors and splits.
- **Baseline:** a constant prediction based on the training-set occurrence rate.
- **Evaluation:** average precision and recall within a preselected top-ranked fraction of held-out cells. Spatial blocks will keep neighboring locations together. Random splitting will provide a comparison for the effect of the evaluation design.
- **Preprocessing:** fit imputation, category encoding, scaling, and any feature selection using training data only.
- **Interpretation:** conclusions will concern documented occurrence patterns and geographic transfer. Field confirmation and measured gold grade would require additional evidence.

The initial experiment will focus on geology. Geochemistry and airborne geophysics are possible extensions after coverage and sample size are checked. Their inclusion will be a separate, explicit experiment.

## Data

See [data/README.md](data/README.md) for sources, access instructions, inspected sizes, and limitations. The repository stores documentation and study code; downloaded datasets remain in local storage.

Historical site records can share coordinates, contain uncertain deposit types, and reflect uneven exploration effort. Record eligibility, duplicate handling, coordinate checks, and spatial split definitions will be documented before fitting the models. The final modeling sample size will be reported after those steps.

Gunnison and Cochetopa–Union Bell have already informed the broader prospecting project. They will be presented as a local application with prior selection disclosed. Claims about geographic generalization will rely on predefined spatial evaluation across the broader study area.

## Repository layout

```text
README.md
data/README.md       Data sources and access instructions
notebooks/          Exploration and analysis notebooks
src/                Data preparation and modeling code
reports/            Proposal PDF and milestone reports
results/            Small evaluation tables and figures
```

This is a provisional layout. It will be aligned with the course project overview when that document is available.

## Current status

Data-source inspection and the initial research question are in place. Model fitting and spatial evaluation are planned.

The proposal PDF is pending. The annotated `milestone-1` tag will identify the complete submission after the proposal PDF and required directory layout are checked.

## Reading list

- Zhang, Q. (2021). *Housing Price Prediction Based on Multiple Linear Regression*. Scientific Programming, 2021, Article 7678931. https://doi.org/10.1155/2021/7678931 — assigned course reading.
- Dervenis, C., Kyriatzis, V., Stoufis, S., & Fitsilis, P. *Predicting Students' Performance Using Machine Learning Algorithms*. Proceedings of the 6th International Conference on Algorithms, Computing and Systems. https://doi.org/10.1145/3564982.3564990 — assigned course reading; full-text methods review pending.
- Roberts, D. R., et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*. Ecography, 40, 913–929. https://doi.org/10.1111/ecog.02881 — proposed supporting reading.

The proposal will synthesize the papers and follow the citation style specified in the course overview.
