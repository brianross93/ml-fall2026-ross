# Reports

Milestone PDFs as submitted.

| Milestone | File | Tag |
|---|---|---|
| 1. Research problem and dataset proposal | `Brian_Ross_Milestone_1_Proposal.pdf` | `milestone-1` |
| 2. Applied methods and model comparison | `Brian_Ross_Milestone_2_Report.pdf` | `milestone-2` |
| 3. Final research methods paper | `Brian_Ross_Milestone_3_Report.pdf` | `milestone-3` |

Every number in the Milestone 2 report comes from a file in `results/`:

| Report item | Source file |
|---|---|
| Record, cluster and cell counts | `results/data_audit.json` |
| Split sizes and positives per fold | `results/split_summary.json` |
| Table 1, dataset inputs | `data/README.md` (feature definitions), `data/processed/cells.csv` |
| Table 2, configuration and grids | `src/models.py` (`catalogue`) |
| Table 3, model comparison | `results/model_comparison.csv`, `results/course_metrics_cv.csv`, `results/paired_differences.csv` |
| F1 gap in Section 5 | `results/course_metrics_paired.csv` |
| Table 4, test confusion matrix | `results/course_metrics_test.json` |
| Milestone 1 feedback checks (Section 1) | `results/sensitivity.csv` |
| Held-out test AP, ROC AUC, bootstrap | `results/test_evaluation.json` |
| k-means silhouette and inertia (Section 4) | `results/kmeans_diagnostics.csv` |
| Spatial dependence figures in Section 2 | `results/spatial_dependence.csv` |
| Figures 1 to 3 | `results/figures/` |

## Milestone 3 source files

| Report item | Source file |
|---|---|
| Main ranking metrics and configuration counts | `results/model_comparison.csv` |
| Paired AP differences and confidence intervals | `results/paired_differences.csv` |
| Cross-validation decision metrics | `results/course_metrics_cv.csv` |
| Paired decision-metric differences | `results/course_metrics_paired.csv` |
| Shortlist cutoff sweep | `results/cutoff_sweep_cv.csv` |
| Held-out confusion matrices and decision metrics | `results/course_metrics_test.json` |
| Held-out ranking metrics and bootstrap intervals | `results/test_evaluation.json` |
| Feature and label sensitivity experiments | `results/sensitivity.csv` |
| Hyperparameter stability and inner/outer AP gaps | `results/hyperparam_summary.csv` |
| Metric and cutoff rank robustness | `results/metric_robustness.csv` |
| Spatial and random split sensitivity | `results/split_sensitivity.csv` |
| Training-size learning curves | `results/learning_curve.csv` |
| Model agreement and feature signals | `results/model_agreement.json` |
| Spatial dependence | `results/spatial_dependence.csv` |
| Record, cluster and cell counts | `results/data_audit.json` |
| Split sizes and positives per fold | `results/split_summary.json` |
| k-means silhouette and inertia | `results/kmeans_diagnostics.csv` |
| PCA explained variance ratios | `results/pca_diagnostics.csv` |
| Figure 1: study area | `results/figures/fig1_study_area.png` |
| Figure 2: model comparison | `results/figures/fig2_model_comparison.png` |
| Figure 3: score map | `results/figures/fig3_score_map.png` |
| Figure 4: diagnostics | `results/figures/fig4_diagnostics.png` |

Format: PDF, single column, 11 to 12 pt body font, 1-inch margins, APA 7
citations, name and milestone number in the header.

Before tagging:

```sh
git tag -a milestone-3 -m "Milestone 3 submission"
git push origin milestone-3
```
