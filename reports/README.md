# Reports

Milestone PDFs as submitted.

| Milestone | File | Tag |
|---|---|---|
| 1. Research problem and dataset proposal | `Brian_Ross_Milestone_1_Proposal.pdf` | `milestone-1` |
| 2. Applied methods and model comparison | `Brian_Ross_Milestone_2_Report.pdf` | `milestone-2` |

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

Format: PDF, single column, 11 to 12 pt body font, 1-inch margins, APA 7
citations, name and milestone number in the header.

Before tagging:

```sh
git tag -a milestone-2 -m "Milestone 2 submission"
git push origin milestone-2
```
