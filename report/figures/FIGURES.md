# Report figure index

Every figure exists as **`.png`** (slides / preview) and **`.pdf`** (vector, for LaTeX).
Regenerate all with `python analysis/run_all_figures.py`. Suggested report mapping below.

## Method

| Figure | File | Use in report |
|--------|------|---------------|
| Pipeline flow diagram | `fig_pipeline_flow` | **Methods / overview** — the headline architecture figure (Fig. 1) |

## Dataset (`dataset/`)

| Figure | File | Use in report |
|--------|------|---------------|
| Class balance before/after | `dataset/fig_data_class_balance` | **Dataset / motivation** — shows the imbalance problem augmentation solves |
| Browning-score distribution | `dataset/fig_data_score_distribution` | Dataset — the long medium/high tail |
| Augmented-set composition | `dataset/fig_data_composition` | Dataset — provenance of the balanced set |
| 3-D CT surfaces by class | `dataset/fig_data_3d_gallery` | Dataset — what the volumes look like |
| Axial slice montage | `dataset/fig_data_slice_montage` | Dataset — internal structure / cavities |
| Augmentation showcase | `dataset/fig_data_augmentation` | Method (augmentation) — topology-preserving transforms |
| Persistence diagrams by class | `dataset/fig_data_persistence_diagrams` | Method (TDA) — H0/H1/H2 diagrams |

## Performance (`performance/`)

| Figure | File | Use in report |
|--------|------|---------------|
| Accuracy comparison | `performance/fig_perf_accuracy_comparison` | **Results** — the headline +0.144 improvement |
| Confusion: original vs augmented | `performance/fig_perf_confusion` | Results — minority classes recovered |
| Confusion: grouped CV | `performance/fig_perf_confusion_grouped` | Robustness — honest leakage-free estimate |
| Per-class P/R/F1 | `performance/fig_perf_per_class_f1` | Results — per-class gains |
| Per-class F1 lift (dumbbell) | `performance/fig_perf_f1_improvement` | Results — compact lift summary |
| Confound check | `performance/fig_perf_confound` | **Limitations** — dataset-origin confound |
| Top correlations with browning | `performance/fig_perf_feature_correlation` | Analysis — which topology features matter |
| Top model drivers | `performance/fig_perf_feature_importance` | Analysis — logistic-regression coefficients |

## Explanations (`gradcam/`)

| Figure | File | Use in report |
|--------|------|---------------|
| Persistence-image activation maps | `gradcam/fig_gradcam_pi_activation` | **Interpretability** — Grad-CAM-equivalent class maps |
| Per-sample contribution | `gradcam/fig_gradcam_sample_contrib` | Interpretability — one worked example |
| 3-D CT cavity-focus overlay | `gradcam/fig_gradcam_3d_overlay` | Interpretability — voxel-space analogue of H2 |

## Headline numbers (for the abstract / results text)

- Original (imbalanced) 3-class accuracy: **0.758** (below 0.908 majority baseline).
- After topology-preserving augmentation: **0.902** (+0.144); high-class F1 0.00 → ~0.85.
- Honest grouped leave-one-apple-out: **0.563**; dataset-origin separable at **1.000** (baseline 0.655) — reported as a limitation.
