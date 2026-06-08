# GUDHI Analysis Report Notes

## What was run

We processed 120 apple CT volumes at resolution 64^3.

For each apple, we constructed a cubical complex from the processed CT volume and computed persistent homology in dimensions H0, H1 and H2 using GUDHI.

The filtration type was `inverted`.

For the inverted filtration, the normalized volume is transformed as:

```python
filtration_values = 1 - volume
```

This makes high-intensity fruit tissue enter earlier in the filtration.

## Main output files

- `tda_features_all_apples.csv`: main feature table, one row per apple.
- `correlations_with_browning_score.csv`: correlations between topological features and browning score.
- `group_summary_by_browning_group.csv`: summary statistics for low, medium and high browning groups.
- `summary_by_exact_browning_score.csv`: summary statistics per exact browning score.
- `betti_curves_H1.csv` and `betti_curves_H2.csv`: individual Betti curves.
- `figures/`: report-ready plots.
- `diagrams/`: example persistence diagrams.

## Most useful features to report first

Use these as the main interpretable summary statistics:

- `H1_count_ge_0p02`
- `H1_total_ge_0p02`
- `H1_max_all`
- `H2_count_ge_0p02`
- `H2_total_ge_0p02`
- `H2_max_all`

Interpretation:

- H1 features correspond to loops, tunnels or channel-like structures.
- H2 features correspond to enclosed cavities or void-like structures.
- The threshold `0.02` filters out short-lived features that are likely caused by voxel-level noise.

## Betti curves

The Betti curves are useful because they show how topology changes across the filtration.

Recommended figures:

- `avg_betti_curve_H1_by_group.png`
- `avg_betti_curve_H2_by_group.png`
- `avg_betti_curve_H1_by_score.png`
- `avg_betti_curve_H2_by_score.png`

## Top correlations with browning score

- H1_count_all: Spearman = -0.650, Pearson = -0.544
- H2_p95_all: Spearman = 0.648, Pearson = 0.472
- H2_mean_ge_0p05: Spearman = 0.644, Pearson = 0.478
- H2_mean_ge_0p02: Spearman = 0.644, Pearson = 0.475
- n_persistence_pairs: Spearman = -0.643, Pearson = -0.544
- H2_mean_ge_0p01: Spearman = 0.633, Pearson = 0.475
- H2_p90_all: Spearman = 0.631, Pearson = 0.482
- H2_mean_ge_0p005: Spearman = 0.628, Pearson = 0.477
- H2_count_all: Spearman = -0.627, Pearson = -0.529
- H1_mean_ge_0p05: Spearman = 0.624, Pearson = 0.500

## Important limitation

The browning score distribution is imbalanced. Therefore, the browning score should mainly be interpreted as a continuous or ordinal variable rather than relying only on balanced low/medium/high classification.

Also, a topological correlation with browning does not prove causality. The analysis shows whether persistent homology captures structural differences associated with browning severity.

## Runtime

Elapsed time: 391.71 seconds
