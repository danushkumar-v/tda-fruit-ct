# GUDHI Browning Test Summary

## Input

- Processed directory: `C:\Users\Jord Schafer\Documents\1. Universiteit\1. Master\Q4\Topological Data Analysis\Project\tda-fruit-ct\data\tda_apple_ct_group_dataset\processed_128`
- Resolution: `128^3`
- Number of apple files processed: 11
- Filtration type: `inverted`

## Method

For each apple, the script loads the processed 3D CT volume from `.npz`.
It then constructs a GUDHI cubical complex using the selected filtration.
Persistent homology is computed in dimensions H0, H1, and H2.

The main analysis should focus on:

- H1: tunnels or channel-like structures
- H2: enclosed cavities or void-like structures

## Persistence thresholds

The script saves features for these thresholds:

- 0.005
- 0.01
- 0.02
- 0.05

The main threshold for the first plots is:

- 0.02

## Important interpretation

The raw number of H1/H2 intervals is usually very large.
This does not mean that the apple has that many meaningful tunnels or cavities.
Many intervals are short-lived and likely represent voxel-level noise.

Therefore, the most useful features are likely:

- `H1_count_ge_0p02`
- `H1_total_ge_0p02`
- `H1_max_persistence_all`
- `H2_count_ge_0p02`
- `H2_total_ge_0p02`
- `H2_max_persistence_all`

## Outputs

- `tda_features.csv`
- `group_summary_by_browning_group.csv`
- `feature_correlations_with_browning_score.csv`
- `diagrams/`
- `plots/`

## Runtime

- Elapsed time: 265.12 seconds
