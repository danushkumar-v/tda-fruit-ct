# Q3 Ripeness/Browning Results

**Research question:** Can topological features indicate maturity or ripeness?

**Method:** Cubical persistent homology was computed on each 3D CT volume using GUDHI. Each H1/H2 persistence diagram was vectorized into a persistence image, and per-dimension scalar summaries (feature counts, lifetimes, Betti numbers) were also extracted. Topological features were related to `browning_score` (Spearman) and `browning_group` (Kruskal-Wallis), and used in a logistic-regression classifier evaluated with grouped leave-one-apple-out cross-validation. The classifier is a downstream evaluation of the topological features, not itself a topological method.

**Main graph:** `visual_q3_ripeness.png`
**Correlation results:** `ripeness_browning_correlation_results.csv`
**Group comparison results:** `ripeness_group_difference_results.csv`
**Group summary:** `ripeness_group_summary.csv`

Strongest ripeness/browning associations:

| topological_feature | correlation_with_browning_score | p_value | interpretation |
| --- | --- | --- | --- |
| H0_features | -0.7788 | 1.458e-65 | Feature tends to decrease as browning score increases. |
| H0_total_lifetime | -0.7471 | 1.199e-57 | Feature tends to decrease as browning score increases. |
| H1_features | -0.7354 | 5.25e-55 | Feature tends to decrease as browning score increases. |
| H0_persistent_features | -0.7132 | 2.253e-50 | Feature tends to decrease as browning score increases. |
| H1_total_lifetime | -0.7041 | 1.325e-48 | Feature tends to decrease as browning score increases. |

Grouped leave-one-apple-out accuracy (topology + persistence images + intensity): 0.563 over 120 apple groups. Topology-only accuracy (persistence features without raw intensity): 0.560. Confound check: predicting dataset-of-origin reaches 1.000 (majority baseline 0.655). If this is high and aligned with browning labels, browning accuracy may partly reflect dataset origin, not ripeness.

Strongest low/medium/high browning group differences:

| topological_feature | group_difference_statistic | p_value |
| --- | --- | --- |
| H0_features | 219.3 | 2.389e-48 |
| H0_total_lifetime | 215.9 | 1.317e-47 |
| H1_max_lifetime | 215.7 | 1.42e-47 |
| H1_features | 214.4 | 2.83e-47 |
| H2_features | 213.9 | 3.615e-47 |

Configuration:
{
  "data_dir": "C:\\Users\\aksha\\Downloads\\tda_apple_ct_group_dataset\\TdaAppleCTAug64\\augmented\\processed_64",
  "metadata": "C:\\Users\\aksha\\Downloads\\tda_apple_ct_group_dataset\\TdaAppleCTAug64\\augmented\\metadata\\augmented_apples.csv",
  "low_data_dir": "C:\\Users\\aksha\\Downloads\\tda_apple_ct_group_dataset\\tda_apple_ct_all_apples_64\\processed_64",
  "low_metadata": "C:\\Users\\aksha\\Downloads\\tda_apple_ct_group_dataset\\tda_apple_ct_all_apples_64\\metadata\\selected_apples.csv",
  "low_group": "low",
  "max_size": 64,
  "max_dimension": 2,
  "persistence_cutoff": 0.05,
  "intensity_threshold": 0.5,
  "pi_resolution": 8,
  "pi_bandwidth": 0.1,
  "pi_dims": [
    1,
    2
  ]
}
