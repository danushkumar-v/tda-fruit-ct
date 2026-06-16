# Q3 Ripeness/Browning Results

**Research question:** Can topological features indicate maturity or ripeness?

**Method:** Cubical persistent homology was computed on each 3D CT volume using GUDHI. The resulting H0, H1, and H2 summaries were compared with `browning_score` and `browning_group`.

**Main graph:** `visual_q3_ripeness.png`
**Correlation results:** `ripeness_browning_correlation_results.csv`
**Group comparison results:** `ripeness_group_difference_results.csv`
**Group summary:** `ripeness_group_summary.csv`

Strongest ripeness/browning associations:

| topological_feature | correlation_with_browning_score | p_value | interpretation |
| --- | --- | --- | --- |
| H2_mean_lifetime | 0.6953 | 5.92e-47 | Feature tends to increase as browning score increases. |
| H1_mean_lifetime | 0.6861 | 2.697e-45 | Feature tends to increase as browning score increases. |
| H2_total_lifetime | 0.6773 | 9.175e-44 | Feature tends to increase as browning score increases. |
| H2_persistent_features | 0.6733 | 4.347e-43 | Feature tends to increase as browning score increases. |
| H1_max_lifetime | 0.6724 | 6.335e-43 | Feature tends to increase as browning score increases. |

Saved ripeness group classification report. Leave-one-out accuracy: 0.902.

Strongest low/medium/high browning group differences:

| topological_feature | group_difference_statistic | p_value |
| --- | --- | --- |
| H0_total_lifetime | 214.3 | 2.939e-47 |
| H1_total_lifetime | 213.3 | 4.787e-47 |
| H2_total_lifetime | 212.6 | 6.881e-47 |
| H2_mean_lifetime | 209.7 | 2.933e-46 |
| H1_mean_lifetime | 206.7 | 1.303e-45 |

Configuration:
{
  "data_dir": "C:\\Users\\aksha\\Downloads\\tda_apple_ct_group_dataset\\TdaAppleCTAug64\\augmented\\processed_64",
  "metadata": "C:\\Users\\aksha\\Downloads\\tda_apple_ct_group_dataset\\TdaAppleCTAug64\\augmented\\metadata\\augmented_apples.csv",
  "low_data_dir": "TdaAppleCTAug64\\low_augmented\\processed_64",
  "low_metadata": "TdaAppleCTAug64\\low_augmented\\metadata\\augmented_low_apples.csv",
  "low_group": "low",
  "max_size": 64,
  "max_dimension": 2,
  "persistence_cutoff": 0.05,
  "intensity_threshold": 0.5
}
