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
| H1_features | -0.6498 | 9.821e-16 | Feature tends to decrease as browning score increases. |
| H2_betti_at_threshold | 0.6444 | 2.001e-15 | Feature tends to increase as browning score increases. |
| H2_features | -0.6271 | 1.808e-14 | Feature tends to decrease as browning score increases. |
| H2_mean_lifetime | 0.5704 | 1.04e-11 | Feature tends to increase as browning score increases. |
| std_intensity | -0.5411 | 1.767e-10 | Feature tends to decrease as browning score increases. |

Saved ripeness group classification report. Leave-one-out accuracy: 0.758.

Strongest low/medium/high browning group differences:

| topological_feature | group_difference_statistic | p_value |
| --- | --- | --- |
| H1_features | 16.59 | 0.0002499 |
| H2_betti_at_threshold | 15.41 | 0.0004504 |
| H2_features | 15.28 | 0.0004807 |
| H2_mean_lifetime | 13.15 | 0.001396 |
| std_intensity | 12.91 | 0.001576 |

Configuration:
{
  "data_dir": "tda_apple_ct_all_apples_64\\processed_64",
  "metadata": "tda_apple_ct_all_apples_64\\metadata\\selected_apples.csv",
  "max_size": 64,
  "max_dimension": 2,
  "persistence_cutoff": 0.05,
  "intensity_threshold": 0.5,
  "note": "Original all-apples baseline; no augmented samples."
}
