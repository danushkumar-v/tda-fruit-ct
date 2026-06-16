# TDA Model Explanation Visuals

These figures are a Grad-CAM-style explanation for a topological model.
Because the classifier uses persistence summaries and persistence images rather than raw CT voxels, the heatmaps live in birth/persistence space.

Dataset class counts:

browning_group
high      106
low       109
medium    101

Model feature count: 148
Persistence-image feature counts: {'H1': 64, 'H2': 64}

Generated files:

- `global_feature_importance.png`: strongest overall model drivers.
- `class_feature_drivers.png`: features that push toward or away from each browning class.
- `persistence_image_activation_H1.png` and `persistence_image_activation_H2.png`: class activation maps in persistence-image space.
- `sample_contribution_maps_H1.png` and `sample_contribution_maps_H2.png`: representative sample maps showing persistence image, class weights, and final contribution map.
- `class_probability_heatmap.png`: fitted class-probability structure.
- `grouped_cv_confusion_matrix.png`: grouped leave-one-apple-out confusion matrix.
- `representative_sample_feature_contributions.csv`: numeric per-sample feature contributions.
