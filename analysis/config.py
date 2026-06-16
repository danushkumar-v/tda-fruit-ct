"""Central configuration for the TDA apple-CT analysis pipeline.

Every path and key parameter lives here so the pipeline is reproducible and the
data can stay where it is (no large files are moved). Edit this file only if the
dataset or results directories move.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Roots
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "tda_apple_ct_group_dataset"

# Raw / processed CT volumes (kept in place; ~385 MB)
ORIGINAL_DIR = DATA_ROOT / "tda_apple_ct_all_apples_64"
ORIGINAL_VOLUMES = ORIGINAL_DIR / "processed_64"
ORIGINAL_METADATA = ORIGINAL_DIR / "metadata" / "selected_apples.csv"

AUG_DIR = DATA_ROOT / "TdaAppleCTAug64"
AUG_MAIN_VOLUMES = AUG_DIR / "augmented" / "processed_64"
AUG_MAIN_METADATA = AUG_DIR / "augmented" / "metadata" / "augmented_apples.csv"
AUG_LOW_VOLUMES = AUG_DIR / "low_augmented" / "processed_64"
AUG_LOW_METADATA = AUG_DIR / "low_augmented" / "metadata" / "augmented_low_apples.csv"
AUG_LOG = AUG_DIR / "augmented" / "metadata" / "augmentation_log.json"

# --------------------------------------------------------------------------- #
# Pre-computed experiment results (feature tables + predictions + reports)
# --------------------------------------------------------------------------- #
RESULTS_ROOT = DATA_ROOT / "results"

# The three experiments, named by the narrative role each one plays.
EXPERIMENTS = {
    # BEFORE: original 120 apples, severe class imbalance (low=109/med=8/high=3).
    "original": {
        "label": "Original (imbalanced)",
        "dir": RESULTS_ROOT / "gudhi_tda_original_all",
        "cv": "leave-one-out",
    },
    # AFTER: topology-preserving augmentation -> balanced 3 classes, same CV.
    "augmented": {
        "label": "Augmented (balanced)",
        "dir": RESULTS_ROOT / "gudhi_tda_augmented_all_classes",
        "cv": "leave-one-out",
    },
    # ROBUSTNESS: balanced augmented set, honest grouped leave-one-apple-out CV
    # (no augmented copy leaks across folds) + persistence images + confound check.
    "grouped": {
        "label": "Augmented + grouped CV",
        "dir": RESULTS_ROOT / "gudhi_tda",
        "cv": "grouped-leave-one-apple-out",
    },
}

# Richest feature table (includes persistence-image components) used for
# model-explanation / Grad-CAM-equivalent figures.
PRIMARY_FEATURES = EXPERIMENTS["grouped"]["dir"] / "q3_topology_features.csv"

# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
FIGURES_DIR = REPO_ROOT / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Canonical class order and palette used by EVERY figure for consistency.
CLASS_ORDER = ["low", "medium", "high"]
CLASS_COLORS = {"low": "#4C78A8", "medium": "#F58518", "high": "#E45756"}

# Headline numbers (sourced from the pre-computed classification reports).
HEADLINE = {
    "original_acc": 0.758,
    "augmented_acc": 0.902,
    "grouped_acc": 0.563,
    "grouped_confound_acc": 1.000,
    "grouped_confound_baseline": 0.655,
}
