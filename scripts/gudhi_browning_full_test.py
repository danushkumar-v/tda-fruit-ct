"""
gudhi_browning_full_test.py

Full GUDHI test pipeline for the TDA apple CT browning project.

Purpose:
1. Check that GUDHI works.
2. Load all processed apple .npz volumes from processed_64 or processed_128.
3. Compute cubical persistent homology per apple.
4. Extract H1 and H2 summary features.
5. Save:
   - tda_features.csv
   - persistence diagrams for a few apples
   - simple plots against browning score
   - a short run summary

Recommended:
- First run this on processed_64.
- If processed_64 does not exist yet, the script can fall back to processed_128.

Required packages:
    pip install numpy pandas matplotlib tqdm gudhi

Run:
    python gudhi_browning_full_test.py
"""

from pathlib import Path
import json
import time
import warnings

import gudhi as gd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# CONFIG: CHANGE ONLY IF NEEDED
# ============================================================

# If this script is inside: tda-fruit-ct/scripts/
# then PROJECT_ROOT becomes: tda-fruit-ct/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "data" / "tda_apple_ct_group_dataset"

# Recommended first choice. The script will use processed_64 if it exists.
PREFERRED_RESOLUTION = 64

# If processed_64 does not exist yet, allow fallback to processed_128.
ALLOW_FALLBACK_TO_128 = True

# GUDHI filtration choice:
# "inverted" means filtration_values = 1 - volume.
# This is usually more useful if high CT intensity corresponds to fruit tissue,
# because the denser tissue enters earlier in the filtration.
FILTRATION_TYPE = "inverted"  # options: "inverted" or "normal"

# Persistence thresholds used for feature summaries.
# 0.02 is the main threshold, but we save multiple thresholds to inspect robustness.
PERSISTENCE_THRESHOLDS = [0.005, 0.01, 0.02, 0.05]

# Main threshold used in plots.
MAIN_THRESHOLD = 0.02

# Save diagrams only for a few apples, otherwise the folder becomes too large.
SAVE_N_DIAGRAMS = 6

# Maximum homology dimension needed.
# For this project:
# H0 = connected components
# H1 = tunnels/channels
# H2 = cavities/voids
MAX_DIMENSION = 2

# Output folder
RESULTS_DIR = PROJECT_ROOT / "results" / "gudhi_browning_test"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_processed_dir():
    """Find the processed data folder."""
    preferred = DATASET_DIR / f"processed_{PREFERRED_RESOLUTION}"

    if preferred.exists():
        return preferred, PREFERRED_RESOLUTION

    fallback = DATASET_DIR / "processed_128"

    if ALLOW_FALLBACK_TO_128 and fallback.exists():
        print("WARNING: processed_64 was not found. Falling back to processed_128.")
        print("For the final pipeline, processed_64 is recommended first.")
        return fallback, 128

    raise FileNotFoundError(
        f"Could not find {preferred}. "
        f"Also checked fallback {fallback}. "
        "Create processed_64 files first or change PREFERRED_RESOLUTION."
    )


def run_gudhi_sanity_check():
    """Small random-volume test to verify GUDHI installation."""
    print("\nRunning GUDHI sanity check...")
    volume = np.random.rand(16, 16, 16).astype(np.float32)

    cc = gd.CubicalComplex(top_dimensional_cells=volume)
    persistence = cc.persistence(homology_coeff_field=2, min_persistence=0.0)

    h1 = cc.persistence_intervals_in_dimension(1)
    h2 = cc.persistence_intervals_in_dimension(2)

    print("GUDHI works.")
    print("Random test persistence pairs:", len(persistence))
    print("Random test H1 intervals:", h1.shape)
    print("Random test H2 intervals:", h2.shape)


def safe_get_npz_value(data, key, default=None):
    """Read metadata from npz safely."""
    if key not in data.files:
        return default

    value = data[key]

    try:
        if value.shape == ():
            return value.item()
    except AttributeError:
        pass

    return value


def load_volume_and_metadata(npz_path):
    """Load one .npz apple file."""
    data = np.load(npz_path, allow_pickle=True)

    if "volume" not in data.files:
        raise KeyError(f"'volume' key not found in {npz_path.name}. Available keys: {data.files}")

    volume = data["volume"].astype(np.float32)

    selected_id = safe_get_npz_value(data, "selected_id", npz_path.stem)
    apple_id_raw = safe_get_npz_value(data, "apple_id_raw", selected_id)
    browning_score = safe_get_npz_value(data, "browning_score", np.nan)
    browning_group = safe_get_npz_value(data, "browning_group", "unknown")

    selected_id = str(selected_id)
    apple_id_raw = str(apple_id_raw)
    browning_group = str(browning_group)

    try:
        browning_score = float(browning_score)
    except Exception:
        browning_score = np.nan

    return volume, {
        "selected_id": selected_id,
        "apple_id_raw": apple_id_raw,
        "browning_score": browning_score,
        "browning_group": browning_group,
        "file": npz_path.name,
    }


def make_filtration_values(volume):
    """Create filtration values for the cubical complex."""
    if FILTRATION_TYPE == "inverted":
        return 1.0 - volume
    if FILTRATION_TYPE == "normal":
        return volume

    raise ValueError("FILTRATION_TYPE must be 'inverted' or 'normal'.")


def finite_lifetimes(intervals):
    """Convert persistence intervals into finite lifetimes."""
    intervals = np.asarray(intervals)

    if intervals.size == 0:
        return np.array([], dtype=np.float32)

    intervals = intervals[np.isfinite(intervals[:, 1])]

    if len(intervals) == 0:
        return np.array([], dtype=np.float32)

    lifetimes = intervals[:, 1] - intervals[:, 0]
    lifetimes = lifetimes[np.isfinite(lifetimes)]
    lifetimes = lifetimes[lifetimes > 0]

    return lifetimes.astype(np.float32)


def summarize_lifetimes(lifetimes, prefix):
    """Summarize persistence lifetimes for one homology dimension."""
    features = {}

    features[f"{prefix}_count_all"] = int(len(lifetimes))

    if len(lifetimes) == 0:
        features[f"{prefix}_total_persistence_all"] = 0.0
        features[f"{prefix}_mean_persistence_all"] = 0.0
        features[f"{prefix}_max_persistence_all"] = 0.0
        features[f"{prefix}_median_persistence_all"] = 0.0
        features[f"{prefix}_p90_persistence_all"] = 0.0
        features[f"{prefix}_p95_persistence_all"] = 0.0

        for threshold in PERSISTENCE_THRESHOLDS:
            t = str(threshold).replace(".", "p")
            features[f"{prefix}_count_ge_{t}"] = 0
            features[f"{prefix}_total_ge_{t}"] = 0.0
            features[f"{prefix}_mean_ge_{t}"] = 0.0
            features[f"{prefix}_max_ge_{t}"] = 0.0

        return features

    features[f"{prefix}_total_persistence_all"] = float(np.sum(lifetimes))
    features[f"{prefix}_mean_persistence_all"] = float(np.mean(lifetimes))
    features[f"{prefix}_max_persistence_all"] = float(np.max(lifetimes))
    features[f"{prefix}_median_persistence_all"] = float(np.median(lifetimes))
    features[f"{prefix}_p90_persistence_all"] = float(np.percentile(lifetimes, 90))
    features[f"{prefix}_p95_persistence_all"] = float(np.percentile(lifetimes, 95))

    for threshold in PERSISTENCE_THRESHOLDS:
        t = str(threshold).replace(".", "p")
        strong = lifetimes[lifetimes >= threshold]

        features[f"{prefix}_count_ge_{t}"] = int(len(strong))
        features[f"{prefix}_total_ge_{t}"] = float(np.sum(strong)) if len(strong) else 0.0
        features[f"{prefix}_mean_ge_{t}"] = float(np.mean(strong)) if len(strong) else 0.0
        features[f"{prefix}_max_ge_{t}"] = float(np.max(strong)) if len(strong) else 0.0

    return features


def compute_features_for_volume(volume):
    """Run GUDHI and summarize H0, H1, H2 features."""
    filtration_values = make_filtration_values(volume)

    cc = gd.CubicalComplex(top_dimensional_cells=filtration_values)

    # min_persistence=0 keeps all intervals, so we can choose thresholds afterwards.
    persistence = cc.persistence(
        homology_coeff_field=2,
        min_persistence=0.0
    )

    features = {
        "volume_shape": str(tuple(volume.shape)),
        "volume_min": float(np.min(volume)),
        "volume_max": float(np.max(volume)),
        "filtration_type": FILTRATION_TYPE,
        "n_persistence_pairs": int(len(persistence)),
    }

    # H0 is included but H1/H2 are most relevant for this project.
    for dim in range(MAX_DIMENSION + 1):
        intervals = cc.persistence_intervals_in_dimension(dim)
        lifetimes = finite_lifetimes(intervals)
        features.update(summarize_lifetimes(lifetimes, f"H{dim}"))

    return features, persistence


def save_persistence_diagram(persistence, selected_id, out_dir):
    """Save a persistence diagram image."""
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    gd.plot_persistence_diagram(persistence)
    plt.title(f"Persistence diagram: {selected_id}")
    plt.tight_layout()
    plt.savefig(out_dir / f"{selected_id}_diagram.png", dpi=150)
    plt.close()


def save_feature_plots(df, out_dir):
    """Create simple plots comparing TDA features with browning score."""
    out_dir.mkdir(parents=True, exist_ok=True)

    threshold_label = str(MAIN_THRESHOLD).replace(".", "p")

    candidate_features = [
        f"H1_count_ge_{threshold_label}",
        f"H1_total_ge_{threshold_label}",
        "H1_max_persistence_all",
        f"H2_count_ge_{threshold_label}",
        f"H2_total_ge_{threshold_label}",
        "H2_max_persistence_all",
    ]

    existing_features = [f for f in candidate_features if f in df.columns]

    for feature in existing_features:
        # Scatter plot: browning score vs feature
        plot_df = df.dropna(subset=["browning_score", feature])

        if len(plot_df) > 0:
            plt.figure(figsize=(6, 4))
            plt.scatter(plot_df["browning_score"], plot_df[feature])
            plt.xlabel("Browning score")
            plt.ylabel(feature)
            plt.title(f"Browning score vs {feature}")
            plt.tight_layout()
            plt.savefig(out_dir / f"scatter_browning_vs_{feature}.png", dpi=150)
            plt.close()

        # Boxplot by browning group
        if "browning_group" in df.columns:
            groups = []
            labels = []

            for group in ["low", "medium", "high", "unknown"]:
                values = df.loc[df["browning_group"] == group, feature].dropna().values
                if len(values) > 0:
                    groups.append(values)
                    labels.append(group)

            if len(groups) >= 2:
                plt.figure(figsize=(6, 4))
                plt.boxplot(groups, labels=labels)
                plt.xlabel("Browning group")
                plt.ylabel(feature)
                plt.title(f"{feature} by browning group")
                plt.tight_layout()
                plt.savefig(out_dir / f"boxplot_group_vs_{feature}.png", dpi=150)
                plt.close()


def save_group_summary(df, out_dir):
    """Save group-level averages for quick interpretation."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if "browning_group" in df.columns and len(numeric_cols) > 0:
        group_summary = df.groupby("browning_group")[numeric_cols].agg(["mean", "std", "count"])
        group_summary.to_csv(out_dir / "group_summary_by_browning_group.csv")

    # Simple correlations with browning score
    if "browning_score" in df.columns:
        correlations = []

        for col in numeric_cols:
            if col == "browning_score":
                continue

            valid = df[["browning_score", col]].dropna()

            if len(valid) >= 3 and valid[col].std() > 0:
                corr = valid["browning_score"].corr(valid[col])
                correlations.append({
                    "feature": col,
                    "pearson_corr_with_browning_score": corr,
                    "n": len(valid),
                })

        corr_df = pd.DataFrame(correlations)
        if len(corr_df) > 0:
            corr_df = corr_df.sort_values(
                "pearson_corr_with_browning_score",
                key=lambda s: s.abs(),
                ascending=False
            )
        corr_df.to_csv(out_dir / "feature_correlations_with_browning_score.csv", index=False)


def write_run_summary(out_dir, processed_dir, resolution, n_files, elapsed_seconds):
    """Write a short markdown summary of the run."""
    thresholds_text = "\n".join([f"- {t}" for t in PERSISTENCE_THRESHOLDS])

    summary = f"""# GUDHI Browning Test Summary

## Input

- Processed directory: `{processed_dir}`
- Resolution: `{resolution}^3`
- Number of apple files processed: {n_files}
- Filtration type: `{FILTRATION_TYPE}`

## Method

For each apple, the script loads the processed 3D CT volume from `.npz`.
It then constructs a GUDHI cubical complex using the selected filtration.
Persistent homology is computed in dimensions H0, H1, and H2.

The main analysis should focus on:

- H1: tunnels or channel-like structures
- H2: enclosed cavities or void-like structures

## Persistence thresholds

The script saves features for these thresholds:

{thresholds_text}

The main threshold for the first plots is:

- {MAIN_THRESHOLD}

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

- Elapsed time: {elapsed_seconds:.2f} seconds
"""
    (out_dir / "RUN_SUMMARY.md").write_text(summary, encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting full GUDHI browning test.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset dir: {DATASET_DIR}")
    print(f"Results dir: {RESULTS_DIR}")

    run_gudhi_sanity_check()

    processed_dir, resolution = find_processed_dir()
    npz_files = sorted(processed_dir.glob("*.npz"))

    if len(npz_files) == 0:
        raise FileNotFoundError(f"No .npz files found in {processed_dir}")

    print(f"\nUsing processed directory: {processed_dir}")
    print(f"Found {len(npz_files)} apple files.")
    print(f"Resolution: {resolution}^3")
    print(f"Filtration type: {FILTRATION_TYPE}")

    rows = []
    timings = []

    diagrams_dir = RESULTS_DIR / "diagrams"

    for i, npz_path in enumerate(tqdm(npz_files, desc="Processing apples with GUDHI")):
        apple_start = time.time()

        try:
            volume, metadata = load_volume_and_metadata(npz_path)

            if tuple(volume.shape) != (resolution, resolution, resolution):
                warnings.warn(
                    f"{npz_path.name} has shape {volume.shape}, expected "
                    f"({resolution}, {resolution}, {resolution}). Continuing anyway."
                )

            features, persistence = compute_features_for_volume(volume)

            row = {}
            row.update(metadata)
            row.update(features)

            rows.append(row)

            if i < SAVE_N_DIAGRAMS:
                save_persistence_diagram(
                    persistence=persistence,
                    selected_id=metadata["selected_id"],
                    out_dir=diagrams_dir,
                )

            apple_elapsed = time.time() - apple_start
            timings.append({
                "selected_id": metadata["selected_id"],
                "file": npz_path.name,
                "seconds": apple_elapsed,
            })

        except Exception as e:
            print(f"\nERROR while processing {npz_path.name}: {e}")
            rows.append({
                "file": npz_path.name,
                "error": str(e),
            })

    df = pd.DataFrame(rows)
    features_path = RESULTS_DIR / "tda_features.csv"
    df.to_csv(features_path, index=False)

    timings_df = pd.DataFrame(timings)
    timings_df.to_csv(RESULTS_DIR / "runtime_per_apple.csv", index=False)

    save_group_summary(df, RESULTS_DIR)
    save_feature_plots(df, RESULTS_DIR / "plots")

    elapsed_seconds = time.time() - start_time
    write_run_summary(
        out_dir=RESULTS_DIR,
        processed_dir=processed_dir,
        resolution=resolution,
        n_files=len(npz_files),
        elapsed_seconds=elapsed_seconds,
    )

    config = {
        "project_root": str(PROJECT_ROOT),
        "dataset_dir": str(DATASET_DIR),
        "processed_dir": str(processed_dir),
        "resolution": resolution,
        "filtration_type": FILTRATION_TYPE,
        "persistence_thresholds": PERSISTENCE_THRESHOLDS,
        "main_threshold": MAIN_THRESHOLD,
        "save_n_diagrams": SAVE_N_DIAGRAMS,
        "elapsed_seconds": elapsed_seconds,
    }

    with open(RESULTS_DIR / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\nDone.")
    print(f"Saved feature table to: {features_path}")
    print(f"Saved plots to: {RESULTS_DIR / 'plots'}")
    print(f"Saved diagrams to: {diagrams_dir}")
    print(f"Runtime: {elapsed_seconds:.2f} seconds")

    if "browning_group" in df.columns:
        print("\nProcessed apples by browning group:")
        print(df["browning_group"].value_counts(dropna=False))

    threshold_label = str(MAIN_THRESHOLD).replace(".", "p")
    key_cols = [
        "selected_id",
        "browning_score",
        "browning_group",
        f"H1_count_ge_{threshold_label}",
        f"H1_total_ge_{threshold_label}",
        f"H2_count_ge_{threshold_label}",
        f"H2_total_ge_{threshold_label}",
    ]

    existing_key_cols = [c for c in key_cols if c in df.columns]
    print("\nPreview of main output:")
    print(df[existing_key_cols].head())


if __name__ == "__main__":
    main()
