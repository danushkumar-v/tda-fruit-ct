"""
run_gudhi_report_analysis_all_apples.py

Run the full GUDHI analysis on the processed all-apples dataset and create
outputs that are directly usable in the report.

Main outputs:
- tda_features_all_apples.csv
- correlations_with_browning_score.csv
- group_summary_by_browning_group.csv
- betti_curves_H1.csv
- betti_curves_H2.csv
- figures/
- diagrams/
- REPORT_NOTES.md

Recommended workflow:
1. First create the processed dataset with make_group_dataset_all_apples.py.
2. Put this script in tda-fruit-ct/scripts/.
3. Check the CONFIG paths below.
4. Run:
       python scripts/run_gudhi_report_analysis_all_apples.py

Required packages:
    pip install numpy pandas matplotlib tqdm gudhi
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
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Option 1: dataset copied into your repo under data/
DATASET_DIR = PROJECT_ROOT / "data" / "tda_apple_ct_all_apples_64"

# Option 2: uncomment and use this if your dataset stays on the D drive
# DATASET_DIR = Path(r"D:\Topological Data Analysis\TDA_Apple_CT\tda_apple_ct_all_apples_64")

RESOLUTION = 64
PROCESSED_DIR = DATASET_DIR / f"processed_{RESOLUTION}"

RESULTS_DIR = PROJECT_ROOT / "results" / "gudhi_all_apples_64"

FILTRATION_TYPE = "inverted"  # "inverted" or "normal"

PERSISTENCE_THRESHOLDS = [0.005, 0.01, 0.02, 0.05]
MAIN_THRESHOLD = 0.02

BETTI_GRID = np.linspace(0.0, 1.0, 101)

SAVE_N_EXTRA_DIAGRAMS = 3

# For debugging only. Keep as None for the final report run.
# Example: LIMIT_N_APPLES = 5
LIMIT_N_APPLES = None


# ============================================================
# HELPERS
# ============================================================

def safe_npz_value(data, key, default=None):
    if key not in data.files:
        return default
    value = data[key]
    try:
        if value.shape == ():
            return value.item()
    except Exception:
        pass
    return value


def load_volume_and_metadata(npz_path):
    data = np.load(npz_path, allow_pickle=True)

    if "volume" not in data.files:
        raise KeyError(f"'volume' not found in {npz_path.name}. Keys: {data.files}")

    volume = data["volume"].astype(np.float32)

    selected_id = str(safe_npz_value(data, "selected_id", npz_path.stem))
    apple_id_raw = str(safe_npz_value(data, "apple_id_raw", selected_id))
    browning_group = str(safe_npz_value(data, "browning_group", "unknown"))

    browning_score = safe_npz_value(data, "browning_score", np.nan)
    try:
        browning_score = float(browning_score)
    except Exception:
        browning_score = np.nan

    metadata = {
        "selected_id": selected_id,
        "apple_id_raw": apple_id_raw,
        "file": npz_path.name,
        "browning_score": browning_score,
        "browning_group": browning_group,
        "volume_shape": str(tuple(volume.shape)),
        "volume_min": float(np.min(volume)),
        "volume_max": float(np.max(volume)),
    }

    return volume, metadata


def make_filtration_values(volume):
    if FILTRATION_TYPE == "inverted":
        return 1.0 - volume
    if FILTRATION_TYPE == "normal":
        return volume
    raise ValueError("FILTRATION_TYPE must be 'inverted' or 'normal'.")


def finite_intervals(intervals):
    intervals = np.asarray(intervals, dtype=np.float32)

    if intervals.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    intervals = intervals[np.isfinite(intervals[:, 1])]
    intervals = intervals[np.isfinite(intervals[:, 0])]
    intervals = intervals[intervals[:, 1] > intervals[:, 0]]

    return intervals.astype(np.float32)


def lifetimes_from_intervals(intervals):
    intervals = finite_intervals(intervals)
    if len(intervals) == 0:
        return np.array([], dtype=np.float32)
    return (intervals[:, 1] - intervals[:, 0]).astype(np.float32)


def summarize_lifetimes(lifetimes, prefix):
    features = {}

    features[f"{prefix}_count_all"] = int(len(lifetimes))

    if len(lifetimes) == 0:
        features[f"{prefix}_total_all"] = 0.0
        features[f"{prefix}_mean_all"] = 0.0
        features[f"{prefix}_median_all"] = 0.0
        features[f"{prefix}_max_all"] = 0.0
        features[f"{prefix}_p90_all"] = 0.0
        features[f"{prefix}_p95_all"] = 0.0

        for threshold in PERSISTENCE_THRESHOLDS:
            label = str(threshold).replace(".", "p")
            features[f"{prefix}_count_ge_{label}"] = 0
            features[f"{prefix}_total_ge_{label}"] = 0.0
            features[f"{prefix}_mean_ge_{label}"] = 0.0
            features[f"{prefix}_max_ge_{label}"] = 0.0

        return features

    features[f"{prefix}_total_all"] = float(np.sum(lifetimes))
    features[f"{prefix}_mean_all"] = float(np.mean(lifetimes))
    features[f"{prefix}_median_all"] = float(np.median(lifetimes))
    features[f"{prefix}_max_all"] = float(np.max(lifetimes))
    features[f"{prefix}_p90_all"] = float(np.percentile(lifetimes, 90))
    features[f"{prefix}_p95_all"] = float(np.percentile(lifetimes, 95))

    for threshold in PERSISTENCE_THRESHOLDS:
        label = str(threshold).replace(".", "p")
        strong = lifetimes[lifetimes >= threshold]

        features[f"{prefix}_count_ge_{label}"] = int(len(strong))
        features[f"{prefix}_total_ge_{label}"] = float(np.sum(strong)) if len(strong) else 0.0
        features[f"{prefix}_mean_ge_{label}"] = float(np.mean(strong)) if len(strong) else 0.0
        features[f"{prefix}_max_ge_{label}"] = float(np.max(strong)) if len(strong) else 0.0

    return features


def betti_curve(intervals, grid):
    intervals = finite_intervals(intervals)

    if len(intervals) == 0:
        return np.zeros(len(grid), dtype=np.float32)

    births = intervals[:, 0][:, None]
    deaths = intervals[:, 1][:, None]
    t = grid[None, :]

    curve = np.sum((births <= t) & (t < deaths), axis=0)

    return curve.astype(np.float32)


def compute_gudhi_for_volume(volume):
    filtration_values = make_filtration_values(volume)

    cc = gd.CubicalComplex(top_dimensional_cells=filtration_values)

    persistence = cc.persistence(
        homology_coeff_field=2,
        min_persistence=0.0
    )

    features = {
        "filtration_type": FILTRATION_TYPE,
        "n_persistence_pairs": int(len(persistence)),
    }

    intervals_by_dim = {}
    betti_by_dim = {}

    for dim in [0, 1, 2]:
        intervals = finite_intervals(cc.persistence_intervals_in_dimension(dim))
        lifetimes = lifetimes_from_intervals(intervals)

        intervals_by_dim[dim] = intervals
        betti_by_dim[dim] = betti_curve(intervals, BETTI_GRID)

        features.update(summarize_lifetimes(lifetimes, f"H{dim}"))

    return features, persistence, intervals_by_dim, betti_by_dim


# ============================================================
# OUTPUT FUNCTIONS
# ============================================================

def save_persistence_diagram(persistence, selected_id, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    gd.plot_persistence_diagram(persistence)
    plt.title(f"Persistence diagram: {selected_id}")
    plt.tight_layout()
    plt.savefig(out_dir / f"{selected_id}_persistence_diagram.png", dpi=150)
    plt.close()


def save_basic_plots(df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    threshold_label = str(MAIN_THRESHOLD).replace(".", "p")

    important_features = [
        f"H1_count_ge_{threshold_label}",
        f"H1_total_ge_{threshold_label}",
        "H1_max_all",
        f"H2_count_ge_{threshold_label}",
        f"H2_total_ge_{threshold_label}",
        "H2_max_all",
    ]

    if "browning_score" in df.columns:
        score_counts = df["browning_score"].value_counts().sort_index()

        plt.figure(figsize=(7, 4))
        plt.bar(score_counts.index.astype(str), score_counts.values)
        plt.xlabel("Visual browning score")
        plt.ylabel("Number of apples")
        plt.title("Distribution of browning scores in analysed dataset")
        plt.tight_layout()
        plt.savefig(out_dir / "fig_01_browning_score_distribution.png", dpi=150)
        plt.close()

    for feature in important_features:
        if feature not in df.columns:
            continue

        plot_df = df[["browning_score", feature]].dropna()

        if len(plot_df) < 3:
            continue

        plt.figure(figsize=(6, 4))
        plt.scatter(plot_df["browning_score"], plot_df[feature])
        plt.xlabel("Visual browning score")
        plt.ylabel(feature)
        plt.title(f"Browning score vs {feature}")

        try:
            x = plot_df["browning_score"].values.astype(float)
            y = plot_df[feature].values.astype(float)
            coeff = np.polyfit(x, y, deg=1)
            x_line = np.linspace(np.min(x), np.max(x), 100)
            y_line = coeff[0] * x_line + coeff[1]
            plt.plot(x_line, y_line)
        except Exception:
            pass

        plt.tight_layout()
        plt.savefig(out_dir / f"scatter_browning_vs_{feature}.png", dpi=150)
        plt.close()

    for feature in important_features:
        if feature not in df.columns or "browning_group" not in df.columns:
            continue

        groups = []
        labels = []

        for group in ["low", "medium", "high"]:
            values = df.loc[df["browning_group"] == group, feature].dropna().values
            if len(values) > 0:
                groups.append(values)
                labels.append(group)

        if len(groups) >= 2:
            plt.figure(figsize=(6, 4))
            try:
                plt.boxplot(groups, tick_labels=labels)
            except TypeError:
                plt.boxplot(groups, labels=labels)
            plt.xlabel("Browning group")
            plt.ylabel(feature)
            plt.title(f"{feature} by browning group")
            plt.tight_layout()
            plt.savefig(out_dir / f"boxplot_group_vs_{feature}.png", dpi=150)
            plt.close()


def save_betti_curves(betti_rows_h1, betti_rows_h2, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    h1_df = pd.DataFrame(betti_rows_h1)
    h2_df = pd.DataFrame(betti_rows_h2)

    h1_df.to_csv(out_dir / "betti_curves_H1.csv", index=False)
    h2_df.to_csv(out_dir / "betti_curves_H2.csv", index=False)

    grid_cols = [f"t_{i:03d}" for i in range(len(BETTI_GRID))]

    for dim_name, betti_df in [("H1", h1_df), ("H2", h2_df)]:
        if betti_df.empty:
            continue

        plt.figure(figsize=(7, 4))

        for group in ["low", "medium", "high"]:
            group_df = betti_df[betti_df["browning_group"] == group]
            if len(group_df) == 0:
                continue

            mean_curve = group_df[grid_cols].mean(axis=0).values
            plt.plot(BETTI_GRID, mean_curve, label=group)

        plt.xlabel("Filtration value")
        plt.ylabel(f"Average Betti number {dim_name}")
        plt.title(f"Average {dim_name} Betti curves by browning group")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"avg_betti_curve_{dim_name}_by_group.png", dpi=150)
        plt.close()

        plt.figure(figsize=(7, 4))

        for score in sorted(betti_df["browning_score"].dropna().unique()):
            score_df = betti_df[betti_df["browning_score"] == score]
            if len(score_df) == 0:
                continue

            mean_curve = score_df[grid_cols].mean(axis=0).values
            plt.plot(BETTI_GRID, mean_curve, label=f"{score:g}")

        plt.xlabel("Filtration value")
        plt.ylabel(f"Average Betti number {dim_name}")
        plt.title(f"Average {dim_name} Betti curves by exact browning score")
        plt.legend(title="Score", fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"avg_betti_curve_{dim_name}_by_score.png", dpi=150)
        plt.close()


def save_summaries(df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if "browning_group" in df.columns:
        group_summary = df.groupby("browning_group")[numeric_cols].agg(["mean", "std", "count"])
        group_summary.to_csv(out_dir / "group_summary_by_browning_group.csv")

    if "browning_score" in df.columns:
        score_summary = df.groupby("browning_score")[numeric_cols].agg(["mean", "std", "count"])
        score_summary.to_csv(out_dir / "summary_by_exact_browning_score.csv")

    correlations = []

    for col in numeric_cols:
        if col == "browning_score":
            continue

        valid = df[["browning_score", col]].dropna()

        if len(valid) >= 3 and valid[col].std() > 0:
            pearson = valid["browning_score"].corr(valid[col], method="pearson")
            spearman = valid["browning_score"].rank().corr(valid[col].rank(), method="pearson")

            correlations.append({
                "feature": col,
                "pearson_corr_with_browning_score": pearson,
                "spearman_corr_with_browning_score": spearman,
                "n": len(valid),
            })

    corr_df = pd.DataFrame(correlations)

    if len(corr_df) > 0:
        corr_df["abs_spearman"] = corr_df["spearman_corr_with_browning_score"].abs()
        corr_df = corr_df.sort_values("abs_spearman", ascending=False)
        corr_df.to_csv(out_dir / "correlations_with_browning_score.csv", index=False)

    return corr_df


def write_report_notes(out_dir, n_files, elapsed_seconds, corr_df):
    threshold_label = str(MAIN_THRESHOLD).replace(".", "p")

    if corr_df is not None and len(corr_df) > 0:
        lines = []
        for _, row in corr_df.head(10).iterrows():
            lines.append(
                f"- {row['feature']}: Spearman = {row['spearman_corr_with_browning_score']:.3f}, "
                f"Pearson = {row['pearson_corr_with_browning_score']:.3f}"
            )
        top_corr_text = "\n".join(lines)
    else:
        top_corr_text = "No valid correlations computed."

    notes = f"""# GUDHI Analysis Report Notes

## What was run

We processed {n_files} apple CT volumes at resolution {RESOLUTION}^3.

For each apple, we constructed a cubical complex from the processed CT volume and computed persistent homology in dimensions H0, H1 and H2 using GUDHI.

The filtration type was `{FILTRATION_TYPE}`.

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

- `H1_count_ge_{threshold_label}`
- `H1_total_ge_{threshold_label}`
- `H1_max_all`
- `H2_count_ge_{threshold_label}`
- `H2_total_ge_{threshold_label}`
- `H2_max_all`

Interpretation:

- H1 features correspond to loops, tunnels or channel-like structures.
- H2 features correspond to enclosed cavities or void-like structures.
- The threshold `{MAIN_THRESHOLD}` filters out short-lived features that are likely caused by voxel-level noise.

## Betti curves

The Betti curves are useful because they show how topology changes across the filtration.

Recommended figures:

- `avg_betti_curve_H1_by_group.png`
- `avg_betti_curve_H2_by_group.png`
- `avg_betti_curve_H1_by_score.png`
- `avg_betti_curve_H2_by_score.png`

## Top correlations with browning score

{top_corr_text}

## Important limitation

The browning score distribution is imbalanced. Therefore, the browning score should mainly be interpreted as a continuous or ordinal variable rather than relying only on balanced low/medium/high classification.

Also, a topological correlation with browning does not prove causality. The analysis shows whether persistent homology captures structural differences associated with browning severity.

## Runtime

Elapsed time: {elapsed_seconds:.2f} seconds
"""
    (out_dir / "REPORT_NOTES.md").write_text(notes, encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

def main():
    start = time.time()

    print("Starting full GUDHI report analysis.")
    print(f"DATASET_DIR: {DATASET_DIR}")
    print(f"PROCESSED_DIR: {PROCESSED_DIR}")
    print(f"RESULTS_DIR: {RESULTS_DIR}")

    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory not found: {PROCESSED_DIR}\n"
            "Either copy the dataset folder into tda-fruit-ct/data/ "
            "or set DATASET_DIR to the absolute path on your D drive."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    figures_dir = RESULTS_DIR / "figures"
    diagrams_dir = RESULTS_DIR / "diagrams"
    figures_dir.mkdir(parents=True, exist_ok=True)
    diagrams_dir.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(PROCESSED_DIR.glob("*.npz"))

    if LIMIT_N_APPLES is not None:
        npz_files = npz_files[:int(LIMIT_N_APPLES)]

    if len(npz_files) == 0:
        raise FileNotFoundError(f"No .npz files found in {PROCESSED_DIR}")

    print(f"Found {len(npz_files)} apple volumes.")

    test_volume = np.random.rand(8, 8, 8).astype(np.float32)
    test_cc = gd.CubicalComplex(top_dimensional_cells=test_volume)
    test_pers = test_cc.persistence()
    print(f"GUDHI sanity check successful. Test pairs: {len(test_pers)}")

    feature_rows = []
    betti_rows_h1 = []
    betti_rows_h2 = []
    timings = []

    saved_groups = set()
    extra_saved = 0
    grid_cols = [f"t_{i:03d}" for i in range(len(BETTI_GRID))]

    for npz_path in tqdm(npz_files, desc="Running GUDHI on apples"):
        apple_start = time.time()

        try:
            volume, metadata = load_volume_and_metadata(npz_path)

            if tuple(volume.shape) != (RESOLUTION, RESOLUTION, RESOLUTION):
                warnings.warn(
                    f"{npz_path.name} has shape {volume.shape}, expected "
                    f"({RESOLUTION}, {RESOLUTION}, {RESOLUTION}). Continuing."
                )

            features, persistence, intervals_by_dim, betti_by_dim = compute_gudhi_for_volume(volume)

            row = {}
            row.update(metadata)
            row.update(features)
            feature_rows.append(row)

            base_betti_meta = {
                "selected_id": metadata["selected_id"],
                "apple_id_raw": metadata["apple_id_raw"],
                "file": metadata["file"],
                "browning_score": metadata["browning_score"],
                "browning_group": metadata["browning_group"],
            }

            h1_row = dict(base_betti_meta)
            h1_row.update({col: float(val) for col, val in zip(grid_cols, betti_by_dim[1])})
            betti_rows_h1.append(h1_row)

            h2_row = dict(base_betti_meta)
            h2_row.update({col: float(val) for col, val in zip(grid_cols, betti_by_dim[2])})
            betti_rows_h2.append(h2_row)

            group = metadata["browning_group"]
            save_this = False

            if group not in saved_groups and group in ["low", "medium", "high"]:
                save_this = True
                saved_groups.add(group)
            elif extra_saved < SAVE_N_EXTRA_DIAGRAMS:
                save_this = True
                extra_saved += 1

            if save_this:
                save_persistence_diagram(
                    persistence=persistence,
                    selected_id=metadata["selected_id"],
                    out_dir=diagrams_dir,
                )

            timings.append({
                "selected_id": metadata["selected_id"],
                "file": npz_path.name,
                "seconds": time.time() - apple_start,
            })

        except Exception as e:
            print(f"\nERROR for {npz_path.name}: {e}")
            feature_rows.append({
                "file": npz_path.name,
                "error": str(e),
            })

    features_df = pd.DataFrame(feature_rows)
    features_path = RESULTS_DIR / "tda_features_all_apples.csv"
    features_df.to_csv(features_path, index=False)

    pd.DataFrame(timings).to_csv(RESULTS_DIR / "runtime_per_apple.csv", index=False)

    corr_df = save_summaries(features_df, RESULTS_DIR)
    save_basic_plots(features_df, figures_dir)
    save_betti_curves(betti_rows_h1, betti_rows_h2, RESULTS_DIR)

    elapsed = time.time() - start

    config = {
        "dataset_dir": str(DATASET_DIR),
        "processed_dir": str(PROCESSED_DIR),
        "results_dir": str(RESULTS_DIR),
        "resolution": RESOLUTION,
        "filtration_type": FILTRATION_TYPE,
        "persistence_thresholds": PERSISTENCE_THRESHOLDS,
        "main_threshold": MAIN_THRESHOLD,
        "betti_grid_points": len(BETTI_GRID),
        "n_files": len(npz_files),
        "elapsed_seconds": elapsed,
    }

    with open(RESULTS_DIR / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    write_report_notes(RESULTS_DIR, len(npz_files), elapsed, corr_df)

    print("\nDone.")
    print(f"Feature table: {features_path}")
    print(f"Figures: {figures_dir}")
    print(f"Diagrams: {diagrams_dir}")
    print(f"Report notes: {RESULTS_DIR / 'REPORT_NOTES.md'}")
    print(f"Runtime: {elapsed:.2f} seconds")

    if "browning_score" in features_df.columns:
        print("\nBrowning score counts:")
        print(features_df["browning_score"].value_counts().sort_index())

    threshold_label = str(MAIN_THRESHOLD).replace(".", "p")
    preview_cols = [
        "selected_id",
        "browning_score",
        "browning_group",
        f"H1_count_ge_{threshold_label}",
        f"H1_total_ge_{threshold_label}",
        f"H2_count_ge_{threshold_label}",
        f"H2_total_ge_{threshold_label}",
    ]
    preview_cols = [c for c in preview_cols if c in features_df.columns]

    print("\nPreview:")
    print(features_df[preview_cols].head())


if __name__ == "__main__":
    main()
