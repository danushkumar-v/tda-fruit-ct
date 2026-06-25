"""
Run the Q3 ripeness/browning analysis with GUDHI cubical persistent homology.

This script only answers:
    Research Question 3: Can topological features indicate maturity/ripeness?

Example:
    python scripts/gudhi_tda_research_questions.py --max-size 64

By default this combines:
    - augmented medium/high samples from TdaAppleCTAug64/augmented
    - augmented low-browning samples from TdaAppleCTAug64/low_augmented
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import gudhi as gd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.transform import resize
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "TdaAppleCTAug64" / "augmented"
DEFAULT_DATA_DIR = DEFAULT_DATASET_DIR / "processed_64"
DEFAULT_METADATA = DEFAULT_DATASET_DIR / "metadata" / "augmented_apples.csv"
DEFAULT_LOW_DATASET_DIR = ROOT / "TdaAppleCTAug64" / "low_augmented"
DEFAULT_LOW_DATA_DIR = DEFAULT_LOW_DATASET_DIR / "processed_64"
DEFAULT_LOW_METADATA = DEFAULT_LOW_DATASET_DIR / "metadata" / "augmented_low_apples.csv"
DEFAULT_OUT_DIR = ROOT / "results" / "gudhi_tda"


def scalar_from_npz(value):
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    return arr.tolist()


def selected_id_from_path(path: Path) -> str:
    match = re.match(r"(.+)_(?:64|128)\.npz$", path.name)
    return match.group(1) if match else path.stem


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path)
    metadata["selected_id"] = metadata["selected_id"].astype(str)
    return metadata


def paths_for_metadata_ids(data_dir: Path, selected_ids: set[str]) -> list[Path]:
    paths = []
    for path in sorted(data_dir.glob("*.npz")):
        if selected_id_from_path(path) in selected_ids:
            paths.append(path)
    return paths


def load_volume(path: Path, max_size: int | None) -> tuple[np.ndarray, dict]:
    data = np.load(path, allow_pickle=True)
    volume = data["volume"].astype(np.float32)
    meta = {key: scalar_from_npz(data[key]) for key in data.files if key != "volume"}
    meta.setdefault("selected_id", selected_id_from_path(path))

    if max_size is not None and max(volume.shape) > max_size:
        scale = max_size / max(volume.shape)
        new_shape = tuple(max(8, int(round(dim * scale))) for dim in volume.shape)
        volume = resize(
            volume,
            new_shape,
            order=1,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)

    return volume, meta


def make_filtration(volume: np.ndarray) -> np.ndarray:
    # GUDHI computes sublevel sets. 1 - intensity adds denser tissue first,
    # then lower-density regions, which is useful for tracking structural change.
    return 1.0 - volume


def finite_lifetimes(intervals: np.ndarray) -> np.ndarray:
    if intervals.size == 0:
        return np.array([], dtype=np.float64)
    finite = np.isfinite(intervals[:, 1])
    return intervals[finite, 1] - intervals[finite, 0]


def betti_at(intervals: np.ndarray, threshold: float) -> int:
    if intervals.size == 0:
        return 0
    births = intervals[:, 0]
    deaths = intervals[:, 1]
    alive = (births <= threshold) & ((threshold < deaths) | np.isinf(deaths))
    return int(np.sum(alive))


def summarize_dimension(
    intervals: np.ndarray,
    dim: int,
    persistence_cutoff: float,
    betti_threshold: float,
) -> dict:
    lifetimes = finite_lifetimes(intervals)
    persistent = lifetimes[lifetimes >= persistence_cutoff]

    return {
        f"H{dim}_features": int(len(intervals)),
        f"H{dim}_persistent_features": int(len(persistent)),
        f"H{dim}_mean_lifetime": float(np.mean(lifetimes)) if len(lifetimes) else 0.0,
        f"H{dim}_max_lifetime": float(np.max(lifetimes)) if len(lifetimes) else 0.0,
        f"H{dim}_total_lifetime": float(np.sum(lifetimes)) if len(lifetimes) else 0.0,
        f"H{dim}_betti_at_threshold": betti_at(intervals, betti_threshold),
    }


def persistence_image_vector(
    intervals: np.ndarray,
    pi_transformer,
) -> np.ndarray:
    # Vectorize a persistence diagram into a small fixed-length descriptor.
    # This keeps far more of the diagram's structure than scalar summaries
    # (counts/lifetimes) and is the standard way to feed persistence into ML.
    if intervals.size == 0:
        finite = np.empty((0, 2), dtype=np.float64)
    else:
        mask = np.isfinite(intervals[:, 1])
        finite = intervals[mask]
    return pi_transformer.transform([finite])[0]


def compute_topology_features(
    volume: np.ndarray,
    max_dimension: int,
    persistence_cutoff: float,
    intensity_threshold: float,
    pi_transformer=None,
    pi_dims: tuple[int, ...] = (1, 2),
) -> dict:
    filtration = make_filtration(volume)
    cubical = gd.CubicalComplex(
        dimensions=filtration.shape,
        top_dimensional_cells=filtration.ravel(order="C"),
    )
    cubical.persistence(homology_coeff_field=2, min_persistence=0.0)

    features = {
        "volume_shape": "x".join(str(x) for x in volume.shape),
        "mean_intensity": float(np.mean(volume)),
        "std_intensity": float(np.std(volume)),
    }
    betti_filtration_threshold = 1.0 - intensity_threshold
    for dim in range(max_dimension + 1):
        intervals = cubical.persistence_intervals_in_dimension(dim)
        features.update(
            summarize_dimension(
                intervals=intervals,
                dim=dim,
                persistence_cutoff=persistence_cutoff,
                betti_threshold=betti_filtration_threshold,
            )
        )
        if pi_transformer is not None and dim in pi_dims:
            pi_vec = persistence_image_vector(intervals, pi_transformer)
            for k, value in enumerate(pi_vec):
                features[f"H{dim}_pi_{k:02d}"] = float(value)
    return features


def extract_features(args: argparse.Namespace) -> pd.DataFrame:
    metadata = load_metadata(Path(args.metadata))
    metadata_parts = [metadata]
    rows = []
    files = sorted(Path(args.data_dir).glob("*.npz"))
    low_files: list[Path] = []
    if not files:
        raise FileNotFoundError(f"No .npz volumes found in {args.data_dir}")

    if args.low_data_dir and args.low_metadata:
        low_metadata = load_metadata(Path(args.low_metadata))
        low_metadata = low_metadata[
            low_metadata["browning_group"].astype(str).str.lower() == args.low_group.lower()
        ].copy()
        low_ids = set(low_metadata["selected_id"])
        low_files = paths_for_metadata_ids(Path(args.low_data_dir), low_ids)
        if not low_files:
            raise FileNotFoundError(
                f"No low-browning .npz volumes found in {args.low_data_dir} "
                f"for metadata IDs from {args.low_metadata}"
            )
        files.extend(low_files)
        metadata_parts.append(low_metadata)

    metadata = (
        pd.concat(metadata_parts, ignore_index=True)
        .drop_duplicates(subset=["selected_id"], keep="first")
    )

    low_file_names = {p.name for p in low_files}

    # One shared persistence-image transformer so every diagram is mapped onto the
    # same grid. Filtration values lie in [0, 1] (volume is intensity-normalized),
    # so birth/persistence also lie in [0, 1]. Small resolution keeps this light.
    pi_transformer = None
    pi_dims = tuple(d for d in args.pi_dims if d <= args.max_dimension)
    if args.pi_resolution > 0 and pi_dims:
        from gudhi.representations import PersistenceImage

        res = int(args.pi_resolution)
        pi_transformer = PersistenceImage(
            bandwidth=args.pi_bandwidth,
            resolution=[res, res],
            im_range=[0.0, 1.0, 0.0, 1.0],
        )
        # Fit once with the fixed range so the grid is identical for every diagram
        # (fit also initializes internal range state required before transform).
        pi_transformer.fit([np.empty((0, 2), dtype=np.float64)])

    for path in tqdm(files, desc="Computing Q3 topology features"):
        volume, npz_meta = load_volume(path, args.max_size)
        selected_id = str(npz_meta.get("selected_id", selected_id_from_path(path)))
        # source_dataset records where the volume came from so we can later check
        # whether the classifier is keying on browning or merely on dataset origin.
        source_dataset = "low_supplemental" if path.name in low_file_names else "augmented_main"
        # source_apple strips augmentation suffixes so all augmented copies of one
        # physical apple share a group key (prevents train/test leakage in CV).
        source_apple = re.sub(r"_(aug|augment|copy|rot|flip)\d*$", "", selected_id, flags=re.IGNORECASE)
        row = {
            "file": path.name,
            "selected_id": selected_id,
            "source_dataset": source_dataset,
            "source_apple": source_apple,
        }
        row.update({key: value for key, value in npz_meta.items() if key != "selected_id"})
        row.update(
            compute_topology_features(
                volume=volume,
                max_dimension=args.max_dimension,
                persistence_cutoff=args.persistence_cutoff,
                intensity_threshold=args.intensity_threshold,
                pi_transformer=pi_transformer,
                pi_dims=pi_dims,
            )
        )
        rows.append(row)

    features = pd.DataFrame(rows)
    features = features.merge(metadata, on="selected_id", how="left", suffixes=("", "_metadata"))
    return features


def scalar_summary_columns(features: pd.DataFrame, include_intensity: bool = True) -> list[str]:
    # Interpretable per-diagram scalars only (counts, lifetimes, Betti); excludes
    # persistence-image components, which are not individually meaningful.
    return [
        col
        for col in topology_feature_columns(features, include_intensity=include_intensity)
        if "_pi_" not in col
    ]


def topology_feature_columns(features: pd.DataFrame, include_intensity: bool = True) -> list[str]:
    prefixes = ("H0_", "H1_", "H2_", "H3_")
    intensity = {"mean_intensity", "std_intensity"}
    allowed = intensity if include_intensity else set()
    return [
        col
        for col in features.columns
        if pd.api.types.is_numeric_dtype(features[col])
        and (col.startswith(prefixes) or col in allowed)
    ]


def markdown_table(frame: pd.DataFrame) -> str:
    table = frame.copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda value: f"{value:.4g}")
    rows = ["| " + " | ".join(table.columns) + " |"]
    rows.append("| " + " | ".join("---" for _ in table.columns) + " |")
    for _, row in table.iterrows():
        rows.append("| " + " | ".join(str(row[col]) for col in table.columns) + " |")
    return "\n".join(rows)


def _build_model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def _grouped_cv_accuracy(x, y, groups):
    # Group-aware cross-validation: every fold leaves out ALL volumes belonging to
    # one physical apple, so augmented copies never straddle train/test. This is the
    # honest estimate; a plain leave-one-out would leak and inflate accuracy.
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return None
    preds = cross_val_predict(_build_model(), x, y, cv=LeaveOneGroupOut(), groups=groups)
    return {
        "preds": preds,
        "accuracy": accuracy_score(y, preds),
        "report": classification_report(y, preds, zero_division=0),
        "n_groups": int(n_groups),
    }


def run_leave_one_out_classification(features: pd.DataFrame, out_dir: Path) -> str:
    import numpy as np

    data = features.dropna(subset=["browning_group"]).copy()
    y = data["browning_group"].astype(str)

    if y.nunique() < 2 or y.value_counts().min() < 2:
        return "Skipped classification: browning groups do not have enough samples."

    # Group key: one group per physical apple (falls back to per-sample if absent).
    if "source_apple" in data.columns:
        groups = data["source_apple"].astype(str).to_numpy()
    else:
        groups = data["selected_id"].astype(str).to_numpy()

    lines = []

    # (a) Full feature set (topology summaries + persistence images + intensity).
    x_full = data[topology_feature_columns(data, include_intensity=True)]
    full = _grouped_cv_accuracy(x_full, y, groups)
    if full is None:
        return "Skipped classification: need at least two distinct source apples for grouped CV."

    pred_table = data[["selected_id", "source_apple", "browning_score", "browning_group"]].copy()
    pred_table["predicted_browning_group"] = full["preds"]
    pred_table.to_csv(out_dir / "ripeness_group_predictions.csv", index=False)

    with open(out_dir / "ripeness_group_classification_report.txt", "w", encoding="utf-8") as handle:
        handle.write(f"Grouped leave-one-apple-out accuracy (all features): {full['accuracy']:.3f}\n")
        handle.write(f"Number of source-apple groups (CV folds): {full['n_groups']}\n\n")
        handle.write(full["report"])
    lines.append(
        f"Grouped leave-one-apple-out accuracy (topology + persistence images + intensity): "
        f"{full['accuracy']:.3f} over {full['n_groups']} apple groups."
    )

    # (b) Topology-only (drop raw intensity) to show the result is not driven by
    # mean/std intensity alone.
    topo_cols = topology_feature_columns(data, include_intensity=False)
    if topo_cols:
        topo = _grouped_cv_accuracy(data[topo_cols], y, groups)
        if topo is not None:
            with open(out_dir / "ripeness_group_classification_report.txt", "a", encoding="utf-8") as handle:
                handle.write(
                    f"\n\nTopology-only (no raw intensity) accuracy: {topo['accuracy']:.3f}\n\n"
                )
                handle.write(topo["report"])
            lines.append(
                f"Topology-only accuracy (persistence features without raw intensity): "
                f"{topo['accuracy']:.3f}."
            )

    # (c) Confound check: can the SAME features instead predict dataset of origin?
    # High browning accuracy is only trustworthy if origin is NOT trivially separable
    # in a way aligned with the browning labels.
    if "source_dataset" in data.columns and data["source_dataset"].nunique() > 1:
        src_y = data["source_dataset"].astype(str)
        if src_y.value_counts().min() >= 2:
            src = _grouped_cv_accuracy(x_full, src_y, groups)
            if src is not None:
                # Naive baseline = always predict the majority source.
                baseline = src_y.value_counts(normalize=True).max()
                with open(out_dir / "source_confound_check.txt", "w", encoding="utf-8") as handle:
                    handle.write(
                        "Confound check: predicting dataset of origin from the same features.\n"
                    )
                    handle.write(f"Accuracy predicting source_dataset: {src['accuracy']:.3f}\n")
                    handle.write(f"Majority-source baseline: {baseline:.3f}\n\n")
                    handle.write(src["report"])
                lines.append(
                    f"Confound check: predicting dataset-of-origin reaches {src['accuracy']:.3f} "
                    f"(majority baseline {baseline:.3f}). If this is high and aligned with browning "
                    f"labels, browning accuracy may partly reflect dataset origin, not ripeness."
                )

    return " ".join(lines)


def analyze_ripeness(features: pd.DataFrame, out_dir: Path) -> list[str]:
    from scipy.stats import kruskal, spearmanr

    if "browning_score" not in features.columns:
        raise ValueError("metadata must include browning_score for Q3 ripeness analysis.")

    cols = scalar_summary_columns(features)
    corr_rows = []
    for col in cols:
        valid = features[["browning_score", col]].dropna()
        if valid[col].nunique() < 2:
            continue
        rho, p_value = spearmanr(valid["browning_score"], valid[col])
        corr_rows.append({"topological_feature": col, "correlation_with_browning_score": rho, "p_value": p_value})

    correlations = pd.DataFrame(corr_rows).sort_values("p_value")
    correlations.insert(0, "result_type", "Ripeness/browning association")
    correlations["interpretation"] = np.where(
        correlations["correlation_with_browning_score"] > 0,
        "Feature tends to increase as browning score increases.",
        "Feature tends to decrease as browning score increases.",
    )
    correlations.to_csv(out_dir / "ripeness_browning_correlation_results.csv", index=False)

    group_tests = pd.DataFrame()
    group_summary = pd.DataFrame()
    if "browning_group" in features.columns:
        group_rows = []
        for col in cols:
            grouped = [
                group[col].dropna().to_numpy()
                for _, group in features.groupby("browning_group")
                if group[col].dropna().nunique() > 1
            ]
            if len(grouped) >= 2:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    statistic, p_value = kruskal(*grouped)
                group_rows.append(
                    {
                        "topological_feature": col,
                        "group_difference_statistic": statistic,
                        "p_value": p_value,
                    }
                )

        group_tests = pd.DataFrame(group_rows).sort_values("p_value")
        group_tests.insert(0, "result_type", "Ripeness group comparison")
        group_tests.insert(
            1,
            "interpretation",
            "Lower p-values mean the feature differs more across low, medium, and high browning groups.",
        )
        group_tests.to_csv(out_dir / "ripeness_group_difference_results.csv", index=False)

        key_cols = [
            "H0_persistent_features",
            "H1_persistent_features",
            "H2_persistent_features",
            "H2_total_lifetime",
            "H2_max_lifetime",
        ]
        available_key_cols = [col for col in key_cols if col in features.columns]
        group_summary = (
            features.groupby("browning_group")[available_key_cols]
            .mean()
            .reset_index()
            .rename(columns={"browning_group": "ripeness_or_browning_group"})
        )
        group_summary.insert(0, "result_type", "Ripeness group summary")
        group_summary.insert(
            1,
            "interpretation",
            "Mean topology values for low, medium, and high browning apples.",
        )
        group_summary.to_csv(out_dir / "ripeness_group_summary.csv", index=False)

    make_ripeness_graphs(features, correlations, out_dir)
    classification_summary = run_leave_one_out_classification(features, out_dir)

    lines = [
        "# Q3 Ripeness/Browning Results",
        "",
        "**Research question:** Can topological features indicate maturity or ripeness?",
        "",
        "**Method:** Cubical persistent homology was computed on each 3D CT volume using GUDHI. Each H1/H2 persistence diagram was vectorized into a persistence image, and per-dimension scalar summaries (feature counts, lifetimes, Betti numbers) were also extracted. Topological features were related to `browning_score` (Spearman) and `browning_group` (Kruskal-Wallis), and used in a logistic-regression classifier evaluated with grouped leave-one-apple-out cross-validation. The classifier is a downstream evaluation of the topological features, not itself a topological method.",
        "",
        "**Main graph:** `visual_q3_ripeness.png`",
        "**Correlation results:** `ripeness_browning_correlation_results.csv`",
        "**Group comparison results:** `ripeness_group_difference_results.csv`",
        "**Group summary:** `ripeness_group_summary.csv`",
        "",
        "Strongest ripeness/browning associations:",
        "",
        markdown_table(
            correlations[
                [
                    "topological_feature",
                    "correlation_with_browning_score",
                    "p_value",
                    "interpretation",
                ]
            ].head(5)
        ),
        "",
        classification_summary,
        "",
    ]
    if not group_tests.empty:
        lines.extend(
            [
                "Strongest low/medium/high browning group differences:",
                "",
                markdown_table(
                    group_tests[
                        [
                            "topological_feature",
                            "group_difference_statistic",
                            "p_value",
                        ]
                    ].head(5)
                ),
                "",
            ]
        )
    return lines


def make_ripeness_graphs(features: pd.DataFrame, correlations: pd.DataFrame, out_dir: Path) -> None:
    h2 = features.copy()
    group_order = ["low", "medium", "high"]
    group_colors = {"low": "#4C78A8", "medium": "#F58518", "high": "#E45756"}
    point_colors = h2["browning_group"].map(group_colors).fillna("#6B7280")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].scatter(
        h2["browning_score"],
        h2["H2_persistent_features"],
        c=point_colors,
        s=80,
        edgecolor="black",
        linewidth=0.5,
    )
    if h2["browning_score"].nunique() > 1:
        coeffs = np.polyfit(h2["browning_score"], h2["H2_persistent_features"], deg=1)
        x_line = np.linspace(h2["browning_score"].min(), h2["browning_score"].max(), 100)
        axes[0].plot(x_line, coeffs[0] * x_line + coeffs[1], color="#111827", linewidth=1.5)
    axes[0].set_title("Topology vs browning score")
    axes[0].set_xlabel("Browning score")
    axes[0].set_ylabel("Robust H2 features")

    ordered_groups = [group for group in group_order if group in set(h2["browning_group"])]
    box_data = [
        h2.loc[h2["browning_group"] == group, "H2_total_lifetime"]
        for group in ordered_groups
    ]
    box = axes[1].boxplot(box_data, tick_labels=ordered_groups, patch_artist=True)
    for patch, group in zip(box["boxes"], ordered_groups):
        patch.set_facecolor(group_colors[group])
        patch.set_alpha(0.75)
    axes[1].set_title("Topology by ripeness group")
    axes[1].set_xlabel("Browning group")
    axes[1].set_ylabel("H2 total lifetime")

    top_corr = correlations.head(6).copy()
    top_corr = top_corr.sort_values("correlation_with_browning_score")
    bar_colors = np.where(top_corr["correlation_with_browning_score"] >= 0, "#059669", "#DC2626")
    axes[2].barh(top_corr["topological_feature"], top_corr["correlation_with_browning_score"], color=bar_colors)
    axes[2].axvline(0, color="#111827", linewidth=1)
    axes[2].set_title("Top correlations with browning")
    axes[2].set_xlabel("Spearman correlation")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=group, markerfacecolor=color, markersize=8)
        for group, color in group_colors.items()
        if group in set(h2["browning_group"])
    ]
    axes[0].legend(handles=handles, title="Browning group", loc="best")
    fig.suptitle("Q3: Ripeness/browning indicators from topological features", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "visual_q3_ripeness.png", dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument(
        "--low-data-dir",
        type=Path,
        default=DEFAULT_LOW_DATA_DIR,
        help="Supplemental dataset directory; only rows matching --low-group are used.",
    )
    parser.add_argument(
        "--low-metadata",
        type=Path,
        default=DEFAULT_LOW_METADATA,
        help="Supplemental metadata file used to select low-browning samples.",
    )
    parser.add_argument(
        "--low-group",
        type=str,
        default="low",
        help="Browning group to include from the supplemental dataset.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--max-size",
        type=int,
        default=64,
        help="Downsample largest volume side to this value. Use 128 for full data.",
    )
    parser.add_argument("--max-dimension", type=int, default=2, choices=[0, 1, 2, 3])
    parser.add_argument(
        "--persistence-cutoff",
        type=float,
        default=0.05,
        help="Minimum lifetime counted as a robust/persistent feature.",
    )
    parser.add_argument(
        "--intensity-threshold",
        type=float,
        default=0.5,
        help="Original intensity threshold used for Betti-at-threshold columns.",
    )
    parser.add_argument(
        "--pi-resolution",
        type=int,
        default=8,
        help="Persistence-image grid is pi-resolution x pi-resolution. Set 0 to disable.",
    )
    parser.add_argument(
        "--pi-bandwidth",
        type=float,
        default=0.1,
        help="Gaussian bandwidth for persistence images (filtration range is [0, 1]).",
    )
    parser.add_argument(
        "--pi-dims",
        type=int,
        nargs="+",
        default=[1, 2],
        help="Homology dimensions to vectorize as persistence images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    features = extract_features(args)
    features.to_csv(out_dir / "q3_topology_features.csv", index=False)

    report_lines = analyze_ripeness(features, out_dir)
    report_lines.extend(
        [
            "Configuration:",
            json.dumps(
                {
                    "data_dir": str(args.data_dir),
                    "metadata": str(args.metadata),
                    "low_data_dir": str(args.low_data_dir),
                    "low_metadata": str(args.low_metadata),
                    "low_group": args.low_group,
                    "max_size": args.max_size,
                    "max_dimension": args.max_dimension,
                    "persistence_cutoff": args.persistence_cutoff,
                    "intensity_threshold": args.intensity_threshold,
                    "pi_resolution": args.pi_resolution,
                    "pi_bandwidth": args.pi_bandwidth,
                    "pi_dims": args.pi_dims,
                },
                indent=2,
            ),
            "",
        ]
    )
    with open(out_dir / "q3_ripeness_summary.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines))

    total_seconds = time.perf_counter() - t_start
    m, sec = divmod(int(total_seconds), 60)
    print(f"\nTotal runtime: {m}m {sec:02d}s")
    print(f"Saved Q3 ripeness outputs to: {out_dir}")


if __name__ == "__main__":
    main()
