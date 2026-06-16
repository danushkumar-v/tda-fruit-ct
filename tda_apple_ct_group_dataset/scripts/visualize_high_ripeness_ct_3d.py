"""
Create CT-based 3D Grad-CAM-like visualizations for high-ripeness apples.

The classifier is trained on TDA features, not voxels, so these figures are not
true neural Grad-CAM. They combine:
    1. the actual 3D CT apple volume,
    2. a red internal focus overlay for low-density/cavity-like regions that are
       most relevant to H2 topology,
    3. the model prediction, probability, and top feature contributions.

Example:
    python scripts/visualize_high_ripeness_ct_3d.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import measure

from visualize_tda_model_explanations import (
    fit_model,
    load_features,
    topology_feature_columns,
    transformed_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "results" / "gudhi_tda" / "q3_topology_features.csv"
DEFAULT_MAIN_DATA = ROOT / "TdaAppleCTAug64" / "augmented" / "processed_64"
DEFAULT_LOW_DATA = ROOT / "TdaAppleCTAug64" / "low_augmented" / "processed_64"


def volume_path_for_row(row: pd.Series, main_data: Path, low_data: Path) -> Path:
    file_name = str(row["file"])
    source_dataset = str(row.get("source_dataset", ""))
    candidates = []
    if source_dataset == "low_supplemental":
        candidates.extend([low_data / file_name, main_data / file_name])
    else:
        candidates.extend([main_data / file_name, low_data / file_name])

    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not locate volume file for {row.get('selected_id')}: {file_name}")


def load_volume(path: Path) -> np.ndarray:
    data = np.load(path, allow_pickle=True)
    volume = data["volume"].astype(np.float32)
    volume = np.nan_to_num(volume, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(volume, 0.0, 1.0)


def class_contributions(model, x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    lr = model.named_steps["logisticregression"]
    z = transformed_matrix(model, x)
    preds = model.predict(x)
    probabilities = model.predict_proba(x)
    classes = list(lr.classes_)

    rows = []
    for idx, pred in enumerate(preds):
        class_idx = classes.index(str(pred))
        contribution = z[idx] * lr.coef_[class_idx]
        rows.append(
            {
                "row_index": idx,
                "predicted_group": str(pred),
                "predicted_probability": float(probabilities[idx, class_idx]),
                "contributions": contribution,
            }
        )
    return pd.DataFrame(rows)


def choose_high_samples(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    n_samples: int,
) -> pd.DataFrame:
    merged = features.reset_index(drop=True).copy()
    merged["predicted_group"] = predictions["predicted_group"]
    merged["predicted_probability"] = predictions["predicted_probability"]
    merged["row_index"] = np.arange(len(merged))

    high = merged[merged["browning_group"].astype(str).str.lower() == "high"].copy()
    if high.empty:
        raise ValueError("No high browning/ripeness samples found.")

    high["correct_high"] = high["predicted_group"].astype(str).str.lower() == "high"
    high = high.sort_values(["correct_high", "predicted_probability"], ascending=[False, False])
    return high.head(n_samples).copy()


def top_contribution_text(
    contribution: np.ndarray,
    cols: list[str],
    top_n: int = 8,
) -> list[str]:
    order = np.argsort(np.abs(contribution))[-top_n:][::-1]
    lines = []
    for idx in order:
        sign = "+" if contribution[idx] >= 0 else "-"
        lines.append(f"{sign} {cols[idx]}: {abs(contribution[idx]):.2f}")
    return lines


def safe_marching_cubes(volume: np.ndarray, level: float):
    if float(volume.min()) >= level or float(volume.max()) <= level:
        level = float(np.percentile(volume, 50))
    return measure.marching_cubes(volume, level=level, step_size=2)


def focus_points(volume: np.ndarray, max_points: int = 3500) -> np.ndarray:
    body = volume > max(0.08, float(np.percentile(volume, 55)))
    if not body.any():
        body = volume > float(np.percentile(volume, 65))

    body_coords = np.argwhere(body)
    center = body_coords.mean(axis=0)
    radii = np.maximum(np.abs(body_coords - center).max(axis=0), 1.0)

    grid = np.indices(volume.shape, dtype=np.float32)
    ellipsoid = (
        ((grid[0] - center[0]) / radii[0]) ** 2
        + ((grid[1] - center[1]) / radii[1]) ** 2
        + ((grid[2] - center[2]) / radii[2]) ** 2
    ) <= 0.78

    interior_values = volume[ellipsoid]
    low_threshold = float(np.percentile(interior_values, 38)) if len(interior_values) else 0.35
    focus = ellipsoid & (volume <= low_threshold)

    coords = np.argwhere(focus)
    if len(coords) > max_points:
        rng = np.random.default_rng(20260615)
        coords = coords[rng.choice(len(coords), size=max_points, replace=False)]
    return coords


def render_ct_explanation(
    row: pd.Series,
    volume: np.ndarray,
    contribution: np.ndarray,
    cols: list[str],
    out_path: Path,
) -> None:
    verts, faces, _, _ = safe_marching_cubes(volume, level=0.18)
    points = focus_points(volume)

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_trisurf(
        verts[:, 2],
        verts[:, 1],
        faces,
        verts[:, 0],
        color="#D1D5DB",
        linewidth=0.0,
        alpha=0.22,
        shade=True,
    )
    if len(points):
        point_values = volume[points[:, 0], points[:, 1], points[:, 2]]
        ax.scatter(
            points[:, 2],
            points[:, 1],
            points[:, 0],
            c=1.0 - point_values,
            cmap="Reds",
            s=5,
            alpha=0.55,
            depthshade=False,
        )
    ax.view_init(elev=24, azim=42)
    ax.set_title("Actual 3D CT Volume with Internal Topology-Focus Overlay")
    ax.set_axis_off()
    ax.set_box_aspect(volume.shape[::-1])

    ax_text = fig.add_subplot(1, 2, 2)
    ax_text.axis("off")

    selected_id = row.get("selected_id", "unknown")
    true_group = row.get("browning_group", "")
    score = row.get("browning_score", "")
    pred = row.get("predicted_group", "")
    prob = float(row.get("predicted_probability", np.nan))
    correct = str(true_group).lower() == str(pred).lower()
    status = "correct" if correct else "misclassified"

    info_lines = [
        f"Apple: {selected_id}",
        f"True group: {true_group}",
        f"Browning/ripeness score: {score}",
        f"Model prediction: {pred}",
        f"Prediction probability: {prob:.3f}",
        f"Status: {status}",
        "",
        "Top model contributions",
        *top_contribution_text(contribution, cols),
        "",
        "How to read the 3D view",
        "Gray: apple CT surface",
        "Red: low-density/cavity-like internal regions",
        "These regions are a CT-space analogue for H2/topology focus,",
        "not a voxel-level neural Grad-CAM.",
    ]
    ax_text.text(
        0.02,
        0.98,
        "\n".join(info_lines),
        va="top",
        ha="left",
        fontsize=12,
        family="monospace",
    )

    fig.suptitle("High-Ripeness CT-Based TDA Model Explanation", fontsize=15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def render_summary_grid(records: list[dict], out_path: Path) -> None:
    if not records:
        return

    n = len(records)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.8), subplot_kw={"projection": "3d"})
    if n == 1:
        axes = [axes]

    for ax, record in zip(axes, records):
        volume = record["volume"]
        verts, faces, _, _ = safe_marching_cubes(volume, level=0.18)
        points = focus_points(volume, max_points=1200)
        ax.plot_trisurf(
            verts[:, 2],
            verts[:, 1],
            faces,
            verts[:, 0],
            color="#D1D5DB",
            linewidth=0.0,
            alpha=0.20,
            shade=True,
        )
        if len(points):
            ax.scatter(
                points[:, 2],
                points[:, 1],
                points[:, 0],
                c="#DC2626",
                s=3,
                alpha=0.45,
                depthshade=False,
            )
        row = record["row"]
        title = (
            f"{row['selected_id']}\n"
            f"true={row['browning_group']}, pred={row['predicted_group']}, "
            f"p={float(row['predicted_probability']):.2f}"
        )
        ax.set_title(title, fontsize=9)
        ax.view_init(elev=24, azim=42)
        ax.set_axis_off()
        ax.set_box_aspect(volume.shape[::-1])

    fig.suptitle("High-Ripeness Augmented Apples: 3D CT Focus Views", fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--main-data-dir", type=Path, default=DEFAULT_MAIN_DATA)
    parser.add_argument("--low-data-dir", type=Path, default=DEFAULT_LOW_DATA)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_path = Path(args.features)
    out_dir = Path(args.out_dir) if args.out_dir else features_path.parent / "high_ripeness_ct_3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(features_path)
    cols = topology_feature_columns(features, include_intensity=True)
    model, x, _ = fit_model(features, cols)
    predictions = class_contributions(model, x, cols)
    selected = choose_high_samples(features, predictions, args.n_samples)

    rows = []
    render_records = []
    for _, row in selected.iterrows():
        row_index = int(row["row_index"])
        volume_path = volume_path_for_row(row, Path(args.main_data_dir), Path(args.low_data_dir))
        volume = load_volume(volume_path)
        contribution = predictions.loc[row_index, "contributions"]

        out_path = out_dir / f"{row['selected_id']}_ct_3d_explanation.png"
        render_ct_explanation(row, volume, contribution, cols, out_path)
        render_records.append({"row": row, "volume": volume})

        rows.append(
            {
                "selected_id": row["selected_id"],
                "file": row["file"],
                "volume_path": str(volume_path),
                "browning_score": row["browning_score"],
                "true_group": row["browning_group"],
                "predicted_group": row["predicted_group"],
                "predicted_probability": row["predicted_probability"],
                "correct": str(row["browning_group"]).lower() == str(row["predicted_group"]).lower(),
                "figure": str(out_path),
            }
        )

    render_summary_grid(render_records, out_dir / "high_ripeness_ct_3d_summary_grid.png")
    pd.DataFrame(rows).to_csv(out_dir / "high_ripeness_ct_3d_summary.csv", index=False)

    readme = [
        "# High-Ripeness CT-Based 3D Explanations",
        "",
        "These figures show actual augmented CT volumes for high-browning/high-ripeness apples.",
        "The red overlay highlights internal low-density/cavity-like regions, which are the closest CT-space analogue to the H2/topology features used by the model.",
        "",
        "This is Grad-CAM-like, not true Grad-CAM: the classifier uses TDA features rather than convolutional feature maps.",
        "",
        f"Samples rendered: {len(rows)}",
        "",
        "Generated files include one `*_ct_3d_explanation.png` per apple, a summary grid, and `high_ripeness_ct_3d_summary.csv`.",
        "",
    ]
    (out_dir / "README_high_ripeness_ct_3d.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Saved high-ripeness CT 3D explanation visuals to: {out_dir}")


if __name__ == "__main__":
    main()
