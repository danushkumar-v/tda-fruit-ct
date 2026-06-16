"""
Create Grad-CAM-like explanation figures for the Q3 TDA ripeness model.

These are not voxel-level neural saliency maps. The model consumes topological
features, so the closest equivalent is a set of class-activation maps over the
persistence-image grid plus feature-level contribution plots.

Example:
    python scripts/visualize_tda_model_explanations.py
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "results" / "gudhi_tda" / "q3_topology_features.csv"


def load_features(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "browning_group" not in frame.columns:
        raise ValueError("Feature table must include a browning_group column.")
    return frame.dropna(subset=["browning_group"]).copy()


def topology_feature_columns(features: pd.DataFrame, include_intensity: bool = True) -> list[str]:
    prefixes = ("H0_", "H1_", "H2_", "H3_")
    allowed = {"mean_intensity", "std_intensity"} if include_intensity else set()
    cols = []
    for col in features.columns:
        if col.startswith(prefixes) or col in allowed:
            numeric = pd.to_numeric(features[col], errors="coerce")
            if numeric.notna().any():
                features[col] = numeric
                cols.append(col)
    return cols


def build_model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def fit_model(features: pd.DataFrame, cols: list[str]):
    x = features[cols]
    y = features["browning_group"].astype(str)
    model = build_model()
    model.fit(x, y)
    return model, x, y


def transformed_matrix(model, x: pd.DataFrame) -> np.ndarray:
    imputed = model.named_steps["simpleimputer"].transform(x)
    return model.named_steps["standardscaler"].transform(imputed)


def coefficient_frame(model, cols: list[str]) -> pd.DataFrame:
    lr = model.named_steps["logisticregression"]
    rows = []
    for class_name, coefs in zip(lr.classes_, lr.coef_):
        for feature, coef in zip(cols, coefs):
            rows.append(
                {
                    "class": class_name,
                    "feature": feature,
                    "coefficient": float(coef),
                    "abs_coefficient": float(abs(coef)),
                }
            )
    return pd.DataFrame(rows)


def pi_columns(cols: list[str], dim: int) -> list[str]:
    pattern = re.compile(rf"^H{dim}_pi_(\d+)$")
    matches = []
    for col in cols:
        match = pattern.match(col)
        if match:
            matches.append((int(match.group(1)), col))
    return [col for _, col in sorted(matches)]


def pi_resolution(cols: list[str], dim: int) -> int | None:
    count = len(pi_columns(cols, dim))
    res = int(math.sqrt(count))
    if count > 0 and res * res == count:
        return res
    return None


def signed_limit(values: np.ndarray) -> float:
    max_abs = float(np.nanmax(np.abs(values))) if values.size else 1.0
    return max(max_abs, 1e-12)


def save_feature_importance(coefs: pd.DataFrame, out_dir: Path, top_n: int) -> None:
    importance = (
        coefs.groupby("feature", as_index=False)["abs_coefficient"]
        .mean()
        .sort_values("abs_coefficient", ascending=False)
        .head(top_n)
        .sort_values("abs_coefficient")
    )

    fig, ax = plt.subplots(figsize=(10, max(5, 0.32 * len(importance))))
    ax.barh(importance["feature"], importance["abs_coefficient"], color="#2563EB")
    ax.set_title("Global Model Drivers")
    ax.set_xlabel("Mean absolute standardized logistic-regression coefficient")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "global_feature_importance.png", dpi=220)
    plt.close(fig)


def save_class_driver_bars(coefs: pd.DataFrame, out_dir: Path, top_n: int) -> None:
    classes = list(coefs["class"].unique())
    fig, axes = plt.subplots(len(classes), 1, figsize=(11, 4 * len(classes)), squeeze=False)

    for ax, class_name in zip(axes[:, 0], classes):
        class_rows = coefs[coefs["class"] == class_name].copy()
        positive = class_rows.nlargest(top_n, "coefficient")
        negative = class_rows.nsmallest(top_n, "coefficient")
        plot_rows = pd.concat([negative, positive]).sort_values("coefficient")
        colors = np.where(plot_rows["coefficient"] >= 0, "#059669", "#DC2626")
        ax.barh(plot_rows["feature"], plot_rows["coefficient"], color=colors)
        ax.axvline(0, color="#111827", linewidth=1)
        ax.set_title(f"Features Pushing Toward Class: {class_name}")
        ax.set_xlabel("Standardized coefficient")
        ax.set_ylabel("")

    fig.tight_layout()
    fig.savefig(out_dir / "class_feature_drivers.png", dpi=220)
    plt.close(fig)


def save_persistence_activation_maps(model, cols: list[str], out_dir: Path) -> None:
    lr = model.named_steps["logisticregression"]
    classes = list(lr.classes_)

    for dim in (1, 2):
        dim_cols = pi_columns(cols, dim)
        res = pi_resolution(cols, dim)
        if not dim_cols or res is None:
            continue

        dim_indices = [cols.index(col) for col in dim_cols]
        maps = np.array([coefs[dim_indices].reshape(res, res) for coefs in lr.coef_])
        limit = signed_limit(maps)

        fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 4), squeeze=False)
        for ax, class_name, coef_map in zip(axes[0], classes, maps):
            im = ax.imshow(
                coef_map,
                cmap="coolwarm",
                origin="lower",
                vmin=-limit,
                vmax=limit,
                aspect="auto",
            )
            ax.set_title(f"H{dim} Class Map: {class_name}")
            ax.set_xlabel("Birth")
            ax.set_ylabel("Persistence")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(
            f"Grad-CAM-like Persistence-Image Activation Maps (H{dim})",
            fontsize=14,
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"persistence_image_activation_H{dim}.png", dpi=220)
        plt.close(fig)


def pick_representative_indices(model, x: pd.DataFrame, y: pd.Series) -> list[int]:
    probabilities = model.predict_proba(x)
    classes = list(model.named_steps["logisticregression"].classes_)
    chosen = []
    for class_name in classes:
        class_idx = classes.index(class_name)
        mask = np.where(y.to_numpy() == class_name)[0]
        if len(mask) == 0:
            continue
        best_local = mask[np.argmax(probabilities[mask, class_idx])]
        chosen.append(int(best_local))
    return chosen


def save_sample_contribution_maps(
    model,
    features: pd.DataFrame,
    x: pd.DataFrame,
    y: pd.Series,
    cols: list[str],
    out_dir: Path,
) -> None:
    lr = model.named_steps["logisticregression"]
    classes = list(lr.classes_)
    z = transformed_matrix(model, x)
    probabilities = model.predict_proba(x)
    preds = model.predict(x)
    indices = pick_representative_indices(model, x, y)

    for dim in (1, 2):
        dim_cols = pi_columns(cols, dim)
        res = pi_resolution(cols, dim)
        if not dim_cols or res is None:
            continue

        dim_indices = [cols.index(col) for col in dim_cols]
        fig, axes = plt.subplots(len(indices), 3, figsize=(13, 4 * len(indices)), squeeze=False)

        all_contrib = []
        for idx in indices:
            class_idx = classes.index(str(preds[idx]))
            all_contrib.append((z[idx, dim_indices] * lr.coef_[class_idx, dim_indices]).reshape(res, res))
        limit = signed_limit(np.array(all_contrib))

        for row_ax, idx in zip(axes, indices):
            pred = str(preds[idx])
            pred_idx = classes.index(pred)
            sample_pi = x.iloc[idx][dim_cols].to_numpy(dtype=float).reshape(res, res)
            coef_map = lr.coef_[pred_idx, dim_indices].reshape(res, res)
            contrib_map = z[idx, dim_indices].reshape(res, res) * coef_map
            selected_id = features.iloc[idx].get("selected_id", f"row_{idx}")
            true_group = y.iloc[idx]
            confidence = probabilities[idx, pred_idx]

            im0 = row_ax[0].imshow(sample_pi, cmap="magma", origin="lower", aspect="auto")
            row_ax[0].set_title(f"{selected_id}\nH{dim} persistence image")
            fig.colorbar(im0, ax=row_ax[0], fraction=0.046, pad=0.04)

            coef_limit = signed_limit(coef_map)
            im1 = row_ax[1].imshow(
                coef_map,
                cmap="coolwarm",
                origin="lower",
                vmin=-coef_limit,
                vmax=coef_limit,
                aspect="auto",
            )
            row_ax[1].set_title(f"Class weights for predicted '{pred}'")
            fig.colorbar(im1, ax=row_ax[1], fraction=0.046, pad=0.04)

            im2 = row_ax[2].imshow(
                contrib_map,
                cmap="coolwarm",
                origin="lower",
                vmin=-limit,
                vmax=limit,
                aspect="auto",
            )
            row_ax[2].set_title(f"Contribution map\ntrue={true_group}, pred={pred}, p={confidence:.2f}")
            fig.colorbar(im2, ax=row_ax[2], fraction=0.046, pad=0.04)

            for ax in row_ax:
                ax.set_xlabel("Birth")
                ax.set_ylabel("Persistence")

        fig.suptitle(f"Per-Sample Grad-CAM-like TDA Contributions (H{dim})", fontsize=14)
        fig.tight_layout()
        fig.savefig(out_dir / f"sample_contribution_maps_H{dim}.png", dpi=220)
        plt.close(fig)


def save_group_probability_panel(
    model,
    features: pd.DataFrame,
    x: pd.DataFrame,
    y: pd.Series,
    out_dir: Path,
) -> None:
    from sklearn.metrics import ConfusionMatrixDisplay
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    probabilities = model.predict_proba(x)
    classes = list(model.named_steps["logisticregression"].classes_)

    fig, ax = plt.subplots(figsize=(9, 5))
    prob_frame = pd.DataFrame(probabilities, columns=classes)
    prob_frame["true_group"] = y.to_numpy()
    means = prob_frame.groupby("true_group")[classes].mean().reindex(classes)
    im = ax.imshow(means.to_numpy(), cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Model probability for class")
    ax.set_ylabel("True class")
    ax.set_title("Mean Fitted Class Probabilities")
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            ax.text(j, i, f"{means.iloc[i, j]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "class_probability_heatmap.png", dpi=220)
    plt.close(fig)

    if "source_apple" not in features.columns:
        return

    groups = features["source_apple"].astype(str).to_numpy()
    if len(np.unique(groups)) < 2:
        return

    cv_preds = cross_val_predict(build_model(), x, y, cv=LeaveOneGroupOut(), groups=groups)
    pred_frame = features[["selected_id", "source_apple", "browning_group"]].copy()
    pred_frame["grouped_cv_prediction"] = cv_preds
    pred_frame.to_csv(out_dir / "grouped_cv_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ConfusionMatrixDisplay.from_predictions(
        y,
        cv_preds,
        labels=classes,
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Grouped Leave-One-Apple-Out Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_dir / "grouped_cv_confusion_matrix.png", dpi=220)
    plt.close(fig)


def save_top_sample_contributions(
    model,
    features: pd.DataFrame,
    x: pd.DataFrame,
    y: pd.Series,
    cols: list[str],
    out_dir: Path,
    top_n: int,
) -> None:
    lr = model.named_steps["logisticregression"]
    z = transformed_matrix(model, x)
    preds = model.predict(x)
    probabilities = model.predict_proba(x)
    classes = list(lr.classes_)
    rows = []

    for idx in pick_representative_indices(model, x, y):
        pred = str(preds[idx])
        class_idx = classes.index(pred)
        contributions = z[idx] * lr.coef_[class_idx]
        order = np.argsort(np.abs(contributions))[-top_n:][::-1]
        for feature_idx in order:
            rows.append(
                {
                    "selected_id": features.iloc[idx].get("selected_id", f"row_{idx}"),
                    "true_group": y.iloc[idx],
                    "predicted_group": pred,
                    "predicted_probability": probabilities[idx, class_idx],
                    "feature": cols[feature_idx],
                    "standardized_value": z[idx, feature_idx],
                    "class_coefficient": lr.coef_[class_idx, feature_idx],
                    "model_contribution": contributions[feature_idx],
                }
            )

    pd.DataFrame(rows).to_csv(out_dir / "representative_sample_feature_contributions.csv", index=False)


def write_summary(out_dir: Path, features: pd.DataFrame, cols: list[str]) -> None:
    counts = features["browning_group"].value_counts().sort_index()
    pi_counts = {f"H{dim}": len(pi_columns(cols, dim)) for dim in (1, 2)}
    lines = [
        "# TDA Model Explanation Visuals",
        "",
        "These figures are a Grad-CAM-style explanation for a topological model.",
        "Because the classifier uses persistence summaries and persistence images rather than raw CT voxels, the heatmaps live in birth/persistence space.",
        "",
        "Dataset class counts:",
        "",
        counts.to_string(),
        "",
        f"Model feature count: {len(cols)}",
        f"Persistence-image feature counts: {pi_counts}",
        "",
        "Generated files:",
        "",
        "- `global_feature_importance.png`: strongest overall model drivers.",
        "- `class_feature_drivers.png`: features that push toward or away from each browning class.",
        "- `persistence_image_activation_H1.png` and `persistence_image_activation_H2.png`: class activation maps in persistence-image space.",
        "- `sample_contribution_maps_H1.png` and `sample_contribution_maps_H2.png`: representative sample maps showing persistence image, class weights, and final contribution map.",
        "- `class_probability_heatmap.png`: fitted class-probability structure.",
        "- `grouped_cv_confusion_matrix.png`: grouped leave-one-apple-out confusion matrix.",
        "- `representative_sample_feature_contributions.csv`: numeric per-sample feature contributions.",
        "",
    ]
    (out_dir / "README_model_explanations.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_path = Path(args.features)
    out_dir = Path(args.out_dir) if args.out_dir else features_path.parent / "model_explanations"
    out_dir.mkdir(parents=True, exist_ok=True)

    features = load_features(features_path)
    cols = topology_feature_columns(features, include_intensity=True)
    if not cols:
        raise ValueError("No numeric topology feature columns found.")

    model, x, y = fit_model(features, cols)
    coefs = coefficient_frame(model, cols)
    coefs.to_csv(out_dir / "model_coefficients.csv", index=False)

    save_feature_importance(coefs, out_dir, args.top_n)
    save_class_driver_bars(coefs, out_dir, min(10, args.top_n))
    save_persistence_activation_maps(model, cols, out_dir)
    save_sample_contribution_maps(model, features, x, y, cols, out_dir)
    save_group_probability_panel(model, features, x, y, out_dir)
    save_top_sample_contributions(model, features, x, y, cols, out_dir, min(12, args.top_n))
    write_summary(out_dir, features, cols)

    print(f"Saved TDA model explanation visuals to: {out_dir}")


if __name__ == "__main__":
    main()
