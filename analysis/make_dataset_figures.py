"""Dataset visualizations for the report.

Tells the data story (imbalance -> topology-preserving augmentation -> balance)
and shows what the CT volumes actually look like:

  fig_data_class_balance        original-vs-augmented class counts
  fig_data_score_distribution   browning-score histogram (the long tail)
  fig_data_composition          where the balanced set comes from
  fig_data_3d_gallery           3-D surface renders, one per class
  fig_data_slice_montage        axial CT slices through one apple per class
  fig_data_augmentation         original vs augmented copies (slices)
  fig_data_persistence_diagrams H0/H1/H2 persistence diagrams per class
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
from common import (
    apply_report_style, save_fig, ordered_groups, class_palette,
    ACCENT, INK, MUTED,
)

SUBDIR = "dataset"

# Representative apples per class (exist in the original processed_64 set).
REPS = {
    "low": "apple_001_low_score_1",
    "medium": "apple_028_medium_score_6",
    "high": "apple_098_high_score_10",
}


def load_volume(path) -> np.ndarray:
    data = np.load(path, allow_pickle=True)
    vol = np.nan_to_num(data["volume"].astype(np.float32), nan=0.0)
    return np.clip(vol, 0.0, 1.0)


# --------------------------------------------------------------------------- #
def fig_class_balance() -> None:
    orig = pd.read_csv(C.ORIGINAL_METADATA)["browning_group"].astype(str)
    aug = pd.read_csv(C.EXPERIMENTS["grouped"]["dir"] / "q3_topology_features.csv")
    aug = aug["browning_group"].astype(str)

    groups = C.CLASS_ORDER
    oc = [int((orig == g).sum()) for g in groups]
    ac = [int((aug == g).sum()) for g in groups]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    x = np.arange(len(groups))
    w = 0.38
    b1 = ax.bar(x - w / 2, oc, w, label="Original (120)", color="#B9C6D6",
                edgecolor="#4C78A8", linewidth=1.3)
    b2 = ax.bar(x + w / 2, ac, w, label="After augmentation (316)",
                color=class_palette(groups), edgecolor=INK, linewidth=1.0)
    for bars in (b1, b2):
        ax.bar_label(bars, padding=3, fontsize=10, fontweight="bold")

    ax.set_xticks(x, [g.capitalize() for g in groups])
    ax.set_ylabel("Number of CT volumes")
    ax.set_title("Class balance before and after topology-preserving augmentation")
    ax.set_ylim(0, max(ac + oc) * 1.18)
    ax.legend(loc="upper right")
    ax.text(1.0, max(ac + oc) * 0.62,
            "Original set is 91% 'low':\na classifier can win by\nignoring medium / high.",
            ha="center", fontsize=9.5, color=MUTED, style="italic", linespacing=1.4)
    save_fig(fig, "fig_data_class_balance", SUBDIR)


def fig_score_distribution() -> None:
    md = pd.read_csv(C.ORIGINAL_METADATA)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bins = np.arange(0.5, 11.5, 1)
    for g in ordered_groups(md["browning_group"]):
        sub = md.loc[md["browning_group"] == g, "browning_score"]
        ax.hist(sub, bins=bins, label=f"{g} (n={len(sub)})",
                color=C.CLASS_COLORS[g], edgecolor="white", linewidth=0.8, alpha=0.9)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Browning score (1 = none → 10 = severe)")
    ax.set_ylabel("Number of apples")
    ax.set_title("Browning-score distribution in the original 120 apples")
    ax.legend(title="Browning group")
    ax.text(5.2, ax.get_ylim()[1] * 0.7,
            "Long, sparse tail of medium/high cases\nmotivates augmentation.",
            fontsize=9.5, color=MUTED, style="italic")
    save_fig(fig, "fig_data_score_distribution", SUBDIR)


def fig_composition() -> None:
    """Stacked horizontal bar: provenance of the balanced 316-volume set."""
    df = pd.read_csv(C.EXPERIMENTS["grouped"]["dir"] / "q3_topology_features.csv")
    # source_dataset: augmented_main (med/high aug) vs low_supplemental (low aug)
    comp = (
        df.groupby(["browning_group", "source_dataset"]).size().unstack(fill_value=0)
        if "source_dataset" in df.columns else None
    )
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    groups = C.CLASS_ORDER
    if comp is not None:
        comp = comp.reindex(groups)
        left = np.zeros(len(groups))
        srcs = list(comp.columns)
        src_colors = {"augmented_main": "#F58518", "low_supplemental": "#4C78A8"}
        labels = {"augmented_main": "augmented medium/high",
                  "low_supplemental": "augmented low"}
        for s in srcs:
            vals = comp[s].to_numpy()
            ax.barh(groups, vals, left=left, color=src_colors.get(s, MUTED),
                    edgecolor="white", label=labels.get(s, s))
            for i, v in enumerate(vals):
                if v > 0:
                    ax.text(left[i] + v / 2, i, str(int(v)), ha="center",
                            va="center", color="white", fontweight="bold", fontsize=9)
            left += vals
    ax.set_yticks(range(len(groups)), [g.capitalize() for g in groups])
    ax.set_xlabel("Number of augmented CT volumes")
    ax.set_title("Composition of the balanced augmented dataset (n = 316)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig_data_composition", SUBDIR)


def fig_3d_gallery() -> None:
    from skimage import measure

    fig = plt.figure(figsize=(13, 4.8))
    for i, g in enumerate(C.CLASS_ORDER):
        path = C.ORIGINAL_VOLUMES / f"{REPS[g]}_64.npz"
        vol = load_volume(path)
        level = float(np.percentile(vol, 55))
        level = min(max(level, vol.min() + 1e-3), vol.max() - 1e-3)
        verts, faces, _, _ = measure.marching_cubes(vol, level=level, step_size=2)
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.plot_trisurf(verts[:, 2], verts[:, 1], faces, verts[:, 0],
                        color=C.CLASS_COLORS[g], alpha=0.55, linewidth=0, shade=True)
        ax.set_title(f"{g.capitalize()}  ·  {REPS[g].replace('_', ' ')}", fontsize=11)
        ax.view_init(elev=22, azim=45)
        ax.set_axis_off()
        ax.set_box_aspect(vol.shape[::-1])
    fig.suptitle("Representative 3-D CT apple surfaces by browning group", y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig_data_3d_gallery", SUBDIR)


def fig_slice_montage() -> None:
    """One row per class: equally spaced axial slices through the volume."""
    n_slices = 6
    fig, axes = plt.subplots(3, n_slices, figsize=(2.0 * n_slices, 6.6))
    for r, g in enumerate(C.CLASS_ORDER):
        vol = load_volume(C.ORIGINAL_VOLUMES / f"{REPS[g]}_64.npz")
        idx = np.linspace(vol.shape[0] * 0.18, vol.shape[0] * 0.82, n_slices).astype(int)
        for c, z in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(vol[z], cmap="bone", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(C.CLASS_COLORS[g]); s.set_linewidth(2)
            if c == 0:
                ax.set_ylabel(g.capitalize(), fontsize=12, fontweight="bold",
                              color=C.CLASS_COLORS[g])
            if r == 0:
                ax.set_title(f"z={z}", fontsize=9)
    fig.suptitle("Axial CT slices through representative apples (one row per class)", y=0.99)
    fig.tight_layout()
    save_fig(fig, "fig_data_slice_montage", SUBDIR)


def fig_augmentation() -> None:
    """Original apple vs several topology-preserving augmented copies (mid slice)."""
    base = REPS["high"]
    orig = load_volume(C.ORIGINAL_VOLUMES / f"{base}_64.npz")
    aug_files = sorted(C.AUG_MAIN_VOLUMES.glob(f"{base}_aug*_64.npz"))[:5]
    vols = [("original", orig)] + [
        (f"aug {p.stem.split('_aug')[1][:2]}", load_volume(p)) for p in aug_files
    ]
    z = orig.shape[0] // 2
    fig, axes = plt.subplots(1, len(vols), figsize=(2.1 * len(vols), 2.9))
    for ax, (label, vol) in zip(axes, vols):
        zz = min(z, vol.shape[0] - 1)
        ax.imshow(vol[zz], cmap="magma", vmin=0, vmax=1)
        ax.set_title(label, fontsize=10,
                     fontweight="bold" if label == "original" else "normal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Topology-preserving augmentation of {base.replace('_', ' ')}  "
                 "(flip · rotate · elastic · intensity jitter)", y=1.04, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig_data_augmentation", SUBDIR)


def fig_persistence_diagrams() -> None:
    """Compute and plot H0/H1/H2 persistence diagrams for one apple per class."""
    import gudhi as gd

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    dim_colors = {0: "#2E8B57", 1: ACCENT, 2: "#E45756"}
    dim_labels = {0: r"$H_0$ components", 1: r"$H_1$ loops", 2: r"$H_2$ cavities"}

    for ax, g in zip(axes, C.CLASS_ORDER):
        vol = load_volume(C.ORIGINAL_VOLUMES / f"{REPS[g]}_64.npz")
        filt = 1.0 - vol
        cc = gd.CubicalComplex(dimensions=filt.shape,
                               top_dimensional_cells=filt.ravel(order="C"))
        cc.persistence(homology_coeff_field=2, min_persistence=0.0)
        max_d = 0.0
        for dim in (0, 1, 2):
            iv = cc.persistence_intervals_in_dimension(dim)
            if iv.size == 0:
                continue
            fin = iv[np.isfinite(iv[:, 1])]
            # keep the more persistent features so the plot is readable
            if fin.size:
                life = fin[:, 1] - fin[:, 0]
                keep = fin[life >= np.quantile(life, 0.6)]
                ax.scatter(keep[:, 0], keep[:, 1], s=16, alpha=0.6,
                           color=dim_colors[dim], label=dim_labels[dim], edgecolor="none")
                max_d = max(max_d, float(keep[:, 1].max()) if keep.size else 0.0)
        lim = max(max_d, 1.0)
        ax.plot([0, lim], [0, lim], color=INK, linewidth=1, linestyle="--")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("Birth"); ax.set_ylabel("Death")
        ax.set_title(f"{g.capitalize()}  ·  browning group", color=C.CLASS_COLORS[g])
        if g == "low":
            ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("Persistence diagrams of representative apples (cubical sublevel filtration)",
                 y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig_data_persistence_diagrams", SUBDIR)


def main() -> None:
    apply_report_style()
    fig_class_balance()
    fig_score_distribution()
    fig_composition()
    fig_3d_gallery()
    fig_slice_montage()
    fig_augmentation()
    fig_persistence_diagrams()


if __name__ == "__main__":
    main()
