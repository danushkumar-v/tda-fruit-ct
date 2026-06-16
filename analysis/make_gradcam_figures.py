"""3-D and Grad-CAM-equivalent explanation figures.

The classifier consumes topological features, not raw voxels, so a true neural
Grad-CAM does not apply. The equivalent explanations are:

  fig_gradcam_pi_activation   per-class logistic weights painted on the H1/H2
                              persistence-image grid (class-activation maps in
                              birth/persistence space)
  fig_gradcam_sample_contrib  one sample: persistence image x class weights ->
                              contribution map
  fig_gradcam_3d_overlay      actual 3-D CT volumes with the internal
                              low-density / cavity overlay that H2 keys on
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
from common import (
    apply_report_style, save_fig, load_features, topology_feature_columns, INK, MUTED,
)

SUBDIR = "gradcam"
REPS_PROB = {}  # filled at fit time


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


def fit():
    df = load_features(C.PRIMARY_FEATURES).dropna(subset=["browning_group"]).reset_index(drop=True)
    cols = topology_feature_columns(df, include_intensity=True, include_pi=True)
    model = build_model()
    x, y = df[cols], df["browning_group"].astype(str)
    model.fit(x, y)
    return df, model, x, y, cols


def pi_cols(cols, dim):
    import re
    pat = re.compile(rf"^H{dim}_pi_(\d+)$")
    found = sorted((int(m.group(1)), c) for c in cols if (m := pat.match(c)))
    return [c for _, c in found]


def pi_res(cols, dim):
    n = len(pi_cols(cols, dim))
    r = int(math.sqrt(n))
    return r if n and r * r == n else None


def _signed_lim(a):
    return max(float(np.nanmax(np.abs(a))) if a.size else 1.0, 1e-9)


# --------------------------------------------------------------------------- #
def fig_pi_activation(model, cols) -> None:
    lr = model.named_steps["logisticregression"]
    classes = list(lr.classes_)
    order = [c for c in C.CLASS_ORDER if c in classes]
    dims = [d for d in (1, 2) if pi_res(cols, d)]

    fig, axes = plt.subplots(len(dims), len(order),
                             figsize=(3.6 * len(order), 3.4 * len(dims)), squeeze=False)
    for r, dim in enumerate(dims):
        res = pi_res(cols, dim)
        idx = [cols.index(c) for c in pi_cols(cols, dim)]
        maps = {cl: lr.coef_[classes.index(cl), idx].reshape(res, res) for cl in order}
        lim = _signed_lim(np.array(list(maps.values())))
        for c, cl in enumerate(order):
            ax = axes[r, c]
            im = ax.imshow(maps[cl], cmap="coolwarm", origin="lower",
                           vmin=-lim, vmax=lim, extent=[0, 1, 0, 1], aspect="auto")
            ax.set_title(f"$H_{dim}$  ·  {cl.capitalize()}", color=C.CLASS_COLORS[cl])
            ax.set_xlabel("Birth"); ax.set_ylabel("Persistence")
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Grad-CAM-equivalent persistence-image activation maps\n"
                 "(logistic weights in birth/persistence space; red = pushes toward class)",
                 y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig_gradcam_pi_activation", SUBDIR)


def fig_sample_contrib(df, model, x, y, cols) -> None:
    lr = model.named_steps["logisticregression"]
    classes = list(lr.classes_)
    z = model.named_steps["standardscaler"].transform(
        model.named_steps["simpleimputer"].transform(x))
    proba = model.predict_proba(x)
    preds = model.predict(x)

    dim = 2 if pi_res(cols, 2) else 1
    res = pi_res(cols, dim)
    idx = [cols.index(c) for c in pi_cols(cols, dim)]

    # most confident correctly-classified 'high' sample
    high_mask = (y.to_numpy() == "high") & (preds == "high")
    if not high_mask.any():
        high_mask = y.to_numpy() == "high"
    ci = classes.index("high")
    cand = np.where(high_mask)[0]
    sel = cand[np.argmax(proba[cand, ci])]

    pi_img = x.iloc[sel][pi_cols(cols, dim)].to_numpy(float).reshape(res, res)
    weights = lr.coef_[ci, idx].reshape(res, res)
    contrib = (z[sel, idx] * lr.coef_[ci, idx]).reshape(res, res)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [
        (pi_img, "magma", None, f"Persistence image ($H_{dim}$)\n{df.iloc[sel]['selected_id']}"),
        (weights, "coolwarm", _signed_lim(weights), "Class weights (toward 'high')"),
        (contrib, "coolwarm", _signed_lim(contrib), f"Contribution map  ·  p={proba[sel, ci]:.2f}"),
    ]
    for ax, (data, cmap, lim, title) in zip(axes, panels):
        kw = dict(origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap=cmap)
        if lim is not None:
            kw.update(vmin=-lim, vmax=lim)
        im = ax.imshow(data, **kw)
        ax.set_title(title); ax.set_xlabel("Birth"); ax.set_ylabel("Persistence")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Per-sample Grad-CAM-equivalent TDA contribution", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig_gradcam_sample_contrib", SUBDIR)


def _locate_volume(file_name, source):
    # low_supplemental volumes are the original low apples; med/high are augmented.
    if source == "low_supplemental":
        cands = [C.ORIGINAL_VOLUMES, C.AUG_LOW_VOLUMES, C.AUG_MAIN_VOLUMES]
    else:
        cands = [C.AUG_MAIN_VOLUMES, C.AUG_LOW_VOLUMES, C.ORIGINAL_VOLUMES]
    for d in cands:
        p = d / file_name
        if p.exists():
            return p
    return None


def fig_3d_overlay(df, model, x, y) -> None:
    from skimage import measure

    preds = model.predict(x)
    proba = model.predict_proba(x)
    classes = list(model.named_steps["logisticregression"].classes_)
    order = [c for c in C.CLASS_ORDER if c in classes]

    chosen = []
    for cl in order:
        ci = classes.index(cl)
        mask = (y.to_numpy() == cl) & (preds == cl)
        if not mask.any():
            mask = y.to_numpy() == cl
        cand = np.where(mask)[0]
        chosen.append((cl, cand[np.argmax(proba[cand, ci])]))

    fig = plt.figure(figsize=(13.5, 5.2))
    for i, (cl, si) in enumerate(chosen):
        row = df.iloc[si]
        path = _locate_volume(str(row["file"]), str(row.get("source_dataset", "")))
        if path is None:
            continue
        vol = np.clip(np.nan_to_num(np.load(path, allow_pickle=True)["volume"].astype(np.float32)), 0, 1)
        verts, faces, _, _ = measure.marching_cubes(vol, level=0.18, step_size=2)

        # interior low-density (cavity-like) focus points
        body = vol > max(0.08, float(np.percentile(vol, 55)))
        coords = np.argwhere(body)
        ctr = coords.mean(0); rad = np.maximum(np.abs(coords - ctr).max(0), 1.0)
        g = np.indices(vol.shape, dtype=np.float32)
        ell = (((g[0] - ctr[0]) / rad[0]) ** 2 + ((g[1] - ctr[1]) / rad[1]) ** 2
               + ((g[2] - ctr[2]) / rad[2]) ** 2) <= 0.78
        thr = float(np.percentile(vol[ell], 38)) if ell.any() else 0.35
        foc = np.argwhere(ell & (vol <= thr))
        if len(foc) > 1500:
            rng = np.random.default_rng(0)
            foc = foc[rng.choice(len(foc), 1500, replace=False)]

        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.plot_trisurf(verts[:, 2], verts[:, 1], faces, verts[:, 0],
                        color="#D1D5DB", alpha=0.18, linewidth=0, shade=True)
        if len(foc):
            ax.scatter(foc[:, 2], foc[:, 1], foc[:, 0], c="#DC2626", s=4, alpha=0.5,
                       depthshade=False)
        ci = classes.index(cl)
        ax.set_title(f"{cl.capitalize()}  ·  {row['selected_id']}\n"
                     f"pred={preds[si]}, p={proba[si, ci]:.2f}", fontsize=9.5,
                     color=C.CLASS_COLORS[cl])
        ax.view_init(elev=22, azim=45); ax.set_axis_off()
        ax.set_box_aspect(vol.shape[::-1])
    fig.suptitle("3-D CT Grad-CAM-equivalent: internal low-density / cavity focus "
                 "(red) that H2 topology measures", y=1.0)
    fig.tight_layout()
    save_fig(fig, "fig_gradcam_3d_overlay", SUBDIR)


def main() -> None:
    apply_report_style()
    df, model, x, y, cols = fit()
    fig_pi_activation(model, cols)
    fig_sample_contrib(df, model, x, y, cols)
    fig_3d_overlay(df, model, x, y)


if __name__ == "__main__":
    main()
