"""Performance / results visualizations for the report.

Built from the real per-sample prediction tables so every number is reproducible:

  fig_perf_accuracy_comparison   original vs augmented vs grouped-CV (+ baselines)
  fig_perf_confusion             confusion matrices, original vs augmented
  fig_perf_confusion_grouped     honest grouped leave-one-apple-out confusion
  fig_perf_per_class_f1          per-class precision/recall/F1, original vs augmented
  fig_perf_f1_improvement        dumbbell: per-class F1 lift from augmentation
  fig_perf_confound              dataset-origin confound check panel
  fig_perf_feature_correlation   strongest topology<->browning correlations
  fig_perf_feature_importance    strongest model drivers (logistic coefficients)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix

import config as C
from common import (
    apply_report_style, save_fig, per_class_metrics, pretty_feature,
    ACCENT, ACCENT_2, ACCENT_NEG, INK, MUTED,
)

SUBDIR = "performance"
LABELS = C.CLASS_ORDER


def _preds(exp_key: str):
    df = pd.read_csv(C.EXPERIMENTS[exp_key]["dir"] / "ripeness_group_predictions.csv")
    return df["browning_group"].astype(str), df["predicted_browning_group"].astype(str)


def _majority_baseline(y_true) -> float:
    return float(pd.Series(y_true).value_counts(normalize=True).max())


# --------------------------------------------------------------------------- #
def fig_accuracy_comparison() -> None:
    keys = ["original", "augmented", "grouped"]
    accs, base, labels = [], [], []
    for k in keys:
        yt, yp = _preds(k)
        accs.append(accuracy_score(yt, yp))
        base.append(_majority_baseline(yt))
        labels.append(C.EXPERIMENTS[k]["label"])

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = np.arange(len(keys))
    w = 0.4
    colors = ["#B9C6D6", ACCENT_2, "#8E44AD"]
    bars = ax.bar(x - w / 2, accs, w, color=colors, edgecolor=INK, label="Model accuracy")
    bbars = ax.bar(x + w / 2, base, w, color="#E5E7EB", edgecolor=MUTED,
                   hatch="///", label="Majority-class baseline")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontweight="bold", fontsize=10)
    ax.bar_label(bbars, fmt="%.3f", padding=3, fontsize=9, color=MUTED)

    # improvement arrow original -> augmented
    ax.annotate("", xy=(1 - w / 2, accs[1] + 0.03), xytext=(0 - w / 2, accs[0] + 0.03),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT_2, lw=2))
    ax.text(0.5, max(accs[:2]) + 0.10, f"+{accs[1] - accs[0]:.3f}", ha="center",
            color=ACCENT_2, fontweight="bold", fontsize=11)

    ax.set_xticks(x, labels, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("3-class accuracy")
    ax.set_title("Augmentation lifts balanced 3-class accuracy")
    ax.legend(loc="lower left")
    ax.text(2, 0.86,
            "grouped CV removes\naugmentation leakage\n(honest lower bound)",
            ha="center", fontsize=8.5, color=MUTED, style="italic", linespacing=1.3)
    save_fig(fig, "fig_perf_accuracy_comparison", SUBDIR)


def _plot_cm(ax, yt, yp, title, cmap):
    cm = confusion_matrix(yt, yp, labels=LABELS)
    cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(3), [l.capitalize() for l in LABELS])
    ax.set_yticks(range(3), [l.capitalize() for l in LABELS])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else INK, fontsize=9.5)
    ax.grid(False)
    return im


def fig_confusion() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    yt, yp = _preds("original")
    _plot_cm(axes[0], yt, yp, f"Original (imbalanced)\nacc = {accuracy_score(yt, yp):.3f}", "Blues")
    yt, yp = _preds("augmented")
    im = _plot_cm(axes[1], yt, yp, f"Augmented (balanced)\nacc = {accuracy_score(yt, yp):.3f}", "Greens")
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label="row-normalised rate")
    fig.suptitle("Confusion matrices: augmentation lets the model recover medium & high", y=1.02)
    save_fig(fig, "fig_perf_confusion", SUBDIR)


def fig_confusion_grouped() -> None:
    yt, yp = _preds("grouped")
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _plot_cm(ax, yt, yp, f"Augmented + grouped leave-one-apple-out CV\nacc = {accuracy_score(yt, yp):.3f}", "Purples")
    fig.tight_layout()
    save_fig(fig, "fig_perf_confusion_grouped", SUBDIR)


def fig_per_class_f1() -> None:
    yt_o, yp_o = _preds("original")
    yt_a, yp_a = _preds("augmented")
    mo = per_class_metrics(yt_o, yp_o, LABELS)
    ma = per_class_metrics(yt_a, yp_a, LABELS)

    metrics = ["precision", "recall", "f1"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    x = np.arange(len(LABELS))
    w = 0.38
    for ax, met in zip(axes, metrics):
        ax.bar(x - w / 2, mo[met], w, color="#B9C6D6", edgecolor="#4C78A8", label="Original")
        ax.bar(x + w / 2, ma[met], w, color=ACCENT_2, edgecolor=INK, label="Augmented")
        ax.set_xticks(x, [l.capitalize() for l in LABELS])
        ax.set_title(met.capitalize())
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("score")
    axes[0].legend(loc="upper left")
    fig.suptitle("Per-class precision / recall / F1 — minority classes recovered after augmentation", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig_perf_per_class_f1", SUBDIR)


def fig_f1_improvement() -> None:
    yt_o, yp_o = _preds("original")
    yt_a, yp_a = _preds("augmented")
    f_o = per_class_metrics(yt_o, yp_o, LABELS)["f1"].to_numpy()
    f_a = per_class_metrics(yt_a, yp_a, LABELS)["f1"].to_numpy()

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(len(LABELS))
    for i in range(len(LABELS)):
        ax.plot([f_o[i], f_a[i]], [y[i], y[i]], color="#9CA3AF", lw=2, zorder=1)
    ax.scatter(f_o, y, s=130, color="#B9C6D6", edgecolor="#4C78A8", zorder=2, label="Original")
    ax.scatter(f_a, y, s=130, color=ACCENT_2, edgecolor=INK, zorder=2, label="Augmented")
    for i in range(len(LABELS)):
        ax.annotate(f"+{f_a[i] - f_o[i]:.2f}", (max(f_o[i], f_a[i]) + 0.03, y[i]),
                    va="center", fontsize=9, color=ACCENT_2, fontweight="bold")
    ax.set_yticks(y, [l.capitalize() for l in LABELS])
    ax.set_xlim(-0.02, 1.12)
    ax.set_xlabel("F1 score")
    ax.set_title("Per-class F1 lift from augmentation")
    ax.legend(loc="lower right")
    save_fig(fig, "fig_perf_f1_improvement", SUBDIR)


def fig_confound() -> None:
    h = C.HEADLINE
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    names = ["Browning class\n(grouped CV)", "Dataset of origin\n(same features)", "Majority baseline\n(origin)"]
    vals = [h["grouped_acc"], h["grouped_confound_acc"], h["grouped_confound_baseline"]]
    colors = ["#8E44AD", ACCENT_NEG, "#E5E7EB"]
    bars = ax.bar(names, vals, color=colors, edgecolor=INK)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("accuracy")
    ax.set_title("Confound check: the same features separate dataset-of-origin perfectly")
    ax.text(0.5, 0.40,
            "Origin is trivially separable (1.00),\nso part of the augmented gain may reflect\n"
            "data source, not ripeness — reported as a limitation.",
            ha="center", fontsize=9, color=MUTED, style="italic", linespacing=1.4)
    save_fig(fig, "fig_perf_confound", SUBDIR)


def fig_feature_correlation() -> None:
    corr = pd.read_csv(C.EXPERIMENTS["grouped"]["dir"] / "ripeness_browning_correlation_results.csv")
    corr["abs"] = corr["correlation_with_browning_score"].abs()
    top = corr.sort_values("abs", ascending=False).head(10).sort_values("correlation_with_browning_score")
    colors = np.where(top["correlation_with_browning_score"] >= 0, ACCENT_2, ACCENT_NEG)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.barh([pretty_feature(f) for f in top["topological_feature"]],
            top["correlation_with_browning_score"], color=colors, edgecolor=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Spearman correlation with browning score")
    ax.set_title("Strongest topological associations with browning")
    ax.text(0.03, 0.95, "All shown: p < 1e-40", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=MUTED, style="italic")
    save_fig(fig, "fig_perf_feature_correlation", SUBDIR)


def fig_feature_importance() -> None:
    coefs = pd.read_csv(C.EXPERIMENTS["grouped"]["dir"] / "model_explanations" / "model_coefficients.csv")
    imp = (coefs.groupby("feature")["abs_coefficient"].mean()
           .sort_values(ascending=False).head(15).sort_values())
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.barh([pretty_feature(f) for f in imp.index], imp.values, color=ACCENT, edgecolor=INK)
    ax.set_xlabel("Mean |standardised logistic-regression coefficient|")
    ax.set_title("Top model drivers across browning classes")
    save_fig(fig, "fig_perf_feature_importance", SUBDIR)


def main() -> None:
    apply_report_style()
    fig_accuracy_comparison()
    fig_confusion()
    fig_confusion_grouped()
    fig_per_class_f1()
    fig_f1_improvement()
    fig_confound()
    fig_feature_correlation()
    fig_feature_importance()


if __name__ == "__main__":
    main()
