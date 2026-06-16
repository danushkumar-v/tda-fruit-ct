"""Publication-grade pipeline / architecture flow diagram.

Renders the full RQ3 method as a numbered left-to-right spine with a parallel
feature-extraction split and a downward statistics branch. Output is a vector PDF
(plus PNG) suitable to drop straight into the LIPIcs report.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

from common import apply_report_style, save_fig, INK, MUTED

# Stage fill / edge colours (cool -> warm along the pipeline).
FILL = {
    "data": "#EAF1FB",
    "filt": "#E7F0FA",
    "homology": "#E9F7EF",
    "feat": "#FEF3E7",
    "model": "#F3EAFB",
    "eval": "#FDE9EA",
    "stat": "#F1F3F5",
}
EDGE = {
    "data": "#4C78A8",
    "filt": "#3B7DBF",
    "homology": "#2E8B57",
    "feat": "#E07B20",
    "model": "#8E44AD",
    "eval": "#E45756",
    "stat": "#6B7280",
}


def box(ax, cx, cy, w, h, title, lines, kind, number=None, fontsize=10):
    x0, y0 = cx - w / 2, cy - h / 2
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.6, edgecolor=EDGE[kind], facecolor=FILL[kind], zorder=2,
    )
    ax.add_patch(patch)
    ax.text(cx, y0 + h - 0.24, title, ha="center", va="top",
            fontsize=fontsize + 0.5, fontweight="bold", color=INK, zorder=3)
    if lines:
        ax.text(cx, y0 + h - 0.74, "\n".join(lines), ha="center", va="top",
                fontsize=fontsize - 1.5, color="#374151", zorder=3, linespacing=1.35)
    if number is not None:
        bx, by = x0 + 0.30, y0 + h + 0.26  # tab sitting just above the box
        cnum = Circle((bx, by), 0.22, facecolor=EDGE[kind],
                      edgecolor="white", linewidth=1.6, zorder=4)
        ax.add_patch(cnum)
        ax.text(bx, by, str(number), ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="white", zorder=5)
    return (cx, cy, w, h)


def arrow(ax, p1, p2, color=INK, style="-|>", rad=0.0, lw=1.8):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=16, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
        shrinkA=2, shrinkB=2,
    ))


def main() -> None:
    apply_report_style()
    fig, ax = plt.subplots(figsize=(15.5, 7.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ax.text(8, 7.75, "Topological pipeline for apple-CT ripeness / browning analysis",
            ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
    ax.text(8, 7.30, "Cubical persistent homology  →  diagram vectorisation  →  classification",
            ha="center", va="center", fontsize=11, color=MUTED, style="italic")

    yc = 4.7
    # Stage 1 — Data & augmentation
    b1 = box(ax, 1.65, yc, 2.8, 2.0, "Data & augmentation",
             ["120 original apples", "imbalance 109 / 8 / 3",
              "topology-preserving aug.", "balanced 109 / 101 / 106"],
             "data", number=1)
    # Stage 2 — Filtration
    b2 = box(ax, 4.55, yc, 2.2, 1.7, "Filtration",
             ["64³ CT volume", r"$f = 1 - I$", "(sublevel sets)"], "filt", number=2)
    # Stage 3 — Persistent homology
    b3 = box(ax, 7.55, yc, 2.5, 1.9, "Cubical PH (GUDHI)",
             ["persistence diagrams", r"$H_0$ components",
              r"$H_1$ loops", r"$H_2$ cavities"], "homology", number=3)
    # Stage 4 — Feature extraction (split)
    b4a = box(ax, 10.7, yc + 0.85, 2.7, 1.3, "Persistence images",
              ["8×8 grid · H₁, H₂"], "feat", number=4, fontsize=9.5)
    b4b = box(ax, 10.7, yc - 0.95, 2.7, 1.4, "Scalar summaries",
              ["counts · lifetimes", "Betti numbers"], "feat", fontsize=9.5)
    # Stage 5 — Classifier
    b5 = box(ax, 13.75, yc + 0.85, 2.0, 1.3, "Classifier",
             ["logistic", "regression"], "model", number=5, fontsize=9.5)
    # Stage 6 — Evaluation
    b6 = box(ax, 13.75, yc - 0.95, 2.0, 1.5, "Evaluation",
             ["grouped LOO-CV", "confusion · F1", "confound check"], "eval",
             number=6, fontsize=9.5)
    # Statistics branch (down from homology)
    bstat = box(ax, 7.55, 1.45, 3.2, 1.25, "Statistical tests",
                ["Spearman ρ · Kruskal–Wallis", "topology ↔ browning score"],
                "stat", fontsize=9.5)

    def right(b):  # right-edge midpoint
        return (b[0] + b[2] / 2, b[1])

    def left(b):
        return (b[0] - b[2] / 2, b[1])

    # Spine arrows
    arrow(ax, right(b1), left(b2))
    arrow(ax, right(b2), left(b3))
    # homology -> split
    arrow(ax, (b3[0] + b3[2] / 2, b3[1]), (b4a[0] - b4a[2] / 2, b4a[1]), rad=0.18)
    arrow(ax, (b3[0] + b3[2] / 2, b3[1]), (b4b[0] - b4b[2] / 2, b4b[1]), rad=-0.18)
    # features -> classifier (both feed the model)
    arrow(ax, right(b4a), left(b5))
    arrow(ax, (b4b[0] + b4b[2] / 2, b4b[1]),
          (b5[0] - b5[2] / 2, b5[1] - 0.25), rad=-0.15)
    # classifier -> evaluation
    arrow(ax, (b5[0], b5[1] - b5[3] / 2), (b6[0], b6[1] + b6[3] / 2), color=EDGE["eval"])
    # homology -> statistics branch
    arrow(ax, (b3[0], b3[1] - b3[3] / 2), (bstat[0], bstat[1] + bstat[3] / 2),
          color=EDGE["stat"], style="-|>", rad=0.0)

    # Footer caption
    ax.text(8, 0.32,
            "Persistence diagrams are vectorised two ways (images + scalar summaries); "
            "the classifier is evaluated with leakage-free grouped cross-validation.",
            ha="center", va="center", fontsize=9, color=MUTED, style="italic")

    save_fig(fig, "fig_pipeline_flow")


if __name__ == "__main__":
    main()
