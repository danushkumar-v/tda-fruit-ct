"""Shared plotting theme and helpers for report-quality figures.

A single `apply_report_style()` gives every figure a consistent, publication-grade
look (serif fonts, restrained grid, vector-friendly output). `save_fig()` always
writes both a high-DPI PNG (for slides / quick viewing) and a vector PDF (for the
LaTeX report) so figures stay crisp at any size.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLASS_COLORS, CLASS_ORDER, FIGURES_DIR


# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
def apply_report_style() -> None:
    """Apply a consistent publication theme to matplotlib."""
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.titlesize": 15,
            "figure.titleweight": "bold",
            "pdf.fonttype": 42,  # editable text in vector PDF
            "ps.fonttype": 42,
        }
    )


# Sequential palette for non-class series (kept distinct from the class palette).
ACCENT = "#2563EB"
ACCENT_2 = "#059669"
ACCENT_NEG = "#DC2626"
INK = "#111827"
MUTED = "#6B7280"


def class_palette(groups) -> list[str]:
    return [CLASS_COLORS.get(str(g), MUTED) for g in groups]


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def save_fig(fig, name: str, subdir: str | None = None) -> Path:
    """Save a figure as both PNG and PDF under report/figures[/subdir]."""
    out_dir = FIGURES_DIR / subdir if subdir else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"  saved {png.relative_to(FIGURES_DIR.parent)}  (+ .pdf)")
    return png


def load_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "browning_group" in df.columns:
        df["browning_group"] = df["browning_group"].astype(str)
    return df


def ordered_groups(present) -> list[str]:
    present = set(str(g) for g in present)
    return [g for g in CLASS_ORDER if g in present]


def topology_feature_columns(df: pd.DataFrame, include_intensity: bool = True,
                             include_pi: bool = True) -> list[str]:
    prefixes = ("H0_", "H1_", "H2_", "H3_")
    allowed = {"mean_intensity", "std_intensity"} if include_intensity else set()
    cols = []
    for col in df.columns:
        if not (col.startswith(prefixes) or col in allowed):
            continue
        if not include_pi and "_pi_" in col:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def pretty_feature(name: str) -> str:
    """Human-readable feature label for axis ticks."""
    name = name.replace("_", " ")
    name = re.sub(r"\bH(\d)\b", r"H$_\1$", name)
    return name


def per_class_metrics(y_true, y_pred, labels) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame(
        {"class": labels, "precision": p, "recall": r, "f1": f, "support": s}
    )
