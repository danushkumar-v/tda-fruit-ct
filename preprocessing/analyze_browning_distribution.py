"""
analyze_browning_distribution.py

Distribution analysis for the Kanzi apple CT browning scores.

Purpose:
1. Inspect the full browning score distribution.
2. Show why a balanced low/medium/high subset is not ideal for this dataset.
3. Save CSV summaries and plots for the report.

Required packages:
    pip install numpy pandas matplotlib

Run:
    python analyze_browning_distribution.py
"""

from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# CONFIG: FILL IN ONLY THIS PART
# ============================================================

# IMPORTANT for Windows:
# Use D:\Folder\file.csv, not D:Folder\file.csv
BROWNING_SCORES_CSV = Path(r"D:\Topological Data Analysis\browning_scores.csv")

OUTPUT_DIR = Path(r"D:\Topological Data Analysis\TDA_Apple_CT\browning_distribution_analysis")

# Leave as None unless automatic column detection fails.
ID_COLUMN = None
SCORE_COLUMN = None


# ============================================================
# SCRIPT
# ============================================================

def auto_detect_columns(df, id_col=None, score_col=None):
    """Detect apple ID and browning score columns."""
    cols = list(df.columns)

    if score_col is None:
        named_score_cols = [
            c for c in cols
            if any(term in c.lower() for term in ["brown", "browning", "score", "label"])
        ]

        numeric_score_cols = []
        for c in cols:
            values = pd.to_numeric(
                df[c].astype(str).str.replace(",", ".", regex=False),
                errors="coerce"
            )
            valid = values.dropna()
            if len(valid) > 0 and valid.between(1, 10).mean() > 0.8:
                numeric_score_cols.append(c)

        if named_score_cols:
            score_col = named_score_cols[0]
        elif numeric_score_cols:
            score_col = numeric_score_cols[0]
        else:
            raise ValueError("Could not detect browning score column. Set SCORE_COLUMN.")

    if id_col is None:
        named_id_cols = [
            c for c in cols
            if c != score_col and any(term in c.lower() for term in ["apple", "sample", "id", "file", "name", "nr"])
        ]

        if named_id_cols:
            id_col = named_id_cols[0]
        else:
            possible = [c for c in cols if c != score_col]
            if not possible:
                raise ValueError("Could not detect apple ID column. Set ID_COLUMN.")
            id_col = possible[0]

    print(f"Using ID column: {id_col}")
    print(f"Using score column: {score_col}")
    return id_col, score_col


def browning_group_from_score(score):
    if score <= 3:
        return "low"
    if score <= 6:
        return "medium"
    return "high"


def load_browning_scores(csv_path):
    df = pd.read_csv(csv_path)
    id_col, score_col = auto_detect_columns(df, ID_COLUMN, SCORE_COLUMN)

    out = pd.DataFrame()
    out["apple_id"] = df[id_col].astype(str)
    out["browning_score"] = pd.to_numeric(
        df[score_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    out = out.dropna(subset=["browning_score"]).copy()
    out["browning_score"] = out["browning_score"].astype(float)
    out["browning_group"] = out["browning_score"].apply(browning_group_from_score)

    return out


def save_score_distribution(df, out_dir):
    score_counts = (
        df["browning_score"]
        .value_counts()
        .sort_index()
        .rename_axis("browning_score")
        .reset_index(name="count")
    )

    score_counts["percentage"] = score_counts["count"] / score_counts["count"].sum() * 100
    score_counts.to_csv(out_dir / "score_distribution.csv", index=False)

    return score_counts


def save_group_distribution(df, out_dir):
    order = ["low", "medium", "high"]

    group_counts = (
        df["browning_group"]
        .value_counts()
        .reindex(order)
        .fillna(0)
        .astype(int)
        .rename_axis("browning_group")
        .reset_index(name="count")
    )

    group_counts["percentage"] = group_counts["count"] / group_counts["count"].sum() * 100
    group_counts.to_csv(out_dir / "group_distribution.csv", index=False)

    return group_counts


def plot_score_distribution(score_counts, out_dir):
    plt.figure(figsize=(7, 4))
    plt.bar(score_counts["browning_score"].astype(str), score_counts["count"])
    plt.xlabel("Visual browning score")
    plt.ylabel("Number of apples")
    plt.title("Distribution of visual browning scores")
    plt.tight_layout()
    plt.savefig(out_dir / "browning_score_distribution.png", dpi=150)
    plt.close()


def plot_group_distribution(group_counts, out_dir):
    plt.figure(figsize=(6, 4))
    plt.bar(group_counts["browning_group"], group_counts["count"])
    plt.xlabel("Browning group")
    plt.ylabel("Number of apples")
    plt.title("Distribution of low, medium and high browning groups")
    plt.tight_layout()
    plt.savefig(out_dir / "browning_group_distribution.png", dpi=150)
    plt.close()


def plot_score_box_like_summary(df, out_dir):
    """Simple strip plot of all scores for quick visual inspection."""
    y = np.ones(len(df))
    jitter = np.linspace(-0.05, 0.05, len(df))

    plt.figure(figsize=(7, 2.5))
    plt.scatter(df["browning_score"], y + jitter, alpha=0.7)
    plt.yticks([])
    plt.xlabel("Visual browning score")
    plt.title("All apple browning scores")
    plt.tight_layout()
    plt.savefig(out_dir / "browning_score_strip_plot.png", dpi=150)
    plt.close()


def write_summary(df, score_counts, group_counts, out_dir):
    summary_stats = {
        "n_apples": int(len(df)),
        "min_score": float(df["browning_score"].min()),
        "max_score": float(df["browning_score"].max()),
        "mean_score": float(df["browning_score"].mean()),
        "median_score": float(df["browning_score"].median()),
        "std_score": float(df["browning_score"].std()),
    }

    with open(out_dir / "summary_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    score_lines = "\n".join(
        f"- score {row.browning_score:g}: {row['count']} apples ({row.percentage:.1f}%)"
        for _, row in score_counts.iterrows()
    )

    group_lines = "\n".join(
        f"- {row.browning_group}: {row['count']} apples ({row.percentage:.1f}%)"
        for _, row in group_counts.iterrows()
    )

    high_count = int(group_counts.loc[group_counts["browning_group"] == "high", "count"].iloc[0])
    medium_count = int(group_counts.loc[group_counts["browning_group"] == "medium", "count"].iloc[0])
    low_count = int(group_counts.loc[group_counts["browning_group"] == "low", "count"].iloc[0])

    recommendation = (
        "Because the browning score distribution is imbalanced, especially for high browning scores, "
        "using all apples is preferable to forcing a balanced subset. "
        "The browning score should mainly be analysed as a continuous or ordinal variable."
    )

    if high_count < 10 or medium_count < 10:
        recommendation += (
            " A balanced 10/10/10 low-medium-high subset is not possible with this grouping, "
            f"because the dataset contains {low_count} low, {medium_count} medium, and {high_count} high apples."
        )

    md = f"""# Browning Score Distribution Analysis

## Summary statistics

- Number of apples: {summary_stats["n_apples"]}
- Minimum score: {summary_stats["min_score"]:.2f}
- Maximum score: {summary_stats["max_score"]:.2f}
- Mean score: {summary_stats["mean_score"]:.2f}
- Median score: {summary_stats["median_score"]:.2f}
- Standard deviation: {summary_stats["std_score"]:.2f}

## Distribution by exact browning score

{score_lines}

## Distribution by browning group

Group definition:

- low: score 1 to 3
- medium: score 4 to 6
- high: score 7 to 10

{group_lines}

## Recommendation for the TDA project

{recommendation}

## Generated files

- `score_distribution.csv`
- `group_distribution.csv`
- `summary_stats.json`
- `browning_score_distribution.png`
- `browning_group_distribution.png`
- `browning_score_strip_plot.png`
"""
    (out_dir / "DISTRIBUTION_SUMMARY.md").write_text(md, encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not BROWNING_SCORES_CSV.exists():
        raise FileNotFoundError(
            f"BROWNING_SCORES_CSV not found: {BROWNING_SCORES_CSV}\n"
            "Check the path. On Windows, use D:\\Folder\\file.csv, not D:Folder\\file.csv."
        )

    print("Loading browning scores...")
    df = load_browning_scores(BROWNING_SCORES_CSV)

    print(f"Number of apples: {len(df)}")
    print("\nScore distribution:")
    print(df["browning_score"].value_counts().sort_index())

    print("\nGroup distribution:")
    print(df["browning_group"].value_counts())

    score_counts = save_score_distribution(df, OUTPUT_DIR)
    group_counts = save_group_distribution(df, OUTPUT_DIR)

    plot_score_distribution(score_counts, OUTPUT_DIR)
    plot_group_distribution(group_counts, OUTPUT_DIR)
    plot_score_box_like_summary(df, OUTPUT_DIR)

    write_summary(df, score_counts, group_counts, OUTPUT_DIR)

    print("\nDone.")
    print(f"Saved distribution analysis to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
