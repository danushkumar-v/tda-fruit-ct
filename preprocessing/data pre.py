"""
make_group_dataset.py

Creates one shareable zip file for the TDA apple CT project.

What it does:
1. Reads the Zenodo CT scans from a local zip file or extracted folder.
2. Reads browning_scores.csv.
3. Selects a balanced subset:
   low browning: score 1 to 3
   medium browning: score 4 to 6
   high browning: score 7 to 10
4. Downsamples selected CT volumes to 128x128x128 by default.
5. Saves compressed .npz files, preview images, metadata, requirements.txt and README.md.
6. Creates one final zip file for your group.

Before running:
pip install numpy pandas tifffile scikit-image matplotlib tqdm
"""

from pathlib import Path
import json
import re
import shutil
import tempfile
import zipfile
from difflib import SequenceMatcher

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from skimage.transform import resize
from tqdm import tqdm


# ============================================================
# FILL IN ONLY THIS PART
# ============================================================

# Can be either:
# 1. Path to CT_fdk_reconstructions.zip
# 2. Path to the already extracted CT folder
CT_SOURCE = Path(r"D:\Topological Data Analysis\CT_fdk_reconstructions.zip")
# Path to browning_scores.csv
BROWNING_SCORES_CSV = Path(r"D:\Topological Data Analysis\browning_scores.csv")

# Where the processed folder and final zip should be created
OUTPUT_PARENT_DIR = Path(r"D:\Topological Data Analysis\TDA_Apple_CT")

# Name of the output folder and zip file
DATASET_NAME = "tda_apple_ct_group_dataset"

# Recommended first version for your group
RESOLUTIONS = [128]

# Optional later, only if computation with GUDHI is feasible:
# RESOLUTIONS = [128, 192]

N_LOW = 4
N_MEDIUM = 4
N_HIGH = 4

RANDOM_SEED = 42

# Leave these as None first.
# Only fill them in if automatic column detection fails.
ID_COLUMN = None
SCORE_COLUMN = None

# If True, deletes the old processed output folder before creating a new one.
OVERWRITE_OUTPUT = True


# ============================================================
# CODE BELOW: normally no need to edit
# ============================================================

TIFF_SUFFIXES = (".tif", ".tiff")


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def normalize_text(x):
    x = str(x).lower()
    x = Path(x).stem
    return re.sub(r"[^a-z0-9]+", "", x)


def extract_numbers(x):
    return [int(n.lstrip("0") or "0") for n in re.findall(r"\d+", str(x))]


def auto_detect_columns(df, id_col=None, score_col=None):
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
            raise ValueError(
                "Could not detect browning score column. "
                "Open browning_scores.csv and set SCORE_COLUMN at the top of this script."
            )

    if id_col is None:
        named_id_cols = [
            c for c in cols
            if c != score_col and any(term in c.lower() for term in ["apple", "sample", "id", "file", "name"])
        ]

        if named_id_cols:
            id_col = named_id_cols[0]
        else:
            possible = [c for c in cols if c != score_col]
            if not possible:
                raise ValueError(
                    "Could not detect apple ID column. "
                    "Open browning_scores.csv and set ID_COLUMN at the top of this script."
                )
            id_col = possible[0]

    print(f"Using ID column: {id_col}")
    print(f"Using score column: {score_col}")

    return id_col, score_col


def load_scores(csv_path):
    df = pd.read_csv(csv_path)
    id_col, score_col = auto_detect_columns(df, ID_COLUMN, SCORE_COLUMN)

    scores = pd.DataFrame()
    scores["apple_id_raw"] = df[id_col].astype(str)
    scores["apple_id_norm"] = scores["apple_id_raw"].apply(normalize_text)
    scores["apple_id_numbers"] = scores["apple_id_raw"].apply(extract_numbers)

    scores["browning_score"] = pd.to_numeric(
        df[score_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    scores = scores.dropna(subset=["browning_score"]).copy()
    scores["browning_score"] = scores["browning_score"].astype(float)

    def group_score(score):
        if score <= 3:
            return "low"
        if score <= 6:
            return "medium"
        return "high"

    scores["browning_group"] = scores["browning_score"].apply(group_score)

    return scores


def group_tiff_names(names):
    names = sorted(names, key=natural_key)

    by_parent = {}
    for name in names:
        parent = str(Path(name).parent)
        by_parent.setdefault(parent, []).append(name)

    parent_groups = {
        parent: files
        for parent, files in by_parent.items()
        if len(files) > 1
    }

    if 20 <= len(parent_groups) <= 300:
        return parent_groups

    if 20 <= len(names) <= 300:
        return {str(Path(name).with_suffix("")): [name] for name in names}

    by_prefix = {}
    for name in names:
        p = Path(name)
        prefix = re.sub(r"([_-]?(slice|z)?[_-]?\d{3,6})$", "", p.stem, flags=re.IGNORECASE)
        key = str(p.parent / prefix)
        by_prefix.setdefault(key, []).append(name)

    prefix_groups = {
        prefix: sorted(files, key=natural_key)
        for prefix, files in by_prefix.items()
        if len(files) > 1
    }

    if prefix_groups:
        return prefix_groups

    raise RuntimeError("Could not group TIFF files into CT stacks.")


def discover_stacks(ct_source):
    if ct_source.is_file() and ct_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(ct_source, "r") as zf:
            names = [
                info.filename
                for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(TIFF_SUFFIXES)
            ]
        source_type = "zip"

    elif ct_source.is_dir():
        paths = [
            str(p.relative_to(ct_source))
            for p in ct_source.rglob("*")
            if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES
        ]
        names = paths
        source_type = "folder"

    else:
        raise FileNotFoundError(f"CT_SOURCE does not exist or is not valid: {ct_source}")

    if not names:
        raise RuntimeError("No TIFF files found in CT_SOURCE.")

    stacks = group_tiff_names(names)

    print(f"Detected CT source type: {source_type}")
    print(f"Detected number of CT stacks: {len(stacks)}")

    return source_type, stacks


def stack_diagnostics(stacks):
    rows = []
    for key, members in stacks.items():
        rows.append({
            "stack_key": key,
            "stack_norm": normalize_text(key),
            "stack_numbers": ";".join(map(str, extract_numbers(key))),
            "n_tiff_files": len(members),
            "first_file": members[0],
        })
    return pd.DataFrame(rows)


def match_scores_to_stacks(scores, stacks):
    stack_df = stack_diagnostics(stacks)

    matched_rows = []

    for _, score_row in scores.iterrows():
        apple_norm = score_row["apple_id_norm"]
        apple_numbers = score_row["apple_id_numbers"]

        candidates = []

        for _, stack_row in stack_df.iterrows():
            stack_key = stack_row["stack_key"]
            stack_norm = stack_row["stack_norm"]
            stack_numbers = extract_numbers(stack_key)

            score = 0

            if len(apple_norm) >= 3:
                if apple_norm == stack_norm:
                    score += 100
                elif apple_norm in stack_norm or stack_norm in apple_norm:
                    score += 70

            if apple_numbers:
                for n in apple_numbers:
                    if n in stack_numbers:
                        score += 60

            score += 20 * SequenceMatcher(None, apple_norm, stack_norm).ratio()

            if score >= 60:
                candidates.append((score, stack_row))

        candidates = sorted(candidates, key=lambda x: x[0], reverse=True)

        if candidates:
            best_score, best_stack = candidates[0]

            matched_rows.append({
                "apple_id_raw": score_row["apple_id_raw"],
                "apple_id_norm": score_row["apple_id_norm"],
                "browning_score": score_row["browning_score"],
                "browning_group": score_row["browning_group"],
                "stack_key": best_stack["stack_key"],
                "n_tiff_files": int(best_stack["n_tiff_files"]),
                "match_score": round(float(best_score), 2),
            })

    matched = pd.DataFrame(matched_rows)

    if matched.empty:
        raise RuntimeError(
            "Could not match browning_scores.csv to CT stack names. "
            "Check metadata/diagnostic_scores_preview.csv and metadata/diagnostic_stack_keys.csv."
        )

    matched = matched.drop_duplicates(subset=["stack_key"]).copy()

    print(f"Matched apples: {len(matched)}")

    return matched


def select_subset(matched):
    rng = RANDOM_SEED

    targets = {
        "low": N_LOW,
        "medium": N_MEDIUM,
        "high": N_HIGH,
    }

    selected_parts = []

    for group, n in targets.items():
        group_df = matched[matched["browning_group"] == group].copy()

        if len(group_df) == 0:
            print(f"Warning: no apples found for group {group}")
            continue

        if len(group_df) < n:
            print(f"Warning: requested {n} apples for {group}, but only found {len(group_df)}")
            selected = group_df
        else:
            selected = group_df.sample(n=n, random_state=rng)

        selected_parts.append(selected)

    if not selected_parts:
        raise RuntimeError("No apples were selected.")

    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sort_values(["browning_group", "browning_score", "apple_id_raw"]).reset_index(drop=True)

    selected["selected_id"] = [
        f"apple_{i + 1:03d}_{row.browning_group}_score_{int(round(row.browning_score))}"
        for i, row in selected.iterrows()
    ]

    return selected


def extract_stack_from_zip(zip_path, members, temp_dir):
    extracted = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in members:
            target = temp_dir / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)

    return sorted(extracted, key=natural_key)


def get_stack_paths_from_folder(root, members):
    return sorted([root / m for m in members], key=natural_key)


def load_tiff_stack(paths):
    if len(paths) == 1:
        volume = tifffile.imread(paths[0])
        if volume.ndim == 2:
            volume = volume[np.newaxis, :, :]
        return volume

    slices = []
    for p in paths:
        img = tifffile.imread(p)
        if img.ndim != 2:
            raise ValueError(f"Expected 2D TIFF slice, got shape {img.shape} in {p}")
        slices.append(img)

    return np.stack(slices, axis=0)


def normalize_volume(volume):
    volume = volume.astype(np.float32)

    lo = np.percentile(volume, 0.5)
    hi = np.percentile(volume, 99.5)

    if hi <= lo:
        raise ValueError("Invalid intensity range during normalization.")

    volume = np.clip(volume, lo, hi)
    volume = (volume - lo) / (hi - lo)

    return volume.astype(np.float32)


def downsample_volume(volume, resolution):
    volume_small = resize(
        volume,
        output_shape=(resolution, resolution, resolution),
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    )
    return volume_small.astype(np.float32)


def save_preview(volume, out_path, title):
    z, y, x = volume.shape

    preview_slices = [
        ("axial", volume[z // 2, :, :]),
        ("coronal", volume[:, y // 2, :]),
        ("sagittal", volume[:, :, x // 2]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    for ax, (name, img) in zip(axes, preview_slices):
        ax.imshow(img, cmap="gray")
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_readme(output_dir, selected):
    readme = f"""# TDA Apple CT Group Dataset

This folder contains the processed dataset subset for the Topological Data Analysis project.

## Contents

The original dataset is stored locally by the data manager. This shared version contains only the processed subset needed by the group.

## Selection

Number of selected apples: {len(selected)}

Selection by visual browning score:

1. Low browning: score 1 to 3
2. Medium browning: score 4 to 6
3. High browning: score 7 to 10

The exact selection is stored in:

```text
metadata/selected_apples.csv"""

if __name__ == "__main__":
    main()
