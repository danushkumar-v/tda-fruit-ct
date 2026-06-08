"""
make_group_dataset_all_apples.py

Creates a processed dataset ZIP using ALL matched apples from the Kanzi apple CT dataset.

This version is designed to avoid the memory issue from the earlier script:
- It does NOT load the full raw CT volume into memory first.
- It reads only the slices needed for the target resolution.
- It downsamples slice-by-slice.
- It saves one compressed .npz file per apple.

Recommended for the final project:
- Use all apples
- Resolution = 64^3
- Treat browning score as a continuous variable during analysis

Required packages:
    pip install numpy pandas tifffile matplotlib tqdm

Run:
    python make_group_dataset_all_apples.py
"""

from pathlib import Path
import io
import json
import re
import shutil
import time
import zipfile
from difflib import SequenceMatcher

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm


# ============================================================
# CONFIG: FILL IN ONLY THIS PART
# ============================================================

# IMPORTANT for Windows:
# Use D:\Folder\file.zip, not D:Folder\file.zip
CT_SOURCE = Path(r"D:\Topological Data Analysis\CT_fdk_reconstructions.zip")

BROWNING_SCORES_CSV = Path(r"D:\Topological Data Analysis\browning_scores.csv")

OUTPUT_PARENT_DIR = Path(r"D:\Topological Data Analysis\TDA_Apple_CT")

DATASET_NAME = "tda_apple_ct_all_apples_64"

# Main project resolution
RESOLUTIONS = [64]

# For quick debugging only. Keep as None for final run.
# Example: LIMIT_N_APPLES = 5
LIMIT_N_APPLES = None

# Leave as None unless automatic column detection fails.
ID_COLUMN = None
SCORE_COLUMN = None

# Delete old output folder before creating a new one
OVERWRITE_OUTPUT = True

# Create preview PNGs for every apple
SAVE_PREVIEWS = True

# The script estimates intensity normalization from sampled slices.
PERCENTILE_LOW = 0.5
PERCENTILE_HIGH = 99.5
MAX_SLICES_FOR_PERCENTILES = 40
PIXEL_STRIDE_FOR_PERCENTILES = 8

# Use nearest-neighbour downsampling to avoid extra dependencies and memory usage.
# This is fast and sufficient for the first full GUDHI pipeline.
DOWNSAMPLE_METHOD = "nearest"


# ============================================================
# SCRIPT
# ============================================================

TIFF_SUFFIXES = (".tif", ".tiff")


def natural_key(s):
    """Sort strings naturally, so file2 comes before file10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def split_path_like_string(x):
    """Split both Windows and POSIX style paths."""
    return re.split(r"[\\/]+", str(x).strip("\\/"))


def parent_key(name):
    """Return parent folder for a zip member or relative path."""
    parts = split_path_like_string(name)
    if len(parts) <= 1:
        return ""
    return "\\".join(parts[:-1])


def basename_no_suffix(x):
    """Get the final path component without suffix, robust to slash direction."""
    base = split_path_like_string(x)[-1]
    return re.sub(r"\.tiff?$", "", base, flags=re.IGNORECASE)


def normalize_text(x):
    """Normalize text for matching filenames and apple IDs."""
    x = basename_no_suffix(x).lower()
    return re.sub(r"[^a-z0-9]+", "", x)


def extract_numbers(x):
    """Extract all numbers from a string."""
    return [int(n.lstrip("0") or "0") for n in re.findall(r"\d+", str(x))]


def auto_detect_columns(df, id_col=None, score_col=None):
    """Detect the ID and browning score columns from browning_scores.csv."""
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
                "Could not detect the browning score column. "
                "Set SCORE_COLUMN in the CONFIG section."
            )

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
                raise ValueError(
                    "Could not detect the apple ID column. "
                    "Set ID_COLUMN in the CONFIG section."
                )
            id_col = possible[0]

    print(f"Using ID column: {id_col}")
    print(f"Using score column: {score_col}")
    return id_col, score_col


def browning_group_from_score(score):
    """Keep groups for descriptive summaries, but do not sample by group."""
    if score <= 3:
        return "low"
    if score <= 6:
        return "medium"
    return "high"


def load_scores(csv_path):
    """Load browning scores."""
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
    scores["browning_group"] = scores["browning_score"].apply(browning_group_from_score)

    return scores


def group_tiff_names(names):
    """Group TIFF files into CT stacks."""
    names = sorted(names, key=natural_key)

    # Main expected case: one folder per apple with many TIFF slices
    by_parent = {}
    for name in names:
        parent = parent_key(name)
        by_parent.setdefault(parent, []).append(name)

    parent_groups = {
        parent: sorted(files, key=natural_key)
        for parent, files in by_parent.items()
        if len(files) > 1
    }

    if 20 <= len(parent_groups) <= 300:
        return parent_groups

    # Case: one TIFF volume per apple
    if 20 <= len(names) <= 300:
        return {basename_no_suffix(name): [name] for name in names}

    raise RuntimeError(
        "Could not group TIFF files into CT stacks. "
        "Inspect the zip/folder structure manually."
    )


def discover_stacks(ct_source):
    """Find all TIFF stacks in a ZIP file or extracted folder."""
    if ct_source.is_file() and ct_source.suffix.lower() == ".zip":
        with zipfile.ZipFile(ct_source, "r") as zf:
            names = [
                info.filename
                for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(TIFF_SUFFIXES)
            ]
        source_type = "zip"

    elif ct_source.is_dir():
        names = [
            str(p.relative_to(ct_source))
            for p in ct_source.rglob("*")
            if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES
        ]
        source_type = "folder"

    else:
        raise FileNotFoundError(f"CT_SOURCE is not a valid ZIP file or folder: {ct_source}")

    if not names:
        raise RuntimeError("No TIFF files found in CT_SOURCE.")

    stacks = group_tiff_names(names)

    print(f"Detected CT source type: {source_type}")
    print(f"Detected number of CT stacks: {len(stacks)}")
    return source_type, stacks


def stack_diagnostics(stacks):
    """Create a diagnostic table of discovered stack keys."""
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
    """Match browning score rows to CT stack names."""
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

            match_score = 0.0

            if len(apple_norm) >= 1:
                if apple_norm == stack_norm:
                    match_score += 100
                elif apple_norm in stack_norm or stack_norm in apple_norm:
                    match_score += 70

            if apple_numbers:
                for n in apple_numbers:
                    if n in stack_numbers:
                        match_score += 60

            match_score += 20 * SequenceMatcher(None, apple_norm, stack_norm).ratio()

            if match_score >= 60:
                candidates.append((match_score, stack_row))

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


def make_selected_id(row):
    """Create stable selected_id based on original apple number and score."""
    raw = normalize_text(row["apple_id_raw"])
    if raw.isdigit():
        raw = raw.zfill(3)

    score = int(round(float(row["browning_score"])))
    group = str(row["browning_group"])
    return f"apple_{raw}_{group}_score_{score}"


def select_all_apples(matched):
    """Use all matched apples. No balancing and no distribution filtering."""
    selected = matched.copy()
    selected = selected.sort_values(["browning_score", "apple_id_raw"]).reset_index(drop=True)
    selected["selected_id"] = [make_selected_id(row) for _, row in selected.iterrows()]

    if LIMIT_N_APPLES is not None:
        print(f"LIMIT_N_APPLES is set to {LIMIT_N_APPLES}. Only processing first {LIMIT_N_APPLES} apples.")
        selected = selected.head(int(LIMIT_N_APPLES)).copy()

    return selected


def open_zip_if_needed(source_type):
    if source_type == "zip":
        return zipfile.ZipFile(CT_SOURCE, "r")
    return None


def read_tiff_from_source(source_type, member, zf=None):
    """Read one TIFF slice or volume from zip/folder."""
    if source_type == "zip":
        if zf is None:
            raise ValueError("Zip source requires an open ZipFile object.")
        with zf.open(member) as f:
            return tifffile.imread(io.BytesIO(f.read()))

    path = CT_SOURCE / member
    return tifffile.imread(path)


def downsample_2d_nearest(img, resolution):
    """Fast dependency-free 2D downsampling."""
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image slice, got shape {img.shape}")

    y_idx = np.linspace(0, img.shape[0] - 1, resolution).round().astype(int)
    x_idx = np.linspace(0, img.shape[1] - 1, resolution).round().astype(int)
    return img[np.ix_(y_idx, x_idx)].astype(np.float32)


def estimate_intensity_range(source_type, members, zf):
    """Estimate intensity range without loading the full volume."""
    if len(members) == 1:
        arr = read_tiff_from_source(source_type, members[0], zf)
        sample = arr.ravel()[::PIXEL_STRIDE_FOR_PERCENTILES]
    else:
        n = min(MAX_SLICES_FOR_PERCENTILES, len(members))
        indices = np.linspace(0, len(members) - 1, n).round().astype(int)

        samples = []
        for idx in indices:
            img = read_tiff_from_source(source_type, members[int(idx)], zf)
            if img.ndim != 2:
                img = np.squeeze(img)
            if img.ndim != 2:
                raise ValueError(f"Expected 2D TIFF slice, got shape {img.shape}")

            samples.append(img[::PIXEL_STRIDE_FOR_PERCENTILES, ::PIXEL_STRIDE_FOR_PERCENTILES].ravel())

        sample = np.concatenate(samples)

    sample = sample.astype(np.float32)
    lo = float(np.percentile(sample, PERCENTILE_LOW))
    hi = float(np.percentile(sample, PERCENTILE_HIGH))

    if hi <= lo:
        raise ValueError("Invalid intensity range during normalization.")

    return lo, hi


def load_downsampled_volume_memory_safe(source_type, members, resolution, zf):
    """
    Load and downsample a CT stack without creating the full raw 3D array.

    For many 2D TIFF slices:
    - Estimate intensity range from sampled slices.
    - Select resolution slices along z.
    - Read only those slices.
    - Normalize and downsample each slice to resolution x resolution.
    - Stack into resolution x resolution x resolution.

    For one TIFF volume:
    - Load the volume directly. This case is not expected for the current dataset.
    """
    lo, hi = estimate_intensity_range(source_type, members, zf)

    if len(members) == 1:
        arr = read_tiff_from_source(source_type, members[0], zf)
        original_shape = tuple(int(v) for v in arr.shape)

        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]

        # Fallback for one-volume TIFF. This may use more memory, but is not the expected dataset structure.
        z_idx = np.linspace(0, arr.shape[0] - 1, resolution).round().astype(int)
        small_slices = []

        for zi in z_idx:
            img = arr[int(zi)].astype(np.float32)
            img = np.clip(img, lo, hi)
            img = (img - lo) / (hi - lo)
            small_slices.append(downsample_2d_nearest(img, resolution))

        volume_small = np.stack(small_slices, axis=0)
        return volume_small.astype(np.float32), original_shape

    first_img = read_tiff_from_source(source_type, members[0], zf)
    if first_img.ndim != 2:
        first_img = np.squeeze(first_img)
    original_shape = (len(members), int(first_img.shape[0]), int(first_img.shape[1]))

    z_idx = np.linspace(0, len(members) - 1, resolution).round().astype(int)

    small_slices = []
    for zi in z_idx:
        img = read_tiff_from_source(source_type, members[int(zi)], zf)

        if img.ndim != 2:
            img = np.squeeze(img)
        if img.ndim != 2:
            raise ValueError(f"Expected 2D TIFF slice, got shape {img.shape}")

        img = img.astype(np.float32)
        img = np.clip(img, lo, hi)
        img = (img - lo) / (hi - lo)

        small_slices.append(downsample_2d_nearest(img, resolution))

    volume_small = np.stack(small_slices, axis=0)
    return volume_small.astype(np.float32), original_shape


def save_preview(volume, out_path, title):
    """Save axial, coronal and sagittal middle-slice preview image."""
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
    """Write README.md into the processed dataset folder."""
    resolutions_text = "\n".join([f"- {r}x{r}x{r}" for r in RESOLUTIONS])

    score_counts = selected["browning_score"].value_counts().sort_index()
    score_text = "\n".join([f"- score {score:g}: {count}" for score, count in score_counts.items()])

    group_counts = selected["browning_group"].value_counts().reindex(["low", "medium", "high"]).fillna(0).astype(int)
    group_text = "\n".join([f"- {group}: {count}" for group, count in group_counts.items()])

    readme = f"""# TDA Apple CT Dataset, All Apples

This folder contains the processed dataset for the Topological Data Analysis project.

## Original dataset

Dataset of CT scans, slice photographs, and visual browning scores of 120 Kanzi apples.

## Dataset choice

This version uses **all matched apples** instead of selecting a balanced subset.
We do this because the browning score distribution is imbalanced, especially for high browning scores.
Using all apples avoids unnecessary sampling bias and makes the browning score analysis more reliable.

Number of processed apples: {len(selected)}

## Browning score distribution in this processed dataset

{score_text}

## Browning group distribution

Groups are used only for descriptive plots:

- low: score 1 to 3
- medium: score 4 to 6
- high: score 7 to 10

{group_text}

## Preprocessing

For each selected CT scan:

1. The script reads the TIFF stack from the original CT archive.
2. It estimates the intensity range using sampled slices.
3. Intensities are clipped at the {PERCENTILE_LOW}th and {PERCENTILE_HIGH}th percentiles.
4. Intensities are normalized to the range [0, 1].
5. The scan is downsampled to the configured resolution.
6. The output is saved as a compressed NumPy `.npz` file.

To avoid memory errors, the script does not load the full raw CT volume before downsampling.
It reads and downsamples selected slices.

## Available resolutions

{resolutions_text}

## How to load a processed CT volume

```python
import numpy as np

data = np.load("processed_64/apple_001_low_score_1_64.npz")
volume = data["volume"]

print(volume.shape)
print(volume.min(), volume.max())
```

## Suggested next step

Use the processed 3D volumes as input for cubical persistent homology with GUDHI.

For this project, the most relevant topological dimensions are:

- H0: connected components
- H1: tunnels or channels
- H2: enclosed cavities or voids

## Files

- `processed_64/`: processed CT volumes
- `previews/`: middle-slice preview images
- `metadata/selected_apples.csv`: processed apple list and scores
- `metadata/preprocessing_log.json`: preprocessing details
- `metadata/matched_apples.csv`: score-to-CT matching table
- `README.md`: this file
- `requirements.txt`: Python requirements
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def write_requirements(output_dir):
    """Write requirements.txt into the processed dataset folder."""
    requirements = """numpy
pandas
tifffile
matplotlib
tqdm
gudhi
"""
    (output_dir / "requirements.txt").write_text(requirements, encoding="utf-8")


def process_dataset(source_type, stacks, selected, output_dir):
    """Create processed .npz files and previews for all apples."""
    metadata_dir = output_dir / "metadata"
    previews_dir = output_dir / "previews"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    log = []
    zf = open_zip_if_needed(source_type)

    try:
        for _, row in tqdm(selected.iterrows(), total=len(selected), desc="Processing apples"):
            selected_id = row["selected_id"]
            stack_key = row["stack_key"]
            members = stacks[stack_key]

            for res in RESOLUTIONS:
                processed_dir = output_dir / f"processed_{res}"
                processed_dir.mkdir(parents=True, exist_ok=True)

                volume_small, original_shape = load_downsampled_volume_memory_safe(
                    source_type=source_type,
                    members=members,
                    resolution=res,
                    zf=zf,
                )

                out_file = processed_dir / f"{selected_id}_{res}.npz"

                np.savez_compressed(
                    out_file,
                    volume=volume_small,
                    selected_id=selected_id,
                    apple_id_raw=row["apple_id_raw"],
                    browning_score=float(row["browning_score"]),
                    browning_group=row["browning_group"],
                    original_shape=np.array(original_shape),
                    processed_shape=np.array(volume_small.shape),
                    source_stack_key=stack_key,
                    downsample_method=DOWNSAMPLE_METHOD,
                    percentile_low=PERCENTILE_LOW,
                    percentile_high=PERCENTILE_HIGH,
                )

                if SAVE_PREVIEWS and res == RESOLUTIONS[0]:
                    save_preview(
                        volume_small,
                        previews_dir / f"{selected_id}_preview.png",
                        title=f"{selected_id}, score {row['browning_score']}",
                    )

                log.append({
                    "selected_id": selected_id,
                    "apple_id_raw": row["apple_id_raw"],
                    "browning_score": float(row["browning_score"]),
                    "browning_group": row["browning_group"],
                    "stack_key": stack_key,
                    "n_tiff_files": int(row["n_tiff_files"]),
                    "original_shape": tuple(int(v) for v in original_shape),
                    "processed_shape": tuple(int(v) for v in volume_small.shape),
                    "resolution": res,
                    "downsample_method": DOWNSAMPLE_METHOD,
                    "percentile_low": PERCENTILE_LOW,
                    "percentile_high": PERCENTILE_HIGH,
                })

                del volume_small

    finally:
        if zf is not None:
            zf.close()

    selected.to_csv(metadata_dir / "selected_apples.csv", index=False)

    with open(metadata_dir / "preprocessing_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


def make_zip(output_dir, zip_path):
    """Create final ZIP file from processed dataset folder."""
    if zip_path.exists():
        zip_path.unlink()

    archive_base = zip_path.with_suffix("")
    shutil.make_archive(
        base_name=str(archive_base),
        format="zip",
        root_dir=output_dir
    )

    return archive_base.with_suffix(".zip")


def main():
    """Main script execution."""
    start = time.time()

    print("Script started.")
    print(f"CT_SOURCE: {CT_SOURCE}")
    print(f"BROWNING_SCORES_CSV: {BROWNING_SCORES_CSV}")
    print(f"OUTPUT_PARENT_DIR: {OUTPUT_PARENT_DIR}")
    print(f"DATASET_NAME: {DATASET_NAME}")
    print(f"RESOLUTIONS: {RESOLUTIONS}")

    output_dir = OUTPUT_PARENT_DIR / DATASET_NAME
    zip_path = OUTPUT_PARENT_DIR / f"{DATASET_NAME}.zip"

    if output_dir.exists() and OVERWRITE_OUTPUT:
        print(f"Removing existing output folder: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if not CT_SOURCE.exists():
        raise FileNotFoundError(
            f"CT_SOURCE not found: {CT_SOURCE}\n"
            "Check the path. On Windows, use D:\\Folder\\file.zip, not D:Folder\\file.zip."
        )

    if not BROWNING_SCORES_CSV.exists():
        raise FileNotFoundError(f"BROWNING_SCORES_CSV not found: {BROWNING_SCORES_CSV}")

    print("\nLoading browning scores...")
    scores = load_scores(BROWNING_SCORES_CSV)
    scores.head(20).to_csv(metadata_dir / "diagnostic_scores_preview.csv", index=False)

    print("\nDiscovering CT stacks...")
    source_type, stacks = discover_stacks(CT_SOURCE)
    stack_diagnostics(stacks).to_csv(metadata_dir / "diagnostic_stack_keys.csv", index=False)

    print("\nMatching scores to CT stacks...")
    matched = match_scores_to_stacks(scores, stacks)
    matched.to_csv(metadata_dir / "matched_apples.csv", index=False)

    print("\nSelecting all matched apples...")
    selected = select_all_apples(matched)

    print("\nSelected apple count:", len(selected))
    print("\nBrowning score distribution:")
    print(selected["browning_score"].value_counts().sort_index())
    print("\nBrowning group distribution:")
    print(selected["browning_group"].value_counts())

    print("\nProcessing CT volumes...")
    process_dataset(source_type, stacks, selected, output_dir)

    print("\nWriting README and requirements...")
    write_readme(output_dir, selected)
    write_requirements(output_dir)

    print("\nCreating ZIP file...")
    final_zip = make_zip(output_dir, zip_path)

    elapsed = time.time() - start

    print("\nDone.")
    print(f"Processed folder: {output_dir}")
    print(f"Group ZIP file: {final_zip}")
    print(f"Runtime: {elapsed:.2f} seconds")
    print("Share the ZIP file with your group.")


if __name__ == "__main__":
    main()
