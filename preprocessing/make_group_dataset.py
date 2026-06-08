"""
make_group_dataset.py

One-file script to create a small shareable ZIP dataset for the TDA apple CT project.

You only need to edit the CONFIG section below:
- CT_SOURCE: path to CT_fdk_reconstructions.zip OR the extracted CT folder
- BROWNING_SCORES_CSV: path to browning_scores.csv
- OUTPUT_PARENT_DIR: folder where the output dataset and ZIP should be created

Run locally with:
    python make_group_dataset.py

Required packages:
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
# CONFIG: FILL IN ONLY THIS PART
# ============================================================

# Path to either:
# 1. CT_fdk_reconstructions.zip
# 2. The already extracted CT folder
CT_SOURCE = Path(r"D:Topological Data Analysis\CT_fdk_reconstructions.zip")

# Path to browning_scores.csv
BROWNING_SCORES_CSV = Path(r"D:Topological Data Analysis\browning_scores.csv")

# Folder where the processed dataset folder and final ZIP will be created
OUTPUT_PARENT_DIR = Path(r"D:Topological Data Analysis\TDA_Apple_CT")

# Output folder name and ZIP name
DATASET_NAME = "tda_apple_ct_group_dataset_30_64res"

# Recommended for first version
RESOLUTIONS = [64]

# Later, only if computation remains feasible:
# RESOLUTIONS = [128, 192]

# Number of apples per browning group
N_LOW = 10      # score 1-3
N_MEDIUM = 10    # score 4-6
N_HIGH = 10      # score 7-10

RANDOM_SEED = 42

# Leave as None unless automatic column detection fails.
# Then open browning_scores.csv and fill in exact column names.
ID_COLUMN = None
SCORE_COLUMN = None

# Delete old output folder before creating a new one
OVERWRITE_OUTPUT = True


# ============================================================
# SCRIPT
# ============================================================

TIFF_SUFFIXES = (".tif", ".tiff")


def natural_key(s):
    """Sort strings naturally, so file2 comes before file10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def normalize_text(x):
    """Normalize text for matching filenames and apple IDs."""
    x = str(x).lower()
    x = Path(x).stem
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
            if c != score_col and any(term in c.lower() for term in ["apple", "sample", "id", "file", "name"])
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


def load_scores(csv_path):
    """Load browning scores and assign low/medium/high groups."""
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
    """Group TIFF files into CT stacks."""
    names = sorted(names, key=natural_key)

    # Case 1: folder-per-apple with many TIFF slices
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

    # Case 2: one TIFF volume per apple
    if 20 <= len(names) <= 300:
        return {str(Path(name).with_suffix("")): [name] for name in names}

    # Fallback: group by filename prefix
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

            if len(apple_norm) >= 3:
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


def select_subset(matched):
    """Select a balanced subset by browning group."""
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
            selected = group_df.sample(n=n, random_state=RANDOM_SEED)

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
    """Extract one selected TIFF stack from the ZIP into a temp folder."""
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
    """Get paths for one selected TIFF stack from an extracted CT folder."""
    return sorted([root / m for m in members], key=natural_key)


def load_tiff_stack(paths):
    """Load either many 2D TIFF slices or one 3D TIFF volume."""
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
    """Clip extreme intensities and normalize to [0, 1]."""
    volume = volume.astype(np.float32)

    lo = np.percentile(volume, 0.5)
    hi = np.percentile(volume, 99.5)

    if hi <= lo:
        raise ValueError("Invalid intensity range during normalization.")

    volume = np.clip(volume, lo, hi)
    volume = (volume - lo) / (hi - lo)

    return volume.astype(np.float32)


def downsample_volume(volume, resolution):
    """Downsample a 3D volume to resolution x resolution x resolution."""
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

    readme = f"""# TDA Apple CT Group Dataset

This folder contains the processed dataset subset for the Topological Data Analysis project.

## Original dataset

Dataset of CT scans, slice photographs, and visual browning scores of 120 Kanzi apples.

## Why this subset exists

The original CT reconstruction archive is too large for every group member to handle comfortably.
Therefore, the full raw dataset is kept locally by the data manager and this smaller processed subset is shared with the group.

## Selection

Number of selected apples: {len(selected)}

Selection by visual browning score:

- Low browning: score 1 to 3
- Medium browning: score 4 to 6
- High browning: score 7 to 10

The exact selection is stored in:

```text
metadata/selected_apples.csv
```

## Preprocessing

For each selected CT scan:

1. The TIFF stack was loaded.
2. The scan was downsampled to the configured resolution.
3. Intensities were clipped at the 0.5th and 99.5th percentile.
4. Intensities were normalized to the range [0, 1].
5. The result was saved as a compressed NumPy file.

## Available resolutions

{resolutions_text}

## How to load a processed CT volume

```python
import numpy as np

data = np.load("processed_128/apple_001_low_score_1_128.npz")
volume = data["volume"]

print(volume.shape)
print(volume.min(), volume.max())
```

## Suggested next step

Use the processed 3D volumes as input for cubical persistent homology, for example with GUDHI.

For this project, the most relevant features are likely:

- H0: connected components
- H1: tunnels or channels
- H2: enclosed cavities or voids

## Folder structure

```text
processed_128/
previews/
metadata/
README.md
requirements.txt
```

## Important note

This shared zip does not include the full raw CT archive.
"""

    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def write_requirements(output_dir):
    """Write requirements.txt into the processed dataset folder."""
    requirements = """numpy
pandas
tifffile
scikit-image
matplotlib
tqdm
gudhi
"""
    (output_dir / "requirements.txt").write_text(requirements, encoding="utf-8")


def process_dataset(source_type, stacks, selected, output_dir):
    """Create processed .npz files and previews for selected apples."""
    metadata_dir = output_dir / "metadata"
    previews_dir = output_dir / "previews"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    log = []
    temp_root = output_dir / "_tmp"
    temp_root.mkdir(parents=True, exist_ok=True)

    for _, row in tqdm(selected.iterrows(), total=len(selected), desc="Processing selected apples"):
        selected_id = row["selected_id"]
        stack_key = row["stack_key"]
        members = stacks[stack_key]

        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            tmp_dir = Path(tmp)

            if source_type == "zip":
                paths = extract_stack_from_zip(CT_SOURCE, members, tmp_dir)
            else:
                paths = get_stack_paths_from_folder(CT_SOURCE, members)

            volume_raw = load_tiff_stack(paths)
            original_shape = tuple(int(v) for v in volume_raw.shape)

            for res in RESOLUTIONS:
                processed_dir = output_dir / f"processed_{res}"
                processed_dir.mkdir(parents=True, exist_ok=True)

                volume_small = downsample_volume(volume_raw, res)
                volume_small = normalize_volume(volume_small)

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
                )

                if res == RESOLUTIONS[0]:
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
                "original_shape": original_shape,
                "resolutions": RESOLUTIONS,
            })

            del volume_raw

    shutil.rmtree(temp_root, ignore_errors=True)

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
    print("Script started.")
    print(f"CT_SOURCE: {CT_SOURCE}")
    print(f"BROWNING_SCORES_CSV: {BROWNING_SCORES_CSV}")
    print(f"OUTPUT_PARENT_DIR: {OUTPUT_PARENT_DIR}")

    output_dir = OUTPUT_PARENT_DIR / DATASET_NAME
    zip_path = OUTPUT_PARENT_DIR / f"{DATASET_NAME}.zip"

    if output_dir.exists() and OVERWRITE_OUTPUT:
        print(f"Removing existing output folder: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if not CT_SOURCE.exists():
        raise FileNotFoundError(f"CT_SOURCE not found: {CT_SOURCE}")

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

    print("\nSelecting subset...")
    selected = select_subset(matched)

    print("\nSelected apples:")
    print(selected[["selected_id", "apple_id_raw", "browning_score", "browning_group", "stack_key"]])

    print("\nProcessing CT volumes...")
    process_dataset(source_type, stacks, selected, output_dir)

    print("\nWriting README and requirements...")
    write_readme(output_dir, selected)
    write_requirements(output_dir)

    print("\nCreating ZIP file...")
    final_zip = make_zip(output_dir, zip_path)

    print("\nDone.")
    print(f"Processed folder: {output_dir}")
    print(f"Group ZIP file: {final_zip}")
    print("Share the ZIP file with your group.")


if __name__ == "__main__":
    main()
