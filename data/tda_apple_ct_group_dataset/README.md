# TDA Apple CT Group Dataset

This folder contains the processed dataset subset for the Topological Data Analysis project.

## Original dataset

Dataset of CT scans, slice photographs, and visual browning scores of 120 Kanzi apples.

## Why this subset exists

The original CT reconstruction archive is too large for every group member to handle comfortably.
Therefore, the full raw dataset is kept locally by the data manager and this smaller processed subset is shared with the group.

## Selection

Number of selected apples: 11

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

- 128x128x128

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
