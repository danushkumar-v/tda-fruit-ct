# TDA Apple CT Dataset, All Apples

This folder contains the processed dataset for the Topological Data Analysis project.

## Original dataset

Dataset of CT scans, slice photographs, and visual browning scores of 120 Kanzi apples.

## Dataset choice

This version uses **all matched apples** instead of selecting a balanced subset.
We do this because the browning score distribution is imbalanced, especially for high browning scores.
Using all apples avoids unnecessary sampling bias and makes the browning score analysis more reliable.

Number of processed apples: 120

## Browning score distribution in this processed dataset

- score 1: 51
- score 2: 42
- score 3: 16
- score 4: 6
- score 5: 1
- score 6: 1
- score 8: 1
- score 10: 2

## Browning group distribution

Groups are used only for descriptive plots:

- low: score 1 to 3
- medium: score 4 to 6
- high: score 7 to 10

- low: 109
- medium: 8
- high: 3

## Preprocessing

For each selected CT scan:

1. The script reads the TIFF stack from the original CT archive.
2. It estimates the intensity range using sampled slices.
3. Intensities are clipped at the 0.5th and 99.5th percentiles.
4. Intensities are normalized to the range [0, 1].
5. The scan is downsampled to the configured resolution.
6. The output is saved as a compressed NumPy `.npz` file.

To avoid memory errors, the script does not load the full raw CT volume before downsampling.
It reads and downsamples selected slices.

## Available resolutions

- 64x64x64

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
