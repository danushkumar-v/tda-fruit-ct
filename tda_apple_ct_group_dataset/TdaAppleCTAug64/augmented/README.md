# Augmented Apple CT Dataset (class-balanced)

This folder contains **synthetic, augmented** CT volumes generated to fix the
severe browning-class imbalance in the original processed dataset. It mirrors
the layout of the source dataset so the two can be combined directly.

> Every file here is augmented. Originals are **not** copied in. Combine these
> with the 109 real "low" apples (and the real medium/high apples) to obtain the
> balanced training set.

## Why augment

The original 120-apple dataset is heavily imbalanced by browning group:

| group | low (score 1–3) | medium (4–6) | high (7–10) |
|-------|-----------------|--------------|-------------|
| original count | 109 | 8 | 3 |

A classifier trained on this collapses to predicting "low." The "high" group
has only **3 real apples**, so the model would otherwise memorise three exact
volumes.

> **Important caveat.** Augmentation redistributes the variation that already
> exists; it does not create new biological information. Three high-browning
> apples augmented many times still carry only three apples' worth of real
> internal structure. These augmentations let the classifier see each rare
> sample under realistic transforms (so the decision boundary generalises a
> little), but results on the rare classes must still be read with caution and
> evaluated with imbalance-aware metrics (balanced accuracy, macro-F1, MCC),
> never plain accuracy.

## Target balance

Each group is brought up to the majority group's count (**109**):

| group | original | augmented (this folder) | combined total |
|-------|----------|-------------------------|----------------|
| low | 109 | 0 | 109 |
| medium | 8 | 101 | 109 |
| high | 3 | 106 | 109 |

Total augmented volumes: **207**. Final combined set: **327** volumes, perfectly
balanced 109 / 109 / 109 across groups.

Augmentations are spread **round-robin** across the real source apples in each
group so no single apple dominates:

- high: 3 sources → 36 / 35 / 35 augmentations each
- medium: 8 sources → 12–13 augmentations each

## How each augmented volume is made

Implemented in [`src/tda_fruit_ct/augmentation.py`](../../src/tda_fruit_ct/augmentation.py)
(`augment_volume`). Each real 64³ volume passes through four
**topology-preserving** transforms, in order:

1. **Random flips** along any subset of the 3 axes (rigid).
2. **Random 3-D rotation** — random angles in ±25° applied about each of the
   three axis pairs (rigid; `reshape=False`, background = 0).
3. **Elastic deformation** — a smooth random displacement field (per-voxel noise
   low-pass filtered with a Gaussian, σ = 5, scaled to ≈4 voxels) warps the
   geometry. Smoothness + bounded magnitude keep the warp a homeomorphism in
   practice, so it does not tear or merge structures.
4. **Intensity jitter** — random gamma (0.8–1.25), brightness (0.9–1.1) and mild
   Gaussian noise (σ = 0.01), re-clipped to [0, 1] to mimic CT acquisition
   variation.

### Why this is the right choice for a TDA pipeline

The downstream task converts each volume into a **cubical persistence diagram**.
These transforms are deliberately chosen so that:

- **The topological class is preserved.** Rotations/flips are topology-invariant
  and the elastic warp is smooth and bounded, so an augmented apple is a valid
  member of the same browning class — defensible to report in a paper.
- **The persistence diagram genuinely changes.** Birth/death values shift under
  geometric warping and intensity jitter, so the vectorised TDA features
  (persistence images, Betti curves) are new — exactly what the classifier needs.

### Compute

Pure NumPy/SciPy, **CPU-only** (~0.4 s per 64³ volume). The full set of 207
volumes + previews was generated in under 4 minutes on a CPU-only i7 laptop —
no GPU required.

## File naming

Augmented files carry a clear `_aug{NN}` tag and keep their source id:

```
apple_058_high_score_8_aug01_64.npz   <- 1st augmentation of apple_058
apple_058_high_score_8_aug02_64.npz   <- 2nd augmentation of apple_058
```

Each `.npz` stores the same keys as the source plus augmentation provenance:
`volume`, `selected_id`, `source_id`, `is_augmented=True`, `apple_id_raw`,
`browning_score`, `browning_group`, `original_shape`, `processed_shape`,
`augmentation`.

## How to load

```python
import numpy as np

data = np.load("processed_64/apple_058_high_score_8_aug01_64.npz", allow_pickle=True)
volume = data["volume"]          # (64, 64, 64) float32 in [0, 1]
print(data["source_id"], data["browning_group"], bool(data["is_augmented"]))
```

## Reproduce

```powershell
.venv\Scripts\Activate.ps1
python scripts/generate_augmented.py   # seed = 1234, deterministic
```

## Files

- `processed_64/` — 207 augmented CT volumes (`.npz`)
- `previews/` — 207 middle-slice preview PNGs (same 3-panel style as source,
  titled `[AUGMENTED]`)
- `metadata/augmented_apples.csv` — id, source, score, group, `is_augmented`
- `metadata/augmentation_log.json` — exact transform parameters drawn per sample
- `README.md` — this file
