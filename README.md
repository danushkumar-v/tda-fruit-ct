# tda-fruit-ct

> **Status:** private research repository.

Topological Data Analysis of fruit CT scans using persistent homology.

## Research questions

1. **Cavity detection** — Use persistent homology (H1/H2 features) on 3D CT volumes to detect and characterize internal cavities, voids, and core structures in fruit.
2. **Fruit-type classification** — Vectorize persistence diagrams (persistence images, landscapes, Betti curves) and train classifiers to distinguish fruit types from their topological signatures.
3. **Ripeness & storage indicators** — Track how topological features evolve with ripening / storage conditions to identify TDA-based quality indicators.

## Datasets

- **Kanzi apple CT dataset** (primary) — Zenodo, multi-GB 3D volumetric scans of Kanzi apples.
- **Open SciVis Datasets** — additional fruit / organic CT volumes for cross-fruit comparison.
- **Synthetic phantoms** — generated locally in `data/synthetic/` for pipeline validation (known ground-truth topology).

Place downloaded volumes under `data/raw/<dataset_name>/`. Nothing in `data/` is tracked by git.

## Project structure

```
tda-fruit-ct/
├── data/              # (gitignored) raw / interim / processed / synthetic volumes
├── notebooks/         # exploratory Jupyter notebooks
├── src/tda_fruit_ct/  # importable package
│   ├── data_loader.py     # load NIfTI / MHD / raw CT volumes
│   ├── preprocessing.py   # denoise, resample, segment
│   ├── filtration.py      # build cubical / Vietoris-Rips filtrations
│   ├── persistence.py     # compute persistence diagrams (GUDHI)
│   ├── vectorization.py   # persistence images, landscapes, Betti curves
│   ├── classification.py  # downstream ML on TDA features
│   └── synthetic.py       # synthetic phantom generation
├── configs/           # YAML run configs
├── scripts/           # CLI entry points for batch jobs
├── results/figures/   # small result artifacts (large outputs gitignored)
├── models/            # (gitignored) trained model checkpoints
└── tests/             # unit tests
```

## Getting started

```powershell
# 1. Create environment (Python 3.11 recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install the package in editable mode
pip install -e .

# 4. Download data into data/raw/ (not tracked by git)
#    - Kanzi apples: https://zenodo.org/   (search "Kanzi apple CT")
#    - Open SciVis: https://klacansky.com/open-scivis-datasets/

# 5. Launch Jupyter
jupyter lab
```

## License

TBD.
