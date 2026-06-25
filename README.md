# tda-fruit-ct

> **Status:** private research repository (TU/e 2IMA30, Topological Data Analysis 2026).

Detecting internal browning in **Kanzi apples** from 3D X-ray CT volumes using
**persistent homology** (GUDHI), and comparing the topological classifier against
a convolutional neural network baseline.

```
CT volume (64³)  →  cubical filtration (1 − intensity)  →  persistent homology (H0/H1/H2)
   →  vectorise diagrams (persistence images + scalar summaries)
   →  logistic-regression classifier  →  leakage-free evaluation + figures
                                       ↘  CNN baseline on raw voxels (comparison)
```

The data is badly imbalanced (~91% low browning), so we apply **topology-preserving
3D augmentation** to balance the three severity classes. This lifts three-class
leave-one-out accuracy from **0.758 to 0.902**; a grouped (leakage-free)
cross-validation gives an honest **0.563**, and a healthy-vs-browned check on the
original un-augmented apples (AUC ~0.83–0.86) confirms the signal is real.

> **For reviewers / supervisors:** Section
> [**"Reproduce everything, step by step"**](#reproduce-everything-step-by-step)
> below lists every implementation in run order with the exact command for each.
> For deeper design notes see [`IMPLEMENTATION_MANUAL.md`](IMPLEMENTATION_MANUAL.md).

---

## 1. Setup

```powershell
# Python 3.11 recommended
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .          # install the tda_fruit_ct package (editable)
```

> **numpy / scikit-learn compatibility.** giotto-tda pins scikit-learn 1.3.x, which
> clashes with newer numpy. After installing, pin numpy:
> ```powershell
> pip install "numpy==1.26.4" --force-reinstall
> ```

> **PyTorch.** `requirements.txt` installs the CPU build of `torch` for the CNN
> baseline. For a CUDA build, follow the selector at <https://pytorch.org>.

---

## 2. Get the data

`data/` is **not tracked by git**. Two options:

```powershell
# Quick sanity-check CT volume (~16 MB) and the Kanzi label metadata
python scripts/download_data.py --dataset scivis
python scripts/download_data.py --dataset kanzi          # browning_scores.csv only

# Full Kanzi CT archive (~103 GB) — only needed to rebuild the dataset from scratch
python scripts/download_data.py --dataset kanzi --full
```

| Dataset | Size | Notes |
|---------|------|-------|
| **Kanzi apple CT** (Zenodo) | ~103 GB | 120 apples, FDK reconstructions, browning scores |
| **Processed 64³ apples** (`.npz`) | ~110 MB | built by step 3a; what every experiment actually consumes |
| **Open SciVis bonsai** | ~16 MB | 256³ `uint8` raw; quick pipeline sanity check |
| **Synthetic phantoms** | <1 MB | generated locally; ground-truth topology known |

Most experiments only need the **processed 64³ dataset** (step 3a), not the 103 GB raw archive.

---

## Reproduce everything, step by step

Run from the repository root with the virtual environment activated. Each step is
independent if its inputs already exist, so you can start at any point.

### 3a. Build the processed dataset (from the raw Kanzi CT)
Reads the raw TIFF stacks slice-by-slice (memory-safe) and writes one normalised
64³ `.npz` per apple.
```powershell
python preprocessing/make_group_dataset_all_apples.py
# → data/tda_apple_ct_group_dataset/processed_64/*.npz  (+ metadata, previews)
```
Inspect the class imbalance that motivates augmentation:
```powershell
python preprocessing/analyze_browning_distribution.py     # → CSV summaries + plots
```

### 3b. Balance the classes with topology-preserving augmentation
```powershell
python scripts/generate_augmented.py
# → data/augmented/processed_64/*.npz  (balanced 109/109/109), previews, metadata
```
Module smoke test (no data needed): `python -m tda_fruit_ct.augmentation`

### 3c. Extract TDA features and report statistics (GUDHI)
```powershell
python scripts/run_gudhi_report_analysis_all_apples.py
# → results/gudhi_all_apples_64/: tda_features_all_apples.csv,
#   correlations_with_browning_score.csv, betti_curves_H{1,2}.csv,
#   diagrams/, figures/, REPORT_NOTES.md
```
Quick standalone check on a few apples: `python scripts/gudhi_browning_full_test.py`

### 3d. Three-class TDA classification (the RQ1–RQ3 answers)
```powershell
python tda_apple_ct_group_dataset/scripts/gudhi_tda_research_questions.py --max-size 64
# → tda_apple_ct_group_dataset/results/gudhi_tda*/: classification reports,
#   q3_ripeness_summary.md  (0.902 LOO, 0.563 grouped LOAO)
```

### 3e. CNN baseline on raw voxels (RQ4 comparison) — needs `torch`
```powershell
python src/tda_fruit_ct/cnn_baseline.py
# → results/results_cnn_loao.csv (grouped leave-one-apple-out),
#   results/results_cnn_grouped_10fold.csv
```
This is evaluated on the **same leakage-free folds** as the TDA model, so the two
are directly comparable (CNN 0.657 vs TDA 0.563 accuracy).

### 3f. Binary "healthy vs browned" sensitivity check
```powershell
jupyter lab    # open notebooks/binary_classification_sensitivity_check.ipynb, Run All
```
Healthy (score 1–2) vs browned (score ≥3) on the original un-augmented apples using
only the six scalar TDA features; reports AUC ~0.83–0.86.

### 3g. Regenerate all report figures
```powershell
python analysis/run_all_figures.py
# optional subset: --only flow,dataset,performance,gradcam
# → report/figures/  (PNG + vector PDF)
```

### 3h. Build the report (LaTeX)
```powershell
cd report/overleaf      # canonical build (LIPIcs)
latexmk -pdf main.tex   # → main.pdf  (13 pp)
```
The compact two-column build is in `report/custom/`. To edit on Overleaf, zip the
folder and upload (compiler **pdfLaTeX**, main document `main.tex`).

### Optional — interactive EDA / pipeline demo
```powershell
jupyter lab    # open notebooks/01_eda_and_first_inference.ipynb
```
Falls back to a synthetic phantom when no real CT data is present.

### Tests
```powershell
pytest                              # unit tests
python -m tda_fruit_ct.persistence  # phantom validation (recovers N cavities)
```

---

## Code map

| Path | What it does | Run via |
|------|--------------|---------|
| `src/tda_fruit_ct/synthetic.py` | Phantom generator (sphere + N cavities, torus) | imported / `-m` smoke test |
| `src/tda_fruit_ct/data_loader.py` | Load `.npy/.npz/.raw/.nii/.mhd`; normalise to float32 [0,1] | imported |
| `src/tda_fruit_ct/filtration.py` | GUDHI cubical complex; downsample, smooth, threshold | imported |
| `src/tda_fruit_ct/persistence.py` | Compute H0/H1/H2 diagrams; noise filtering; summaries | imported |
| `src/tda_fruit_ct/vectorization.py` | Persistence images, Betti curves, landscapes | imported |
| `src/tda_fruit_ct/augmentation.py` | Topology-preserving 3D transforms | step 3b |
| `src/tda_fruit_ct/cnn_baseline.py` | 3D CNN + grouped leave-one-apple-out CV | step 3e |
| `src/tda_fruit_ct/viz.py` | Slice viewer, PD scatter, Betti/PI plots | imported |
| `preprocessing/make_group_dataset_all_apples.py` | Build processed 64³ dataset from raw CT | step 3a |
| `preprocessing/analyze_browning_distribution.py` | Score-distribution analysis | step 3a |
| `scripts/generate_augmented.py` | Class-balanced augmented dataset | step 3b |
| `scripts/run_gudhi_report_analysis_all_apples.py` | Full TDA feature + stats run | step 3c |
| `tda_apple_ct_group_dataset/scripts/gudhi_tda_research_questions.py` | 3-class classification (RQ1–3) | step 3d |
| `analysis/run_all_figures.py` | Regenerate every report figure | step 3g |
| `notebooks/binary_classification_sensitivity_check.ipynb` | Healthy-vs-browned check | step 3f |

## Where the results live

| Location | Contents |
|----------|----------|
| `results/gudhi_all_apples_64/` | TDA features, correlations, Betti curves, diagrams, `REPORT_NOTES.md` |
| `results/results_cnn_*.csv` | CNN predictions (grouped 10-fold and LOAO) |
| `tda_apple_ct_group_dataset/results/` | 3-class classification reports, `q3_ripeness_summary.md` |
| `report/figures/` | All report figures (PNG + PDF) |
| `report/overleaf/main.pdf` | Compiled report |

## License

TBD.
