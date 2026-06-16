# Implementation Manual

A practical guide for the team to run, understand, and extend the Topological
Data Analysis (TDA) pipeline for apple-CT internal-browning analysis. If you only
read one document, read this one.

---

## 1. What this project does

We answer **"can topological features indicate internal browning / ripeness in
Kanzi apples?"** from 3D CT volumes. The flow is:

```
CT volume (64³) → cubical filtration (1 − intensity) → persistent homology (H0/H1/H2)
   → vectorise diagrams (persistence images + scalar summaries)
   → logistic-regression classifier → leakage-free evaluation + figures
```

The headline finding: the source data is badly imbalanced (about 91% low
browning), so we apply **topology-preserving 3D augmentation** to balance the
three severity classes, which lifts three-class leave-one-out accuracy from
**0.758 to 0.902**. A grouped cross-validation and a dataset-of-origin confound
check are reported as honest limitations.

---

## 2. Repository layout

```
tda-fruit-ct/
├── IMPLEMENTATION_MANUAL.md        ← this file
├── README.md                       ← project overview
├── requirements.txt                ← Python dependencies
│
├── analysis/                       ← clean, reproducible figure pipeline (START HERE)
│   ├── config.py                   ← all paths, palette, headline numbers (single source of truth)
│   ├── common.py                   ← shared plotting theme + helpers
│   ├── make_flow_diagram.py        ← pipeline architecture diagram
│   ├── make_dataset_figures.py     ← dataset / imbalance / augmentation / 3D / slices
│   ├── make_performance_figures.py ← accuracy, confusion, per-class, confound
│   ├── make_gradcam_figures.py     ← Grad-CAM-equivalent explanations
│   ├── run_all_figures.py          ← one command to regenerate everything
│   └── README.md                   ← pipeline detail
│
├── tda_apple_ct_group_dataset/     ← data root (volumes are gitignored)
│   ├── scripts/                    ← the computational core
│   │   ├── gudhi_tda_research_questions.py   ← feature extraction + stats + classifier
│   │   ├── generate_low_augmented.py         ← topology-preserving augmentation
│   │   ├── visualize_tda_model_explanations.py
│   │   └── visualize_high_ripeness_ct_3d.py
│   ├── tda_apple_ct_all_apples_64/ ← 120 originals (metadata tracked, .npz ignored)
│   ├── TdaAppleCTAug64/            ← augmented sets (metadata tracked, .npz ignored)
│   └── results/                    ← precomputed experiment outputs (CSV/MD/PNG)
│       ├── gudhi_tda_original_all/         ← BEFORE: imbalanced original
│       ├── gudhi_tda_augmented_all_classes/← AFTER:  balanced augmented
│       └── gudhi_tda/                       ← ROBUSTNESS: grouped CV + persistence images
│
└── report/
    ├── overleaf/                   ← self-contained LaTeX project (zip + upload)
    ├── figures/                    ← all 19 report figures (PNG + vector PDF)
    │   └── FIGURES.md              ← figure → report-section index
    ├── lipics_template/            ← raw professor template + references
    └── README.md                   ← how to compile / use Overleaf
```

> **Note on data:** the `.npz` CT volumes (~385 MB) and preview thumbnails are
> **not** tracked by git (see `.gitignore`). Get them from the shared dataset
> drive and place them under `tda_apple_ct_group_dataset/` exactly as the folder
> names above. Metadata CSVs, results, scripts, and figures *are* tracked, so the
> figures can be regenerated without the raw volumes.

---

## 3. Environment setup

Python 3.11. From the repo root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# numpy must stay pinned for the scikit-learn 1.3.x ABI:
pip install "numpy==1.26.4" --force-reinstall
```

Key packages: `gudhi` (persistent homology), `scikit-learn` (classifier),
`scikit-image` (resampling + marching cubes), `matplotlib`, `pandas`, `scipy`.

---

## 4. Running the pipeline

### 4.1 Regenerate all report figures (fast, no raw volumes needed for most)

```powershell
python analysis/run_all_figures.py
# or a single stage:
python analysis/run_all_figures.py --only performance
```

Stages: `flow`, `dataset`, `performance`, `gradcam`. Output lands in
`report/figures/` as both PNG and PDF. The `dataset` and `gradcam` stages read a
few raw `.npz` volumes (3D renders, slices, persistence diagrams), so those need
the dataset present; `flow` and `performance` run from the tracked CSVs alone.

### 4.2 Re-extract topological features from raw volumes (slow, needs the dataset)

```powershell
python tda_apple_ct_group_dataset/scripts/gudhi_tda_research_questions.py --max-size 64
```

This recomputes `results/gudhi_tda/q3_topology_features.csv` and the stats /
classifier reports (about 5 s per volume).

### 4.3 Regenerate augmented low-browning volumes

```powershell
python tda_apple_ct_group_dataset/scripts/generate_low_augmented.py
```

---

## 5. How the core works

### 5.1 Feature extraction (`gudhi_tda_research_questions.py`)

1. **Filtration.** Each normalised volume becomes `f = 1 − intensity`; GUDHI
   computes sublevel-set cubical persistence, so dense flesh enters first and
   low-density voids later.
2. **Diagrams.** Persistence intervals are extracted for H0, H1, H2.
3. **Vectorisation.** Two views per diagram:
   - *Scalar summaries*: feature count, persistent count (lifetime ≥ 0.05), mean
     / max / total lifetime, Betti number at a fixed threshold.
   - *Persistence images*: 8×8 grid for H1 and H2, fixed range `[0,1]²`,
     bandwidth 0.1 (so every cell means the same thing across volumes).
4. **Analysis.** Spearman correlation and Kruskal–Wallis tests against browning
   score/group; a logistic-regression classifier (median impute → standardise →
   balanced weights).
5. **Evaluation.** Two protocols:
   - *Leave-one-out* over volumes (optimistic when augmented copies exist).
   - *Grouped leave-one-apple-out* (`source_apple` groups all augmented copies of
     one physical apple), the leakage-free estimate.
   - A *confound check* that predicts dataset-of-origin from the same features.

### 5.2 Augmentation (`generate_low_augmented.py`)

Per volume: random axis flips → small 3D rotations (±25°) → elastic deformation
(α=4, σ=5) → intensity gamma/brightness jitter + light Gaussian noise. These
deform geometry while preserving the connected-component / cavity topology the
features rely on.

### 5.3 Visualizations (`analysis/make_*.py`)

All figures share one theme via `analysis/common.py` (`apply_report_style()` and
`save_fig()`), use the class palette in `config.py`, and are saved as PNG + PDF.
See `analysis/README.md` and `report/figures/FIGURES.md` for the per-figure map.

---

## 6. The three experiments

| Key (in `config.py`) | Dataset | low / med / high | CV | Accuracy |
|----------------------|---------|------------------|----|----------|
| `original`  | original 120 | 109 / 8 / 3 | leave-one-out | 0.758 |
| `augmented` | balanced 316 | 109 / 101 / 106 | leave-one-out | 0.902 |
| `grouped`   | balanced 316 | 109 / 101 / 106 | grouped LOAO | 0.563 |

The `grouped` result is the honest lower bound; the confound check shows
dataset-of-origin is perfectly separable (1.000 vs 0.655 baseline), which is why
we present the gain carefully.

---

## 7. Extending the work

- **Change a path or parameter:** edit `analysis/config.py` only.
- **Add a figure:** add a `fig_*` function in the relevant `make_*.py`, call it
  from that module's `main()`, register the stage in `run_all_figures.py` if new.
- **Add an experiment:** run `gudhi_tda_research_questions.py` with different args
  into a new `results/<name>/` folder, then add an entry to `EXPERIMENTS` in
  `config.py`.
- **CNN baseline (open task):** train on the same grouped leave-one-apple-out
  split so the comparison is fair; the report has a marked `% TODO` slot for it.

---

## 8. Building the report

See [`report/README.md`](report/README.md). Short version: zip `report/overleaf/`
and upload to Overleaf (compiler: pdfLaTeX, main document `main.tex`). Figures are
included as high-resolution PNG so Overleaf compiles quickly. Sections needing
team input are marked with `% TODO`.
