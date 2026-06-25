# Report (templates and figures)

Two ready-to-use LaTeX builds of the same report are provided:

| Folder | Template | Pages | When to use |
|--------|----------|-------|-------------|
| [`overleaf/`](overleaf/) | LIPIcs v2021 (the suggested template) | 13 | **Canonical, maintained version.** Research questions finalised; submit this. |
| [`custom/`](custom/) | Custom two-column (article) | 10 | Secondary, denser layout. May lag on wording until re-synced. |

Both are self-contained: zip the folder and upload to Overleaf (compiler
pdfLaTeX, main document `main.tex`). Both use the same high-resolution PNG
figures and the same curated `tda_kanzi_references.bib`.

The research questions in `overleaf/` are finalised: the CNN is reported as a
preliminary baseline for context rather than a matched comparison, so there is no
open `% TODO`.

## Custom two-column template: `custom/`

A compact, professional `article`-based layout: 1.8 cm margins, two columns,
10 pt Times-like text, `microtype` justification, accent-coloured section
headings, full-width figures via `figure*`. It fits the full report in 10 pages
with much less whitespace than LIPIcs, which both reads better and leaves room
within the line limit. No external class file is needed (only standard Overleaf
packages: `newtx`, `natbib`, `titlesec`, `caption`, `geometry`, `microtype`).

```
custom/
├── main.tex                    # the report draft (edit this)
├── tda_kanzi_references.bib    # curated references
├── main.pdf                    # last local render (proof it builds)
└── figures/                    # all 19 figures as high-res PNG
```

## LIPIcs version for Overleaf: `overleaf/`

[`overleaf/`](overleaf/) is a self-contained, ready-to-upload folder. The report
draft is written and compiles cleanly (12 pages, no errors). To share with the
team, **zip the `overleaf/` folder and upload it to Overleaf** (New Project ->
Upload Project). It already contains everything needed:

```
overleaf/
├── main.tex                    # the report draft (edit this)
├── lipics-v2021.cls            # the class file
├── tda_kanzi_references.bib    # curated references
├── lipics-logo-bw.pdf, orcid.pdf, cc-by.pdf   # required by the class
├── main.pdf                    # last local render (proof it builds)
└── figures/                    # all 19 figures as high-res PNG (fast rendering)
```

Figures are included as **300-DPI PNG** rather than vector PDF: the persistence
diagrams and 3-D renders contain thousands of points/mesh faces that make vector
PDFs slow to compile on Overleaf. PNG renders as flat raster (fast) and stays
print-quality. Vector PDF versions of every figure remain available in
`report/figures/` if a fully vector build is ever wanted.

In Overleaf set the compiler to **pdfLaTeX** and the main document to `main.tex`.
The four sections that still need team input are marked with `% TODO` comments
(the CNN baseline in particular). All figures use `\graphicspath{{figures/}}` so
the relative paths work unchanged on Overleaf.

The raw template (sample article, author guidelines PDF, changelog) is kept
separately in [`lipics_template/`](lipics_template/); the report figures are in
[`figures/`](figures/) (see [`figures/FIGURES.md`](figures/FIGURES.md) for the
section-by-section mapping).

## Compile locally

```powershell
cd report/overleaf
pdflatex main.tex
bibtex   main
pdflatex main.tex
pdflatex main.tex
```

Document class line (keep as-is):

```latex
\documentclass[a4paper,UKenglish,cleveref,autoref,thm-restate]{lipics-v2021}
```

## Bibliography

Use **`tda_kanzi_references.bib`** (already curated for this project) instead of the
sample `.bib`. Available citation keys:

| Key | What to cite it for |
|-----|---------------------|
| `Schut2023`, `Schut2023arxiv` | The Kanzi apple CT dataset (source data) |
| `Schut2024detection` | Browning / defect detection on this data |
| `Edelsbrunner2010`, `Zomorodian2005` | Persistent homology theory |
| `Wagner2011` | Cubical complexes on image data |
| `gudhi` | The GUDHI library |
| `Adams2017` | Persistence images (our vectorisation) |
| `VerHoef2023`, `Vandaele2023` | TDA applied to plant / agricultural imaging |

In the preamble: `\bibliography{tda_kanzi_references}` (or add it alongside the
existing `\bibliography{...}` call).

## Including a figure (use the PDF version)

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{../figures/fig_pipeline_flow.pdf}
  \caption{Topological pipeline for apple-CT ripeness analysis: cubical persistent
           homology, diagram vectorisation, classification, and leakage-free evaluation.}
  \label{fig:pipeline}
\end{figure}
```

(Adjust the relative path, or copy the needed `.pdf`s into `lipics_template/`.)

## Suggested structure (figures slot straight in)

1. **Introduction** — fruit-CT quality assessment; why topology. `Schut2023`, `VerHoef2023`
2. **Method** — Fig. `fig_pipeline_flow`; filtration + cubical PH (`Edelsbrunner2010`,
   `Wagner2011`, `gudhi`); persistence images (`Adams2017`);
   `fig_data_persistence_diagrams`.
3. **Dataset & augmentation** — `fig_data_class_balance`, `fig_data_score_distribution`,
   `fig_data_3d_gallery`, `fig_data_slice_montage`, `fig_data_augmentation`,
   `fig_data_composition`.
4. **Results** — `fig_perf_accuracy_comparison`, `fig_perf_confusion`,
   `fig_perf_per_class_f1`, `fig_perf_f1_improvement`,
   `fig_perf_feature_correlation`, `fig_perf_feature_importance`.
5. **Interpretability** — `fig_gradcam_pi_activation`, `fig_gradcam_sample_contrib`,
   `fig_gradcam_3d_overlay`.
6. **Robustness & limitations** — `fig_perf_confusion_grouped`, `fig_perf_confound`
   (grouped CV + dataset-origin confound).
7. **Conclusion**.
