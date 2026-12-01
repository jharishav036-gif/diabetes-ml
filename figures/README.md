# Publication figures (PLOS ONE)

This directory contains the complete, deterministic pipeline that produces the
twelve publication figures of the manuscript from the pipeline output tables
in `outputs/`.

```
plos/          final PLOS ONE submission files
                 Fig1.tiff .. Fig7.tiff      main figures (4.25 in wide, 600 dpi, LZW, RGB)
                 S1_Fig.tiff .. S5_Fig.tiff  supplementary figures
                 matching .eps and .pdf copies (TIFF is authoritative)
previews/      screen-resolution PNG previews
scripts/       the figure-generation code
                 fig_common.py     shared PLOS style module (fonts, palette, export)
                 fig_main.py       Figs 2-7 (matplotlib)
                 fig_supp.py       S1-S5 Figs (matplotlib)
                 fig1_workflow.html + fig1_shot.py   Fig 1 (HTML/CSS + Playwright render)
```

## Regenerating the figures

1. Run the R pipeline first (`run_all.R` at the repository root) so that
   `outputs/` contains the current result tables.
2. Then, from the repository root:

```bash
python3 figures/scripts/fig_main.py     # Figs 2-7  -> figures/plos/
python3 figures/scripts/fig_supp.py     # S1-S5     -> figures/plos/
python3 figures/scripts/fig1_shot.py    # Fig 1     -> figures/plos/ (needs Playwright)
```

The scripts write TIFF, EPS and PDF copies of each figure plus PNG previews.
All stochastic steps (subsampling, jitter) use fixed seeds and every label
position is either hand-placed or frozen from a single optimisation run, so
regeneration is byte-stable (verified pixel-identical across runs).

## Python requirements

matplotlib >= 3.9, numpy, pandas, statsmodels, scikit-learn, scipy,
adjustText, Pillow; for Fig 1 additionally playwright (chromium).

## Notes

- Figure widths follow the PLOS ONE classes exactly: 2.63 in, 3.50 in,
  4.25 in; heights stay below 7.5 in; export is 600 dpi LZW RGB; the
  smallest type is 8 pt (Liberation Sans, metrically identical to Arial).
- Fig 6 (panel B) and S4 Fig use stacked-ensemble test predictions that are
  reconstructed from `outputs/stack/meta_coefficients.csv` and the base
  learner predictions in `outputs/test/predictions_test.csv.gz`; the
  reconstruction is verified in-code against `calibration_bins.csv`
  (agreement to 1e-6).
