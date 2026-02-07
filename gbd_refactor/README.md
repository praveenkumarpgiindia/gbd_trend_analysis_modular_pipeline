# GBD Refactor (Modular Notebook)

This folder contains a modular refactor of `Working_Notebook_2_Updated.ipynb`.

## Structure

- `io.py` — read/write helpers + JSON/config loading + Google Sheet mapping loader
- `transform.py` — cleaning, mapping, filtering, aggregation, decade labels
- `analysis.py` — weighted WLS predictions + decadal slope computation
- `plots.py` — Figure 1–4 generation (saves SVG + JPG)
- `tables.py` — formatted summary tables (1990↔2021, decadal means, slopes, 2021→2050 projections)
- `main.py` — **one-call** end-to-end pipeline (`run_pipeline`)

## Expected input files (same as original notebook)

- `inputs/gbd_data_V4_19012025.csv`
- `inputs/input_json/cause_name_mapping.json`
- `filter_datasets_config/incidence_filterset.json`
- `filter_datasets_config/prevalence_filterset.json`

## Running

### Option A: Run from the notebook
Open and run:
- `Working_Notebook_2_Refactored_Modular.ipynb`

### Option B: Run as a script
From your project root (the folder that contains `inputs/` etc.):

```bash
python -m gbd_refactor.main
```

## Outputs

- `publication_outputs/`:
  - `Figure 1_11022025.svg` + `.jpg`
  - `Figure 2_11022025.svg` + `.jpg`
  - `Figure3_Decadal_FinalColored.svg` + `.jpg`
  - `Figure4_Weighted_Predictions_Optimized.svg` + `.jpg`

- `temp_outputs/`:
  - `gbd_incidence_df.csv`, `gbd_prevalence_df.csv`
  - `final_predictions_weighted_regression.csv`
  - formatted tables as CSVs
