# Cleaned-Data

Zambia under-five mortality count-model project.

## Data upload

Place your DHS folders in `data/` as described in [data/README.md](data/README.md).

## Pipeline

```bash
python3 scripts/prepare_zambia_u5m_data.py
python3 scripts/fit_count_models_and_plots.py
```

## Study scope

- Waves: 2001/02, 2007, 2013/14, 2018, 2024
- Files: IR + BR
- Outcome: number of under-five deaths per mother
- Models: ZIP / ZINB with `survey_year` adjustment
