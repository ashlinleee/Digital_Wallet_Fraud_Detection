# Archived artifacts

These files are retained from an earlier project iteration but are not used by the current notebooks, training pipeline, API, or dashboard:

- `previous_api/model.py` and `previous_api/model.json`: the previous standalone scoring implementation and its model.
- `filtered.npz`: an earlier filtered-data export. The current pipeline reads and writes the Parquet files under `data/processed/`.

The active API loads `models/xgboost_model.json` through `api/predictor.py`. Do not use the archived files as current model artifacts.
