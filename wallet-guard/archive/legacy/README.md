# Archived artifacts (not used by the current system)

- `v1_model/`: the v1 model (random stratified split, 17 features, median imputer, single 0.5 / 0.9991 thresholds). It is kept so notebook 03 can show the v1 score and feature contributions for the "money never arrives" transaction (0.141%).
- `v1_reports/`: v1 plots, confusion matrices, threshold summary, error analysis, screenshots and the v1 project-report PDF with its generator script. Their numbers come from the v1 random split and are **not** comparable with the v2 chronological results.
- `previous_api/`: an earlier standalone scoring implementation.

The live system uses `models/post_transaction/` and `models/pre_transaction/` through `api/model.py`.
