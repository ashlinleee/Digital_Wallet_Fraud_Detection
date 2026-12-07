# False-Positive and False-Negative Analysis

## Evaluation basis

This analysis uses the engineered, `scale_pos_weight` XGBoost model on the same untouched, natural-prevalence test set as the model-comparison report: 552,439 legitimate transactions and 1,643 fraudulent transactions. The API uses two action thresholds: scores below 0.50 are approved, scores from 0.50 to the selected hold threshold are reviewed, and scores at or above the hold threshold are held for that transaction only.

## Observed operating points

| Operating threshold | True negatives | False positives | False negatives | True positives | False-positive rate | False-negative rate | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 review threshold | 552,353 | 86 | 5 | 1,638 | 0.0156% | 0.30% | 95.01% | 99.70% |
| 0.999127 selected hold threshold | 552,417 | 22 | 20 | 1,623 | 0.0040% | 1.22% | 98.66% | 98.78% |

The 0.999127 value was selected using validation data to target at least 99% recall. That floor was met on validation (99.03%) but not on the untouched test set (98.78%); the difference is important evidence of threshold generalization risk.

## What these errors mean in the API

- **False positives:** At 0.50, 86 legitimate transactions scored as positive. Of these, 64 fall into the medium review band and 22 exceed the high-risk hold threshold. A medium-band event is queued with a delay and customer notification; a high-band event pauses that transaction pending step-up verification and human review. Neither action freezes the wallet.
- **False negatives:** At 0.50, five test frauds scored below the review threshold and would be approved by the API. At the selected high-risk hold threshold, 20 frauds fall below the threshold; 15 of those remain in the medium review band, while five are below 0.50 and would be approved. The selected-threshold false-negative count therefore means “not held,” not necessarily “approved.”

## Threshold trade-off

Raising the threshold from 0.50 to 0.999127 reduces high-band legitimate holds from 86 to 22 (64 fewer), while the number of frauds below the threshold increases from 5 to 20 (15 more). It improves precision from 95.01% to 98.66%, but reduces recall from 99.70% to 98.78%. The lower hold rate is not unconditionally safer: it reduces unnecessary holds while allowing more frauds to fall below the hold action.

## Limitations and safeguards

These are counts from a synthetic PaySim dataset and a random stratified split, not live customer outcomes. The sampled training cap, distribution shift, and synthetic transaction patterns may change error rates in production. False-positive rates should be reviewed across relevant customer groups, and both false-positive and false-negative cases should be audited with appeal outcomes. Keep thresholds under human governance, allow prompt step-up release and appeal, and never treat a model score as proof of fraud.

Detailed confusion counts are in `confusion_matrices/engineered_scale_pos_weight.csv` and `confusion_matrices/engineered_scale_pos_weight_validation_threshold.csv`; the complete metrics are in `model_comparison.csv`.
