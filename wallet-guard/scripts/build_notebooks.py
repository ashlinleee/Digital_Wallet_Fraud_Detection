"""Generate the three project notebooks (run them with nbconvert --execute).

The notebooks are thin, documented wrappers around the same functions the
production pipeline uses (scripts/data_pipeline.py, api/features.py,
scripts/train_export.py), so notebook results and deployed artifacts cannot
drift apart.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = """from pathlib import Path
import sys, json
ROOT = Path.cwd()
if not (ROOT / 'api').is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option('display.width', 160); pd.set_option('display.max_columns', 30)"""


def nb(cells):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c)
                  for c in cells]
    return book


NB1 = [
    """md:# 01 — Data loading at scale (FDS-CO2)

Goal: load the ~6.36 million-row PaySim CSV memory-efficiently, keep only the
`TRANSFER` and `CASH_OUT` rows required by the problem statement, and save a
compact Parquet file for the next notebooks.

Techniques: `chunksize`, `usecols`, explicit dtypes, filtering inside the chunk
loop, memory measurement. Monetary columns stay **float64**: amounts reach
~92 million, which float32 (≈7 significant digits) cannot store to the cent.""",
    SETUP + "\nfrom scripts.data_pipeline import optimized_load, RAW_PATH, USECOLS, DTYPES\nprint(RAW_PATH, RAW_PATH.stat().st_size / 1e6, 'MB')",
    """md:## Naive vs optimized loading

The naive load (`pd.read_csv` with default dtypes and all 11 columns) runs in a
separate process so its peak memory does not distort the optimized measurement.""",
    """import subprocess, json
naive = json.loads(subprocess.run([sys.executable, str(ROOT / 'scripts/data_pipeline.py'), '--naive-only'],
                                  check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1])
optimized = optimized_load()
report = {'naive': naive, 'optimized': optimized}
(ROOT / 'reports/data_loading.json').write_text(json.dumps(report, indent=2))
pd.DataFrame({k: {m: v[m] for m in ('seconds', 'rows_read', 'rows_kept', 'frame_memory_mb', 'peak_rss_mb')}
              for k, v in report.items()})""",
    """md:**Reading the result.** The optimized loader keeps a much smaller frame
in memory and has a lower process peak, because it never materialises the
account-name strings or the non-target transaction types. The C parser is
already fast, so wall time is similar; the gain is memory, which is what
limits scaling to larger files.""",
    """md:## Row counts and class distribution""",
    """counts = pd.Series(optimized['all_type_counts']).sort_values(ascending=False).rename('rows (all types)')
display(counts.to_frame())
print('Kept:', optimized['kept_type_counts'])
print(f"Fraud rows: {optimized['fraud_rows']:,} of {optimized['rows_kept']:,} ({optimized['fraud_rate']:.4%})")
print('Fraud by type:', optimized['fraud_by_type'])""",
    """df = pd.read_parquet(ROOT / 'data/processed/filtered.parquet')
print(df.dtypes)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
df['isFraud'].value_counts().rename({0: 'genuine', 1: 'fraud'}).plot.bar(ax=ax[0], logy=True, title='Class balance (log scale)')
df.groupby(pd.cut(df['step'], range(0, 750, 50)), observed=True)['isFraud'].mean().plot(ax=ax[1], marker='o', title='Fraud rate by simulated time')
ax[1].set_ylabel('fraud rate'); plt.tight_layout(); plt.show()""",
    """md:Fraud is ~0.3% of in-scope rows, so accuracy is a misleading metric
(always predicting "genuine" scores 99.7%). The fraud *rate* also rises in
later simulated steps because genuine activity thins out while fraud stays
roughly constant — important for the chronological split in notebook 03.""",
    """md:## `isFlaggedFraud` audit

PaySim's own rule flag. It is an output of a business rule, not an input known
to an independent model, and it fires almost never — so it is excluded from
the features (using it would add no signal and blur the line between our model
and the simulator's rule).""",
    """print(optimized['isFlaggedFraud'])
print('Recall of isFlaggedFraud on all fraud:', optimized['isFlaggedFraud']['flagged_and_fraud'] / 8213)""",
    """md:## Why float64: measured precision loss""",
    """print(optimized['float32_precision_check'])""",
]

NB2 = [
    """md:# 02 — Feature engineering (MLB-CO1)

All features come from `api/features.py`, the **same function the API calls**,
so training and serving cannot diverge. This notebook:

1. defines every candidate feature and when it is known (before / after execution);
2. compares feature behaviour for fraud vs genuine rows;
3. investigates why the v1 model approved the "money never arrives" transaction;
4. runs a validation-only ablation to decide which features to keep.""",
    SETUP + """
from api.features import compute_all_features, FEATURE_AVAILABILITY, POST_CANDIDATE_FEATURES, PRE_FEATURES
df = pd.read_parquet(ROOT / 'data/processed/filtered.parquet'); df['type'] = df['type'].astype(str)
feats = pd.DataFrame(compute_all_features(df))
feats['isFraud'] = df['isFraud'].to_numpy(); feats['type'] = df['type'].to_numpy()
assert np.isfinite(feats.drop(columns='type').to_numpy(dtype=float)).all()
print(feats.shape)""",
    """md:## Definitions and availability

| Feature | Definition | Known |
|---|---|---|
| origBalanceError | oldbalanceOrg − amount − newbalanceOrig | after |
| destBalanceError | oldbalanceDest + amount − newbalanceDest | after |
| abs…Error | absolute value of the above | after |
| …ErrorRatio | \\|error\\| / max(balance, amount), denominator ≥ 0.01, capped at 1000 | after |
| amountToSenderBalance | amount / oldbalanceOrg (share of balance moved) | before |
| senderBalanceChange / receiverBalanceChange | old − new / new − old | after |
| senderDrained | amount = oldbalanceOrg > 0 and newbalanceOrig = 0 | after |
| fullBalanceAttempt | amount = oldbalanceOrg > 0 | before |
| origZeroBoth / destZeroBoth | balance 0 → 0 while amount > 0 | after |
| insufficientBalance | amount > oldbalanceOrg | before |
| origDiscrepancy / destDiscrepancy | \\|error\\| > 0.01 | after |
| hour | step mod 24 | before |

Expected balances (`oldbalanceOrg − amount`, `oldbalanceDest + amount`) are
*computed*, not observed, and are exact linear duplicates of the error
features, so v2 does not use them as features. Floating-point noise below half
a cent is rounded to zero, divisions use a floor, and NaN/inf inputs raise.""",
    """md:## Fraud vs genuine behaviour (all in-scope rows)""",
    """flags = ['origDiscrepancy', 'destDiscrepancy', 'senderDrained', 'fullBalanceAttempt', 'origZeroBoth',
         'destZeroBoth', 'insufficientBalance']
rates = feats.groupby(['type', 'isFraud'])[flags].mean().T
rates.columns = [f'{t} {"fraud" if f else "genuine"}' for t, f in rates.columns]
rates.style.format('{:.2%}')""",
    """md:**Observations.**
* Fraud almost always moves exactly the full sender balance (`senderDrained`) and,
  for TRANSFERs, leaves the receiver at 0 → 0 (`destZeroBoth`).
* ~89–96% of *genuine* rows have `amount > oldbalanceOrg` (sender balance not
  tracked or insufficient). This is a known simulator artifact; a real wallet
  ledger would not look like this. It is why the rule engine treats an
  untracked sender balance as a *conditional* approval rather than an error.
* These clean separations explain the near-perfect metrics in notebook 03 and
  warn that they will not transfer to real data.""",
    """md:## Root cause: the "money never arrives" transaction

TRANSFER 20,000; sender 30,000 → 10,000 (debited exactly); receiver 5,000 → 5,000
(never credited). How often does PaySim contain this pattern — sender reconciles,
receiver *funded* yet not credited?""",
    """pattern = (feats['destBalanceError'] > 1) & (feats['destZeroBoth'] == 0) & (feats['absOrigBalanceError'] <= 1)
tbl = feats.assign(pattern=pattern).groupby(['type', 'isFraud'])['pattern'].agg(['sum', 'mean'])
tbl['mean'] = tbl['mean'].map('{:.3%}'.format); tbl""",
    """md:The pattern is rare in both classes and is **not** characteristic of PaySim
fraud (fraud leaves the receiver at 0 → 0). The model has no reason to score it
high, and an exactly reconciled sender debit is one of its strongest "genuine"
signals. The model is behaving as trained; the gap is a business rule, so v2
adds an independent reconciliation check instead of inflating the ML score.
The v1 model's own feature contributions for this transaction are shown in
notebook 03.""",
    """md:## Validation-only ablation

Each feature group is removed in turn and a weighted XGBoost is refitted on the
training split; the loss in **validation** average precision is recorded. The
test set is not touched.""",
    """from scripts.train_export import split_data, feature_selection
parts = split_data(df)
sel = feature_selection(parts, parts['train_used']['isFraud'].to_numpy(), parts['validation']['isFraud'].to_numpy())
display(pd.DataFrame(sel['ablation'])[['group', 'validation_ap_without', 'delta']])
print('Selected features:', sel['selected'])
print(f"Validation AP: all candidates {sel['full_validation_ap']:.5f} vs selected {sel['selected_validation_ap']:.5f}")""",
    """md:**Conclusion.** Validation AP is saturated (~0.9998) and no extra group
improves it by more than 0.0005, so the redundant groups are dropped and the
model keeps the six original columns plus the two signed balance errors. The
balance errors carry the signal (compare raw-feature AP ≈ 0.91 in notebook 03);
indicator flags, ratios and balance changes add nothing measurable on PaySim.
The pre-transaction model uses only the before-execution features listed above.""",
]

NB3 = [
    """md:# 03 — Models, imbalance, calibration and thresholds (MLB-CO3)

Runs `scripts/train_export.py`, the same pipeline that exports the deployed
artifacts. Protocol:

* **Chronological split** on `step`: train 1–300, validation 301–400, test 401–743.
* Training majority class capped at 500,000 (all frauds kept);
  `scale_pos_weight = genuine / fraud` computed on that training set.
* SMOTE / SMOTENC fitted on training rows only.
* Feature selection, model selection, calibration and thresholds use
  **validation** only; every model is reported once on the same untouched test set.
* `isFraud` is the label; `isFlaggedFraud`, account names and `step` itself are
  not features (`hour = step mod 24` is).""",
    SETUP + """
import scripts.train_export as te
te.main()
M = json.loads((ROOT / 'reports/model_metrics.json').read_text())""",
    """md:## Post-transaction model comparison (test set, threshold 0.5)""",
    """def table(mode):
    rows = []
    for v in M['modes'][mode]['variants']:
        t = v['test_at_0_5']
        rows.append({'model': v['name'], 'sampling': v['sampling'], 'spw': round(v['scale_pos_weight'], 1),
                     'val AP': v['validation']['average_precision'], 'test AP': t['average_precision'],
                     'PR-AUC trap.': t['pr_auc_trapezoid'], 'ROC-AUC': t['roc_auc'], 'precision': t['precision'],
                     'recall': t['recall'], 'F1': t['f1'], 'accuracy': t['accuracy'], 'FPR': t['fpr'], 'FNR': t['fnr'],
                     'TP': t['tp'], 'FP': t['fp'], 'FN': t['fn'], 'TN': t['tn'],
                     'train s': v['train_seconds'], 'infer ms': v['single_row_inference_ms']})
    return pd.DataFrame(rows).set_index('model')
table('post_transaction').round(5)""",
    """print(M['modes']['post_transaction']['selection_reason'])""",
    """md:**Average precision vs PR-AUC.** AP is the step-wise sum Σ(Rₙ − Rₙ₋₁)·Pₙ
(sklearn `average_precision_score`); "PR-AUC trap." is the trapezoidal area
under the precision–recall curve, which can be optimistic. Both are reported;
AP is used for selection. Accuracy is shown only to illustrate why it is not
used: every model is above 99.5%.

**Before vs after feature engineering** (same weighting, split and test set):
`raw_scale_pos_weight` vs `engineered_scale_pos_weight`. **XGBoost vs SMOTE:**
`engineered` (no re-weighting), `engineered_scale_pos_weight`,
`engineered_smote` and `engineered_smotenc` (binary columns treated as
categorical, so synthetic rows keep valid 0/1 values).""",
    """md:## Pre-transaction model (authorization mode)""",
    """table('pre_transaction').round(5)""",
    """md:Near-perfect pre-transaction scores are **not** evidence of a deployable
authorization model. In PaySim, fraud moves exactly the full balance
(`fullBalanceAttempt`) while most genuine rows exceed the recorded balance —
a separation produced by the simulator. These results should be read as
"unrealistically easy", not as expected real-world performance.""",
    """md:## Calibration and operating thresholds""",
    """for mode in ('post_transaction', 'pre_transaction'):
    R = M['modes'][mode]; C = R['calibration']
    print(mode, '| method:', C['method'], '|', C['selection_rule'])
    print('  CV Brier (validation):', {k: f'{v:.3e}' for k, v in C['cv_brier_validation'].items()})
    print('  CV AP    (validation):', {k: round(v, 5) for k, v in C['cv_ap_validation'].items()})
    print(f"  test Brier: uncalibrated {C['test_brier_uncalibrated']:.3e} -> calibrated {C['test_brier_calibrated']:.3e}")
    print('  VERIFY', round(R['thresholds']['verify'], 4), '-', R['thresholds']['verify_rule'])
    print('  HOLD  ', round(R['thresholds']['hold'], 4), '-', R['thresholds']['hold_rule'])
    for band in ('test_at_verify', 'test_at_hold'):
        t = R[band]; print(f"  {band}: precision {t['precision']:.4f} recall {t['recall']:.4f} FPR {t['fpr']:.6f} TP {t['tp']} FP {t['fp']} FN {t['fn']}")""",
    """from IPython.display import Image, display
for name in ('calibration_post_transaction', 'threshold_post_transaction', 'pr_curves_post_transaction',
             'roc_curves_post_transaction', 'feature_importance_post_transaction'):
    display(Image(filename=str(ROOT / f'reports/plots/{name}.png')))""",
    """md:Isotonic calibration collapses the cleanly separated scores into a few
steps and loses ranking, so it is excluded by the selection rule; sigmoid
(Platt) scaling is used. Because test-period fraud prevalence (1.55%) is about
ten times the validation prevalence (0.14%), calibrated scores under-state
test-period risk. The UI therefore calls the output an **ML risk score**, not
a fraud probability. Thresholds come from an explicit cost model
(C_FN = 25, C_HOLD = 1, C_VERIFY = 0.2) on validation data and can be
overridden with environment variables.""",
    """md:## Hybrid policy on the test set (ML + rules)""",
    """for mode in ('post_transaction', 'pre_transaction'):
    P = M['modes'][mode]['policy_evaluation']
    print(mode, 'ML only:', P['ml_only_decisions'])
    print(mode, 'Final  :', P['final_decisions'])
    print(mode, 'Rule hits:', P['rule_hits'], '\\n')""",
    """md:In post-transaction mode the ML model alone misses a handful of test frauds;
the consistency rules escalate every one of them to VERIFY/REVIEW, so no fraud
in the test period receives APPROVE. The cost is friction: genuine rows whose
receiver balance does not reconcile go to REVIEW (a PaySim artifact on its
own, but on a real ledger exactly the reconciliation exceptions the business
should look at).""",
    """md:## Explaining the reported transaction: v1 vs v2""",
    """import xgboost as xgb, joblib
from api.features import build_matrix, LEGACY_V1_FEATURES
from api.model import load_models
tx = dict(type='TRANSFER', step=100, amount=20000, oldbalanceOrg=30000, newbalanceOrig=10000,
          oldbalanceDest=5000, newbalanceDest=5000)
legacy = ROOT / 'archive/legacy/v1_model'
v1 = xgb.Booster(); v1.load_model(str(legacy / 'xgboost_model.json'))
x1 = joblib.load(legacy / 'preprocessing.joblib').transform(pd.DataFrame(build_matrix(tx, LEGACY_V1_FEATURES), columns=LEGACY_V1_FEATURES))
d1 = xgb.DMatrix(x1, feature_names=LEGACY_V1_FEATURES)
contrib = pd.Series(v1.predict(d1, pred_contribs=True)[0][:-1], index=LEGACY_V1_FEATURES)
print('v1 score (random split, uncalibrated):', float(v1.predict(d1)[0]))
display(contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6).to_frame('v1 log-odds'))
bundle = load_models()['post_transaction']; s = bundle.score(tx)
print('v2 raw score:', s.raw_score, '| v2 calibrated ML risk score:', s.risk_score)
display(pd.DataFrame(s.contributions)[['feature', 'value', 'contribution_log_odds']])""",
    """md:Both models score the transaction as low risk, chiefly because the sender
debit reconciles exactly (`newbalanceOrig` pushes strongly towards genuine).
The final v2 decision is nevertheless **REVIEW**, produced by the
`RECEIVER_NOT_CREDITED` rule — the ML score itself is left untouched.

## Leakage audit summary

| Risk | Status |
|---|---|
| After-balances used for authorization | Separate pre-transaction model uses before-execution features only |
| Target-derived features | None; `isFlaggedFraud` excluded |
| Resampling before split | SMOTE/SMOTENC only on training rows |
| Preprocessing fitted on test | No fitted preprocessing (XGBoost handles raw floats) |
| Threshold / calibration / model selection on test | Validation only |
| Random split hiding temporal drift | Chronological split by `step` |
| Account identity leakage | Names not used |""",
]


def main() -> None:
    for name, cells in (("01_data_loading", NB1), ("02_features", NB2), ("03_model", NB3)):
        nbf.write(nb(cells), ROOT / "notebooks" / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    main()
