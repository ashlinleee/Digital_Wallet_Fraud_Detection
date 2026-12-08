# WalletGuard: hybrid fraud detection for a digital wallet

WalletGuard screens PaySim mobile-money `TRANSFER` and `CASH_OUT` transactions with three independent layers:

1. **Input validation.** Malformed input is rejected with the decision `INVALID`.
2. **Calibrated XGBoost risk score.** There are two models: one for post-transaction monitoring and one for pre-transaction authorization.
3. **Financial-consistency and business rules.** These cover receiver not credited, ledger mismatch, settlement pending, missing balances, possible fees and full-balance transfers.

The final decision is APPROVE, VERIFY, REVIEW or HOLD: the most severe of the ML band and the rule results. It comes with reason codes, explanations, expected-versus-actual balances, TreeSHAP feature contributions and a recommended action. The ML score itself is never altered by the rules.

Live demo: https://digital-wallet-fraud-detection.vercel.app · API docs: `/api/docs`

> PaySim is **synthetic**. The metrics below come from a simulator with strong artifacts and do **not** predict real-world fraud-detection performance. The app is not connected to any bank or payment system, and its holds, OTPs and appeals are simulations. Currency units are illustrative.

## Layout

```text
wallet-guard/
├── api/            features.py (shared), model.py, rules.py, config.py, schemas.py, main.py, index.py (Vercel)
├── models/         post_transaction/ and pre_transaction/ → model.json + metadata.json
├── public/         dashboard (index.html, app.js, app.css), metrics.json, examples.json, latency.json, plots/
├── scripts/        data_pipeline.py, train_export.py, benchmark_latency.py, build_notebooks.py, export_policy_pdf.py
├── notebooks/      01_data_loading, 02_features, 03_model (executed)
├── reports/        model_metrics.json, model_comparison.csv, data_loading.json, latency_*.json, training_log.txt, plots/
├── docs/           POLICY.md/.pdf, ARCHITECTURE.md
│   (project report: reports/WalletGuard_Project_Report_v2.pdf)
├── tests/          80 tests: features, rules, API, validation, training artifacts
└── archive/legacy/ v1 model and reports, kept for before/after comparison
```

## Setup

```bash
cd wallet-guard
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt     # requirements.txt = API runtime only
brew install libomp                     # macOS only, for XGBoost
```

Place the PaySim CSV at `data/raw/PaySim_dataset.csv`. It is not in Git because it is 494 MB.

## Reproduce

```bash
python scripts/data_pipeline.py --compare   # → data/processed/filtered.parquet, reports/data_loading.json
python scripts/train_export.py              # → models/, reports/, public/metrics.json, public/plots/
python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest                                      # 80 tests
uvicorn api.main:app --port 8000            # dashboard at http://127.0.0.1:8000/dashboard/
python scripts/benchmark_latency.py --url http://127.0.0.1:8000 --label local -n 1000
python scripts/export_policy_pdf.py         # docs/POLICY.pdf
python scripts/export_project_report.py     # reports/WalletGuard_Project_Report_v2.pdf
```

## What changed in v2 and why

### Confirmed flaws found in v1

| # | Flaw | Root cause | Fix |
|---|---|---|---|
| 1 | "Money never arrives" (TRANSFER 20,000; receiver 5,000 → 5,000) got **APPROVE** at 0.141% | PaySim fraud almost always leaves the receiver at 0 → 0. Only 0.34% of fraud TRANSFERs (and 0.14% of genuine ones) show "funded receiver not credited", so the model never learned it. The exact sender debit (`newbalanceOrig`, −9.2 log-odds) dominated the score. | An independent reconciliation rule (`RECEIVER_NOT_CREDITED`) now gives **REVIEW**. The ML score is left unchanged. |
| 2 | Monetary columns stored as float32 | Memory optimisation | float32 corrupts ≥ 1 cent in **997,575** amounts (maximum error 3.73), which distorts balance errors. All money is now float64. |
| 3 | Random stratified split | Hides temporal drift and lets future patterns leak into training | Chronological split by `step`. |
| 4 | Threshold chosen to hit a recall floor; output labelled "fraud probability" | No calibration or cost model | Calibration is chosen on validation. The output is called an "ML risk score". Thresholds come from validation costs and are configurable. |
| 5 | One model that uses after-balances for every decision | After-balances do not exist at authorization time | Separate pre-transaction model and mode switch. |
| 6 | No rule layer, reason codes, request IDs, INVALID decision or structured errors; CORS `*` | n/a | Hybrid engine, structured responses, restricted CORS. |
| 7 | Runtime pulled in pandas, scikit-learn and a pickled imputer | Imputer never needed (features cannot be NaN) | Runtime is NumPy + `xgboost-cpu`; no pickle. |
| 8 | Latency reported from a single request | n/a | Benchmark of 1,000 requests: sequential, concurrent, first request reported separately. |

### Data loading (FDS-CO2). Measured in `reports/data_loading.json`

| | Frame memory | Peak RSS | Time |
|---|---|---|---|
| Naive `read_csv` (all columns, default dtypes) | 740.5 MB | 1,032 MB | 2.0 s |
| Chunked, `usecols`, explicit dtypes, filter per chunk | **121.9 MB** | **782 MB** | 1.9 s |

The file has 6,362,620 rows, of which 2,770,409 are TRANSFER + CASH_OUT. 8,213 are fraud (0.296%): 4,097 TRANSFER and 4,116 CASH_OUT. `isFlaggedFraud` fires on 16 rows (all fraud) and is excluded.

### Leakage controls

- **Split:** train steps 1–300 (1,780,544 rows, 3,401 frauds), validation 301–400 (748,992 rows, 1,076 frauds), test 401–743 (240,873 rows, 3,736 frauds).
- **Training data:** the training majority class is capped at 500,000 rows, and every fraud is kept. `scale_pos_weight` = 500,000 / 3,401 = 147.0, computed on the training set.
- **Validation only:** SMOTE and SMOTENC are fitted on training rows only. Feature ablation, model selection, calibration and thresholds use validation data only.
- **Test set:** used once, for reporting.
- **Excluded from features:** `isFlaggedFraud`, account names, and `step` itself (only `hour = step mod 24` is used).

### Feature engineering (MLB-CO1)

Every candidate feature in the brief was implemented in `api/features.py`, with division-by-zero floors, ratio caps, NaN and infinity checks and sub-cent noise rounding, and was evaluated by a validation-only group ablation (notebook 02, `public/plots/feature_ablation.png`). No group improved validation average precision by ≥ 0.0005, so the selected post-transaction model keeps the six original columns plus the signed `origBalanceError` and `destBalanceError`.

The balance errors are what matter:

| Test set, same split, weighting and rows | Features | Val AP | Test AP | Recall@0.5 | FP@0.5 |
|---|---|---|---|---|---|
| Original PaySim columns | 6 | 0.9105 | 0.9828 | 99.09% | 1,148 |
| v1 engineered set | 17 | 0.9998 | 1.0000 | 99.95% | 5 |
| v2 selected set | 8 | 0.9998 | 0.9997 | 99.95% | 11 |

The pre-transaction model uses only features known before execution: `isTransfer`, amount, both before-balances, amount/balance ratio, full-balance attempt, insufficient balance, zero-balance flags and hour.

### Models (MLB-CO3). Untouched test set, threshold 0.5, from `reports/model_metrics.json`

AP is step-wise average precision. PR-AUC (trap.) is the trapezoidal area under the PR curve.

| Post-transaction | Sampling | spw | Val AP | Test AP | PR-AUC trap. | ROC-AUC | Precision | Recall | F1 | Accuracy | FPR | FNR | TP/FP/FN/TN | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_raw | none | — | 0.91307 | 0.98318 | 0.98318 | 0.99966 | 0.9806 | 0.8249 | 0.8961 | 0.99703 | 0.000257 | 0.1751 | 3082/61/654/237076 | 1.5 |
| raw_scale_pos_weight | none | 147.0 | 0.91054 | 0.98277 | 0.98278 | 0.99961 | 0.7633 | 0.9909 | 0.8623 | 0.99509 | 0.004841 | 0.0091 | 3702/1148/34/235989 | 1.3 |
| legacy_v1_features_spw | none | 147.0 | 0.99983 | 0.99996 | 0.99996 | 1.00000 | 0.9987 | 0.9995 | 0.9991 | 0.99997 | 0.000021 | 0.0005 | 3734/5/2/237132 | 1.9 |
| **engineered ★** | none | — | 0.99979 | 0.99944 | 0.99944 | 0.99974 | 0.9992 | 0.9984 | 0.9988 | 0.99996 | 0.000013 | 0.0016 | 3730/3/6/237134 | 2.0 |
| engineered_scale_pos_weight | none | 147.0 | 0.99976 | 0.99969 | 0.99969 | 0.99993 | 0.9971 | 0.9995 | 0.9983 | 0.99995 | 0.000046 | 0.0005 | 3734/11/2/237126 | 1.3 |
| engineered_smote | SMOTE | — | 0.99982 | 0.99978 | 0.99978 | 0.99999 | 0.9837 | 0.9995 | 0.9915 | 0.99973 | 0.000261 | 0.0005 | 3734/62/2/237075 | 2.7 |
| engineered_smotenc | SMOTENC | — | 0.99974 | 0.99991 | 0.99991 | 1.00000 | 0.9850 | 0.9989 | 0.9919 | 0.99975 | 0.000240 | 0.0011 | 3732/57/4/237080 | 6.6 |

**Selection.** The engineered variants tie on validation AP (within 0.001), so the tie is broken by the lowest validation FPR and then by avoiding synthetic data. That gives `engineered`. SMOTE and SMOTENC raise false positives about five-fold at the same recall. Single-row inference takes about 0.13 ms for every variant. The test set was not used for selection. (On test, the v1 feature set happens to score slightly higher, which illustrates why selection must not use test data.)

**Operating point.** Sigmoid calibration, VERIFY ≥ 0.250 and HOLD ≥ 0.260, chosen on validation. On the test set this gives precision 99.92%, recall 99.84%, FPR 0.0013% and 6 missed frauds. All 6 are escalated by the rules: in the final decisions, **no test fraud is APPROVED** (3,730 HOLD, 4 REVIEW, 2 VERIFY).

**Cost of the rules.** 17,917 genuine test rows (7.6%) go to REVIEW, mostly `RECEIVER_PARTIALLY_CREDITED`, and 197,337 are conditionally approved, mostly because the sender balance is untracked or insufficient. Both are PaySim ledger artifacts. On a real ledger they would be genuine reconciliation exceptions.

**Pre-transaction model.** `pre_baseline` reaches test AP 0.99993 with before-execution data only. This is a **simulator artifact**, not a deployable result: in PaySim, fraud moves exactly the full balance, while 89–96% of genuine rows have `amount > oldbalanceOrg`.

**Calibration.** Isotonic calibration collapses the separated scores into 3 levels and loses ranking, so it is excluded. Sigmoid (Platt) is chosen. Test Brier: post 3.96e-5 → 3.95e-5. Pre 3.02e-5 → 3.13e-5 (worse) because test-period prevalence (1.55%) is about 10× that of validation (0.14%). Scores are therefore labelled "ML risk score", not probabilities.

**Before vs after (v1 → v2).** v1 reported PR-AUC 0.9972 and recall 98.8% on a random split. Those figures are not comparable with the chronological v2 split. The v1 model's score for the reported transaction was 0.141% with decision APPROVE. The legitimately retrained v2 model scores it at about 0.00001%. Its final decision is **REVIEW**, from the rule, with consistency `FAILED`.

### API (MLB-CO4)

- **Endpoints:** `POST /api/predict`, `GET /api/health`, `GET /api/model`, plus docs at `/api/docs`.
- **Request IDs:** taken from `X-Request-ID`, or generated if absent.
- **Errors:** structured `INVALID` and `ERROR` bodies.
- **Logging:** no amounts in logs.
- **Models:** loaded once per process.
- **CORS:** restricted via `WG_ALLOWED_ORIGINS`.
- **Thresholds:** configurable via `WG_<MODE>_VERIFY_THRESHOLD` and `WG_<MODE>_HOLD_THRESHOLD`.

The response contains the request ID, model version, scoring mode, ML risk score, final decision, financial-consistency status, triggered rules, explanations (ML, rules, decision), engineered features, expected and actual balances, recommended action and latency.

### Latency, measured (`reports/latency_*.json`, shown on the dashboard)

| Local (uvicorn, no network) | n | Mean | Median | P95 | P99 | Max | req/s | Errors |
|---|---|---|---|---|---|---|---|---|
| Sequential end-to-end ms | 1,000 | 1.59 | 1.48 | 2.17 | 3.03 | 26.02 | 615 | 0 |
| Concurrent (10 workers) end-to-end ms | 1,000 | 9.41 | 8.99 | 12.25 | 16.82 | 30.75 | 1,055 | 0 |
| Model inference ms (sequential) | | 0.28 | 0.26 | 0.36 | 0.75 | | | |

| Deployed (Vercel, measured from the client over the internet) | n | Mean | Median | P95 | P99 | Max | req/s | Errors |
|---|---|---|---|---|---|---|---|---|
| Sequential end-to-end ms | 200 | 231.86 | 230.03 | 259.77 | 279.81 | 338.46 | 4.3 | 0 |
| Concurrent (5 workers) end-to-end ms | 200 | 270.76 | 233.35 | 286.15 | 2,285.37 | 2,575.58 | 18.3 | 0 |
| Server processing / model inference, median ms | | | 1.98 / 1.02 | | | | | |

Local first request of the run: 47.5 ms. Deployed first request: 303.7 ms. Deployed latency is about 99% network: the server spends about 2 ms per request. The deployed concurrent P99 and maximum (~2.3–2.6 s) are cold starts of new serverless instances spun up for parallel load. These are two different environments, so local and deployed numbers should not be compared directly.

### Customer protection (FDS-CO5)

See `docs/POLICY.md`. The dashboard simulates the full flow: flag → hold this payment only → notify → OTP → confirm or dispute → appeal → reviewer release/reject/escalate → audit trail.

## Deliverables and objectives

| # | Deliverable | Where | Objective |
|---|---|---|---|
| 1 | Data-loading notebook | `notebooks/01_data_loading.ipynb`, `scripts/data_pipeline.py` | FDS-CO2 |
| 2 | Feature-engineering notebook | `notebooks/02_features.ipynb`, `api/features.py` | MLB-CO1 |
| 3 | Model notebook (XGBoost vs SMOTE) | `notebooks/03_model.ipynb`, `scripts/train_export.py` | MLB-CO3 |
| 4 | FastAPI package | `api/`, `models/` | MLB-CO4 |
| 5 | Latency script | `scripts/benchmark_latency.py`, `reports/latency_*.json` | MLB-CO4 |
| 6 | README | this file | all |
| 7 | Policy note | `docs/POLICY.md` (+ PDF) | FDS-CO5 |
| 8 | Frontend | `public/` | MLB-CO4, FDS-CO5 |
| 9 | Test suite | `tests/` (80 tests) | MLB-CO4 |
| 10 | Architecture | `docs/ARCHITECTURE.md` | all |
| 11 | Project report (PDF) | `reports/WalletGuard_Project_Report_v2.pdf` | all |

## Deploying to Vercel

1. Import the repository and set **Root Directory** to `wallet-guard`, with Framework Preset **Other** and no build command.
2. `api/index.py` is the function, and `vercel.json` routes `/api/*` and bundles `models/**`. `public/` is served statically.
3. Optional environment variables: `WG_ALLOWED_ORIGINS`, and threshold overrides.
4. Check `/api/health` after each deploy.

## Limitations

- PaySim is synthetic, and its artifacts make both models look near-perfect. Real-world performance is unknown.
- Customer history features (velocity, beneficiary age) are not used: PaySim sender IDs almost never repeat, and the UI cannot supply history.
- Calibration is fitted on validation steps with a different fraud prevalence from the test period.
- The appeal and review flow is a browser-only simulation with no real notifications, identity checks or persistence.
- Rule tolerances (fees, settlement) are illustrative defaults.
