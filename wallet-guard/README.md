# WalletGuard — PaySim Fraud Detection

WalletGuard is an end-to-end fraud-detection project for PaySim mobile-money `TRANSFER` and `CASH_OUT` transactions. It includes chunked data processing, balance-error feature engineering, XGBoost and SMOTE comparison, a FastAPI scoring service, latency measurement, and customer-protection guidance.

## Project layout

```text
wallet-guard/
├── data/
│   ├── raw/PaySim_dataset.csv
│   └── processed/{filtered.parquet,features.parquet}
├── notebooks/{01_data_loading,02_features,03_model}.ipynb
├── models/{xgboost_model.json,preprocessing.joblib,feature_names.json,threshold.json}
├── api/{main.py,schemas.py,predictor.py}
├── tests/{test_api.py,test_validation.py,test_feature_consistency.py}
├── reports/{WalletGuard_Project_Report.pdf,model_comparison.csv,error_analysis.md,threshold_validation.csv,latency_report.csv,confusion_matrices/,plots/,screenshots/}
├── docs/{POLICY.md,POLICY.pdf}
├── scripts/{train_export.py,test_latency.py,export_policy_pdf.py,export_project_report.py}
├── archive/legacy/       # Superseded artifacts retained for reference
├── requirements.txt      # API runtime deps (Vercel)
├── requirements-dev.txt  # notebooks, training, tests
└── README.md
```

Generated datasets, trained model files, reports, and plots appear after the notebooks run. The raw PaySim file is included locally as `data/raw/PaySim_dataset.csv` and is excluded from Git because of its size.

## Environment setup

The notebooks and API were executed with Python 3.11.16. Use Python 3.11 for the reproducible setup:

```bash
cd wallet-guard
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m ipykernel install --user --name wallet-guard --display-name "Python (WalletGuard)"
```

On macOS, install XGBoost's OpenMP runtime before running the API or training:

```bash
brew install libomp
```

The PaySim CSV is not committed to Git. If it is absent, obtain the dataset from its official source and place `PaySim_dataset.csv` at `data/raw/PaySim_dataset.csv`. Start Jupyter from this project directory and select the `Python (WalletGuard)` kernel:

```bash
jupyter lab
```

## Run the notebooks in order

Run these notebooks in order:

1. `notebooks/01_data_loading.ipynb` reads the raw CSV in chunks and writes `data/processed/filtered.parquet`.
2. `notebooks/02_features.ipynb` derives and validates sender/destination balance-error features and writes `data/processed/features.parquet`.
3. `notebooks/03_model.ipynb` trains and compares baseline, weighted, and SMOTE XGBoost models; exports the selected model, preprocessing, feature order, and threshold; and checks notebook/API feature and probability consistency. Evidence is saved in `reports/`.

To execute notebook 03 headlessly after notebooks 01 and 02 have run:

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=3600 notebooks/03_model.ipynb
```

The training script intentionally caps the majority-class training sample at 200,000 rows for practical run time, retains all minority examples, and leaves validation/test sets at their natural class distribution. The notebook and report state this sampling choice.

## Start and test the API

Run from the project root after completing the notebooks:

```bash
uvicorn api.main:app --reload --port 8000
```

Dashboard: <http://127.0.0.1:8000/dashboard/>  
Interactive API documentation: <http://127.0.0.1:8000/docs>

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | API/model readiness |
| POST | `/predict` | Score a transaction |
| GET | `/dashboard/` | Local model-results dashboard |

Example request:

```json
{
  "type": "TRANSFER",
  "amount": 5000,
  "oldbalanceOrg": 10000,
  "newbalanceOrig": 5000,
  "oldbalanceDest": 2000,
  "newbalanceDest": 7000,
  "step": 25
}
```

The response contains the score, model threshold decision, risk band, recommended action, and engineered features. A high score can pause only the transaction; the model does not freeze a wallet.

Run automated checks:

```bash
pytest -q
```

Measure client-observed latency in a second terminal while the API is running:

```bash
python scripts/test_latency.py http://127.0.0.1:8000 200
```

The script writes actual successful/failed request counts and latency summaries to `reports/latency_report.csv`. Do not substitute model-only inference time for end-to-end request time.

Regenerate the required policy PDF after editing the policy source:

```bash
python scripts/export_policy_pdf.py
```

After running the notebooks and producing the reports, build the full submission report:

```bash
python scripts/export_project_report.py
```

This writes `reports/WalletGuard_Project_Report.pdf` with the executed methods, model metrics, threshold/error analysis, plots, API and consistency evidence, latency results, policy summary, and limitations.

## Results and limitations

`reports/model_comparison.csv` is written from the completed training run; it reports PR-AUC, ROC-AUC, precision, recall, F1, accuracy, false-positive rate, and confusion-matrix counts for the baseline, class-weighted, and SMOTE experiments. ROC and precision-recall curves, and confusion-matrix plots for each model, are saved under `reports/plots/` and `reports/confusion_matrices/`. `reports/threshold_validation.csv` and `reports/threshold_validation_summary.json` provide validation-set threshold evidence; `models/threshold.json` records the selected operating threshold.

Screenshots of the running dashboard and an API prediction are saved under `reports/screenshots/`.

The executed run used 205,338 sampled training rows and an untouched, natural-prevalence test set of 554,082 rows. At threshold 0.5:

| Model | PR-AUC | Precision | Recall | FPR |
|---|---:|---:|---:|---:|
| Baseline XGBoost | 0.9270 | 72.3% | 87.9% | 0.1001% |
| Raw features + `scale_pos_weight` | 0.9280 | 25.3% | 99.6% | 0.8745% |
| Engineered + `scale_pos_weight` | 0.9972 | 95.0% | 99.7% | 0.0156% |
| Engineered + SMOTE | 0.9976 | 94.9% | 99.8% | 0.0159% |

The validation-selected hold threshold was 0.999127. On the untouched test set it produced 98.78% recall and 0.0040% FPR, so it did **not** meet the 99% recall goal on test data. These are one local run's results, not a production guarantee.

The final API latency run completed 200/200 requests successfully on localhost: average 6.27 ms, median 5.88 ms, and p95 7.20 ms. Full local measurements are saved in `reports/latency_report.csv`.

PaySim is synthetic. Balance behavior and performance may not generalize to a real wallet provider. The training sample cap and random stratified split also limit conclusions about future-period performance. Fraud scores are decision-support signals, not proof of wrongdoing. Consult [docs/POLICY.md](docs/POLICY.md) for the appeal, human-review, and customer-protection process.

### False-positive and false-negative analysis

The engineered, class-weighted model's untouched test set contained 552,439 legitimate and 1,643 fraudulent transactions. At the 0.50 review threshold, it flagged 86 legitimate transactions (0.0156% FPR) and missed 5 frauds (0.30% of test frauds). At the validation-selected 0.999127 hold threshold, it flagged 22 legitimate transactions for the high-risk hold band (0.0040% FPR) and 20 frauds fell below that hold threshold (1.22% of test frauds). Of those 20, 15 were still above 0.50 and would be queued for review; 5 were below 0.50 and would be approved by the API.

Raising the threshold reduced high-band false positives by 64 while increasing frauds below the threshold by 15. The trade-off is not a claim that one threshold is universally best: `reports/error_analysis.md` documents the confusion counts, rates, API decision bands, and limitations. A medium-band false positive can delay a legitimate payment; a high-band false positive can pause that transaction. A false negative can allow a fraudulent payment. Thresholds should be reviewed against real outcomes and customer impact before deployment.

## Deploying to Vercel

1. Import the GitHub repo in Vercel and set **Root Directory** to `wallet-guard`.
2. Framework preset: **Other** (the Python function is `api/index.py`). No build command needed.
3. `requirements.txt` holds only runtime deps (`xgboost-cpu` keeps the function under the size limit); `public/` is served as the static dashboard and `/api/*` is routed to FastAPI.
4. After deploy, check `https://<your-app>.vercel.app/api/health`.
