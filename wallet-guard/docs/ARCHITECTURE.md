# WalletGuard architecture and data flow

## Offline pipeline (training)

```mermaid
flowchart LR
  A[PaySim CSV<br/>6,362,620 rows] -->|scripts/data_pipeline.py<br/>chunks, usecols, float64| B[filtered.parquet<br/>2,770,409 TRANSFER + CASH_OUT]
  B -->|api/features.py<br/>shared feature code| C[Feature matrices]
  C --> D{Chronological split<br/>train 1–300 · val 301–400 · test 401–743}
  D -->|train only| E[XGBoost variants<br/>baseline · spw · SMOTE · SMOTENC]
  D -->|validation only| F[Feature ablation · model selection<br/>calibration · cost-based thresholds]
  E --> F
  F --> G[models/post_transaction/<br/>models/pre_transaction/<br/>model.json + metadata.json]
  D -->|test, once| H[reports/model_metrics.json<br/>plots, policy evaluation]
  H --> I[public/metrics.json<br/>public/plots/]
```

## Online request flow

```mermaid
sequenceDiagram
  participant UI as Dashboard (public/)
  participant API as FastAPI (api/main.py)
  participant V as Validation (api/schemas.py)
  participant ML as Model (api/model.py)
  participant R as Rules (api/rules.py)
  UI->>API: POST /api/predict (X-Request-ID)
  API->>V: Pydantic validation
  V-->>UI: 422 INVALID + field errors (if malformed)
  API->>ML: build_matrix(features) → XGBoost → sigmoid calibration
  ML-->>API: ML risk score, TreeSHAP contributions
  API->>R: check_consistency(tx, mode)
  R-->>API: status, rule hits (category, severity)
  API->>R: decide(score, thresholds, report)
  R-->>API: final decision = max(ML band, rules)
  API-->>UI: decision, reasons, balances, features, latency, request ID
```

## Components

| Path | Responsibility |
|---|---|
| `api/features.py` | One NumPy feature function used by training (millions of rows) and by the API (one row). Lists the features for each mode and when each is known. |
| `api/model.py` | Loads both models once per process, applies calibration, returns TreeSHAP contributions. |
| `api/rules.py` | Financial-consistency checks and the decision engine. Never changes the ML score. |
| `api/config.py` | Thresholds (from metadata, overridable by environment), rule tolerances, validation limits, CORS origins. |
| `api/schemas.py` | Request and response contracts (OpenAPI at `/api/docs`). |
| `api/main.py` | Endpoints, request IDs, structured errors, privacy-aware logging. |
| `public/` | Static dashboard (Vercel CDN): scoring, evaluation, features, appeal simulation. |
| `scripts/data_pipeline.py` | Memory-efficient loading and measurement. |
| `scripts/train_export.py` | Training, comparison, calibration, thresholds, policy evaluation, export. |
| `scripts/benchmark_latency.py` | Local and deployed latency benchmarks. |

## Scoring modes

| Mode | Uses | Purpose |
|---|---|---|
| `post_transaction` | Before **and** after balances, balance errors | Monitoring and reconciliation after execution |
| `pre_transaction` | Amount, type, current balances, simulated hour | Authorization before execution (after-balances do not exist yet) |

If post-transaction mode is requested without after-balances, the API falls back to the pre-transaction model and marks consistency as `UNVERIFIABLE`.

## Deployment

Vercel uses `wallet-guard` as the project root. `api/index.py` is the Python function, and `vercel.json` routes `/api/*` to it and bundles `models/**`. The runtime dependencies are FastAPI, Pydantic, NumPy and `xgboost-cpu`; pandas and scikit-learn are needed only for training. `public/` is served as static files.
