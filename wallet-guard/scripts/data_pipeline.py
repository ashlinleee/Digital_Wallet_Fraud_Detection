"""Memory-efficient PaySim loading (FDS-CO2).

Reads the ~6.36M-row PaySim CSV in chunks with ``usecols`` and explicit dtypes,
keeps only TRANSFER and CASH_OUT rows while reading, and writes
``data/processed/filtered.parquet``. Monetary columns are float64: PaySim
amounts reach ~92 million, beyond float32's ~7 significant digits, so float32
would silently corrupt cents and therefore the balance-error features.

Run ``python scripts/data_pipeline.py --compare`` to also measure a naive
``pd.read_csv`` (default dtypes, all columns) in a separate process. Results go
to ``reports/data_loading.json``.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "PaySim_dataset.csv"
FILTERED_PATH = ROOT / "data" / "processed" / "filtered.parquet"
REPORT_PATH = ROOT / "reports" / "data_loading.json"

USECOLS = [
    "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]
DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}
KEEP_TYPES = ("TRANSFER", "CASH_OUT")


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def naive_load(path: Path = RAW_PATH) -> dict:
    started = time.perf_counter()
    frame = pd.read_csv(path)
    filtered = frame[frame["type"].isin(KEEP_TYPES)]
    return {
        "method": "pd.read_csv, default dtypes, all 11 columns, filter after load",
        "seconds": round(time.perf_counter() - started, 2),
        "rows_read": int(len(frame)),
        "rows_kept": int(len(filtered)),
        "frame_memory_mb": round(frame.memory_usage(deep=True).sum() / 1e6, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }


def optimized_load(
    path: Path = RAW_PATH, output: Path = FILTERED_PATH, chunksize: int = 500_000
) -> dict:
    started = time.perf_counter()
    rows_read = 0
    parts = []
    flagged = {"flagged_total": 0, "flagged_and_fraud": 0}
    type_counts: dict[str, int] = {}
    for chunk in pd.read_csv(path, usecols=USECOLS, dtype=DTYPES, chunksize=chunksize):
        rows_read += len(chunk)
        for name, count in chunk["type"].value_counts().items():
            type_counts[str(name)] = type_counts.get(str(name), 0) + int(count)
        flagged["flagged_total"] += int(chunk["isFlaggedFraud"].sum())
        flagged["flagged_and_fraud"] += int(
            ((chunk["isFlaggedFraud"] == 1) & (chunk["isFraud"] == 1)).sum()
        )
        kept = chunk[chunk["type"].isin(KEEP_TYPES)]
        parts.append(kept.drop(columns="isFlaggedFraud"))
    data = pd.concat(parts, ignore_index=True)
    data["type"] = data["type"].astype(str).astype("category")
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(output, index=False)
    fraud = data["isFraud"] == 1
    return {
        "method": f"chunksize={chunksize:,}, usecols, explicit dtypes (float64 money), filter per chunk",
        "seconds": round(time.perf_counter() - started, 2),
        "rows_read": rows_read,
        "rows_kept": int(len(data)),
        "frame_memory_mb": round(data.memory_usage(deep=True).sum() / 1e6, 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "all_type_counts": type_counts,
        "kept_type_counts": {
            str(k): int(v) for k, v in data["type"].value_counts().items()
        },
        "fraud_rows": int(fraud.sum()),
        "genuine_rows": int((~fraud).sum()),
        "fraud_rate": float(fraud.mean()),
        "fraud_by_type": {
            str(k): int(v) for k, v in data.loc[fraud, "type"].value_counts().items()
        },
        "step_range": [int(data["step"].min()), int(data["step"].max())],
        "isFlaggedFraud": flagged,
        "float32_precision_check": _float32_loss(data),
    }


def _float32_loss(data: pd.DataFrame) -> dict:
    """How many amounts change by ≥ 1 cent when stored as float32."""
    amount = data["amount"].to_numpy()
    error = np.abs(amount.astype(np.float32).astype(np.float64) - amount)
    return {
        "rows_with_cent_error_if_float32": int((error >= 0.005).sum()),
        "max_abs_error_if_float32": float(error.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="also time a naive load")
    parser.add_argument("--naive-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.naive_only:
        print(json.dumps(naive_load()))
        return
    report = {"optimized": optimized_load()}
    if args.compare:
        # Separate process so peak RSS figures do not contaminate each other.
        completed = subprocess.run(
            [sys.executable, __file__, "--naive-only"],
            check=True, capture_output=True, text=True,
        )
        report["naive"] = json.loads(completed.stdout.strip().splitlines()[-1])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
