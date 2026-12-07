"""API latency benchmark (MLB-CO4).

Measures, for a running WalletGuard API:
  * the first request of the run (cold start if the server was idle/new),
  * warmed-up sequential requests,
  * warmed-up concurrent requests (thread pool, keep-alive connections),
reporting mean / median / min / max / p95 / p99 end-to-end latency, the
server-reported model-inference and processing time, requests per second and
error rate.

Examples
  python scripts/benchmark_latency.py --url http://127.0.0.1:8000 --label local -n 1000
  python scripts/benchmark_latency.py --url https://digital-wallet-fraud-detection.vercel.app \
      --label deployed -n 200 --concurrency 5

Results: reports/latency_<label>.json, merged into public/latency.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PAYLOADS = [
    {"type": "CASH_OUT", "step": 100, "amount": 2000, "oldbalanceOrg": 20000,
     "newbalanceOrig": 18000, "oldbalanceDest": 5000, "newbalanceDest": 7000},
    {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
     "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0},
    {"type": "TRANSFER", "step": 100, "amount": 20000, "oldbalanceOrg": 30000,
     "newbalanceOrig": 10000, "oldbalanceDest": 5000, "newbalanceDest": 5000},
    {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
     "newbalanceOrig": 0, "oldbalanceDest": 10000, "newbalanceDest": 60000},
]


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize(samples: list[dict], wall_seconds: float) -> dict:
    ok = [s for s in samples if s["ok"]]
    e2e = [s["e2e_ms"] for s in ok]
    model = [s["model_ms"] for s in ok if s["model_ms"] is not None]
    server = [s["server_ms"] for s in ok if s["server_ms"] is not None]

    def stats(values: list[float]) -> dict:
        if not values:
            return {}
        return {
            "mean": round(statistics.mean(values), 2),
            "median": round(statistics.median(values), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "p95": round(percentile(values, 0.95), 2),
            "p99": round(percentile(values, 0.99), 2),
        }

    return {
        "requests": len(samples),
        "successful": len(ok),
        "errors": len(samples) - len(ok),
        "error_rate": round((len(samples) - len(ok)) / max(len(samples), 1), 4),
        "wall_seconds": round(wall_seconds, 3),
        "requests_per_second": round(len(samples) / wall_seconds, 2) if wall_seconds else None,
        "end_to_end_ms": stats(e2e),
        "server_processing_ms": stats(server),
        "model_inference_ms": stats(model),
    }


_local = threading.local()


def client(base: str) -> httpx.Client:
    if not hasattr(_local, "client"):
        _local.client = httpx.Client(base_url=base, timeout=30)
    return _local.client


def one(base: str, i: int) -> dict:
    payload = PAYLOADS[i % len(PAYLOADS)]
    started = time.perf_counter()
    try:
        response = client(base).post("/api/predict", json=payload)
        e2e = (time.perf_counter() - started) * 1000
        ok = response.status_code == 200
        body = response.json() if ok else {}
        latency = body.get("latency", {})
        return {"ok": ok, "e2e_ms": e2e, "status": response.status_code,
                "model_ms": latency.get("model_inference_ms"),
                "server_ms": latency.get("server_processing_ms")}
    except Exception as exc:  # network errors count as failures
        return {"ok": False, "e2e_ms": (time.perf_counter() - started) * 1000,
                "status": type(exc).__name__, "model_ms": None, "server_ms": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--label", default="local", choices=["local", "deployed"])
    parser.add_argument("-n", "--requests", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if args.requests < 100:
        raise SystemExit("Use at least 100 requests for meaningful percentiles.")
    base = args.url.rstrip("/")

    # 1) first request of the run (fresh connection; cold start if server idle)
    first = one(base, 0)

    # 2) warm-up (discarded)
    for i in range(args.warmup):
        one(base, i)

    # 3) sequential
    started = time.perf_counter()
    sequential = [one(base, i) for i in range(args.requests)]
    seq_summary = summarize(sequential, time.perf_counter() - started)

    # 4) concurrent
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        concurrent = list(pool.map(lambda i: one(base, i), range(args.requests)))
    conc_summary = summarize(concurrent, time.perf_counter() - started)

    result = {
        "label": args.label,
        "url": base,
        "measured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": ("local uvicorn on the development machine (no network)"
                        if args.label == "local" else
                        "deployed Vercel serverless function, measured from the client over the internet"),
        "first_request": {
            "note": "First request of this run on a new connection. It is a true cold "
                    "start only if the server/function instance was idle or newly started.",
            "end_to_end_ms": round(first["e2e_ms"], 2),
            "server_processing_ms": first["server_ms"],
            "model_inference_ms": first["model_ms"],
            "ok": first["ok"],
        },
        "warmup_requests": args.warmup,
        "sequential": seq_summary,
        "concurrent": {"workers": args.concurrency, **conc_summary},
    }
    out = ROOT / "reports" / f"latency_{args.label}.json"
    out.write_text(json.dumps(result, indent=2))
    public = ROOT / "public" / "latency.json"
    merged = json.loads(public.read_text()) if public.exists() else {}
    merged[args.label] = result
    public.write_text(json.dumps(merged, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
