"""Measure end-to-end latency for valid prediction requests."""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PAYLOAD = {
    "type": "TRANSFER",
    "amount": 5000,
    "oldbalanceOrg": 10000,
    "newbalanceOrig": 5000,
    "oldbalanceDest": 2000,
    "newbalanceDest": 7000,
    "step": 25,
}


def send_request(url: str) -> tuple[bool, float]:
    request = Request(
        f"{url}/predict",
        data=json.dumps(PAYLOAD).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=10) as response:
            response.read()
            return response.status == 200, (time.perf_counter() - started) * 1000
    except HTTPError:
        return False, (time.perf_counter() - started) * 1000
    except (URLError, TimeoutError):
        return False, (time.perf_counter() - started) * 1000


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if count < 1:
        raise ValueError("Request count must be at least one.")

    for _ in range(min(10, count)):
        success, _ = send_request(url)
        if not success:
            raise RuntimeError("Warm-up prediction request failed; check the API and model artifacts.")

    latencies = []
    failed = 0
    for _ in range(count):
        success, latency_ms = send_request(url)
        if success:
            latencies.append(latency_ms)
        else:
            failed += 1

    if not latencies:
        raise RuntimeError("No requests succeeded; no latency statistics can be calculated.")

    sorted_times = sorted(latencies)
    result = {
        "url": url,
        "requests_attempted": count,
        "successful_requests": len(latencies),
        "failed_requests": failed,
        "average_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "minimum_latency_ms": min(latencies),
        "maximum_latency_ms": max(latencies),
        "p95_latency_ms": sorted_times[max(math.ceil(0.95 * len(sorted_times)) - 1, 0)],
    }
    output = root / "reports" / "latency_report.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)
    print("Client-observed end-to-end latency (milliseconds)")
    for key, value in result.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
    print(f"Saved report: {output}")


if __name__ == "__main__":
    main()
