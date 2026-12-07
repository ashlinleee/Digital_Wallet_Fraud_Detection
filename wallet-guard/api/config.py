"""Central configuration: thresholds, rule tolerances, validation limits, CORS.

Risk thresholds come from each model's ``metadata.json`` (chosen on validation
data by ``scripts/train_export.py``) and can be overridden with environment
variables, e.g. ``WG_POST_TRANSACTION_HOLD_THRESHOLD=0.8``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("WG_MODEL_DIR", PROJECT_ROOT / "models"))

MODES = ("post_transaction", "pre_transaction")

# PaySim: 744 simulated hours (30 days); observed steps are 1..743.
MIN_STEP = 1
MAX_STEP = 743
# Larger than any PaySim value (max amount ≈ 9.2e7, max balance ≈ 3.6e8).
MAX_MONEY = 1e12

DEFAULT_ORIGINS = (
    "https://digital-wallet-fraud-detection.vercel.app,"
    "http://localhost:8000,http://127.0.0.1:8000"
)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("WG_ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",")
    if origin.strip()
]


@dataclass(frozen=True)
class RuleConfig:
    # Absolute tolerance for "balances agree" (currency has 2 decimal places).
    tolerance: float = 0.01
    # Sender over-debit up to this share of the amount may be a fee.
    fee_tolerance_ratio: float = 0.02
    fee_tolerance_cap: float = 500.0


RULES = RuleConfig(
    tolerance=float(os.getenv("WG_BALANCE_TOLERANCE", 0.01)),
    fee_tolerance_ratio=float(os.getenv("WG_FEE_TOLERANCE_RATIO", 0.02)),
    fee_tolerance_cap=float(os.getenv("WG_FEE_TOLERANCE_CAP", 500.0)),
)


@dataclass(frozen=True)
class Thresholds:
    verify: float
    hold: float
    source: str = "metadata"
    notes: dict = field(default_factory=dict)


def thresholds_for(mode: str, metadata: dict) -> Thresholds:
    saved = metadata["thresholds"]
    prefix = f"WG_{mode.upper()}_"
    verify = float(os.getenv(prefix + "VERIFY_THRESHOLD", saved["verify"]))
    hold = float(os.getenv(prefix + "HOLD_THRESHOLD", saved["hold"]))
    source = "environment" if (
        os.getenv(prefix + "VERIFY_THRESHOLD") or os.getenv(prefix + "HOLD_THRESHOLD")
    ) else "metadata (validation-selected)"
    if not 0 <= verify <= hold <= 1:
        raise ValueError(f"{mode}: thresholds must satisfy 0 <= verify <= hold <= 1")
    return Thresholds(verify=verify, hold=hold, source=source)
