"""Shared feature engineering for training and inference (NumPy only).

The same function is used by ``scripts/train_export.py`` on millions of rows and
by the API on a single request, so training/serving skew is impossible as long
as both call :func:`build_features`.

Two scoring modes are supported:

* ``post_transaction`` – monitoring after execution. Uses observed before *and*
  after balances, including balance-error features.
* ``pre_transaction`` – authorization before execution. Uses only information
  that exists before the transaction is applied (amount, type, current
  balances, simulated time). No after-balances, no balance errors.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

# Absolute tolerance for float comparisons on currency values (PaySim has 2 dp).
TOLERANCE = 0.01
# Cap for ratio features so a zero/near-zero denominator cannot create inf.
RATIO_CAP = 1_000.0

NUMERIC_FIELDS = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)
PRE_FIELDS = ("amount", "oldbalanceOrg", "oldbalanceDest")

# Original PaySim columns only (baseline "before feature engineering").
RAW_FEATURES = [
    "isTransfer",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

# Feature set used by the v1 model (kept for before/after comparison).
LEGACY_V1_FEATURES = [
    "isTransfer", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
    "newbalanceDest", "expectedOrigBalance", "origBalanceError",
    "absOrigBalanceError", "origBalanceErrorRatio", "expectedDestBalance",
    "destBalanceError", "absDestBalanceError", "destBalanceErrorRatio", "hour",
    "origZeroBoth", "destZeroBoth",
]

# All post-transaction candidates evaluated during feature selection.
POST_CANDIDATE_FEATURES = RAW_FEATURES + [
    "origBalanceError",
    "destBalanceError",
    "absOrigBalanceError",
    "absDestBalanceError",
    "origBalanceErrorRatio",
    "destBalanceErrorRatio",
    "amountToSenderBalance",
    "senderBalanceChange",
    "receiverBalanceChange",
    "senderDrained",
    "origZeroBoth",
    "destZeroBoth",
    "insufficientBalance",
    "origDiscrepancy",
    "destDiscrepancy",
    "hour",
]

# Groups removed together during ablation (a feature and its close variants).
POST_FEATURE_GROUPS = {
    "absolute_errors": ["absOrigBalanceError", "absDestBalanceError"],
    "error_ratios": ["origBalanceErrorRatio", "destBalanceErrorRatio"],
    "amount_to_sender_balance": ["amountToSenderBalance"],
    "balance_changes": ["senderBalanceChange", "receiverBalanceChange"],
    "drain_and_zero_flags": ["senderDrained", "origZeroBoth", "destZeroBoth"],
    "insufficient_balance": ["insufficientBalance"],
    "discrepancy_flags": ["origDiscrepancy", "destDiscrepancy"],
    "hour": ["hour"],
}

PRE_FEATURES = [
    "isTransfer",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amountToSenderBalance",
    "fullBalanceAttempt",
    "insufficientBalance",
    "origZeroBalance",
    "destZeroBalance",
    "hour",
]

# When each feature is known (documentation + UI).
FEATURE_AVAILABILITY = {
    "isTransfer": "pre", "amount": "pre", "oldbalanceOrg": "pre",
    "oldbalanceDest": "pre", "amountToSenderBalance": "pre",
    "fullBalanceAttempt": "pre", "insufficientBalance": "pre",
    "origZeroBalance": "pre", "destZeroBalance": "pre", "hour": "pre",
    "newbalanceOrig": "post", "newbalanceDest": "post",
    "origBalanceError": "post", "destBalanceError": "post",
    "absOrigBalanceError": "post", "absDestBalanceError": "post",
    "origBalanceErrorRatio": "post", "destBalanceErrorRatio": "post",
    "senderBalanceChange": "post", "receiverBalanceChange": "post",
    "senderDrained": "post", "origZeroBoth": "post", "destZeroBoth": "post",
    "origDiscrepancy": "post", "destDiscrepancy": "post",
    "expectedOrigBalance": "pre", "expectedDestBalance": "pre",
}


def _array(records: Mapping[str, Any], name: str) -> np.ndarray:
    value = np.asarray(records[name], dtype=np.float64)
    return np.atleast_1d(value)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """numerator / denominator with a floor on the denominator and a cap."""
    ratio = numerator / np.maximum(denominator, TOLERANCE)
    return np.clip(ratio, 0.0, RATIO_CAP)


def compute_all_features(records: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Compute every candidate feature that the inputs allow.

    ``records`` maps field name → scalar or array (a pandas DataFrame works).
    After-balance features are only produced when both after-balances exist.
    """
    types = np.atleast_1d(np.asarray(records["type"]).astype(str))
    amount = _array(records, "amount")
    old_org = _array(records, "oldbalanceOrg")
    old_dest = _array(records, "oldbalanceDest")
    step = (
        _array(records, "step") if "step" in records else np.ones_like(amount)
    )
    for name, values in (("amount", amount), ("oldbalanceOrg", old_org),
                         ("oldbalanceDest", old_dest), ("step", step)):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN or infinite values")

    out: dict[str, np.ndarray] = {
        "isTransfer": (types == "TRANSFER").astype(np.float64),
        "amount": amount,
        "oldbalanceOrg": old_org,
        "oldbalanceDest": old_dest,
        "hour": np.mod(step, 24).astype(np.float64),
        "amountToSenderBalance": _safe_ratio(amount, old_org),
        "fullBalanceAttempt": (
            (old_org > TOLERANCE) & (np.abs(amount - old_org) <= TOLERANCE)
        ).astype(np.float64),
        "insufficientBalance": (amount > old_org + TOLERANCE).astype(np.float64),
        "origZeroBalance": (old_org <= TOLERANCE).astype(np.float64),
        "destZeroBalance": (old_dest <= TOLERANCE).astype(np.float64),
        # Computed (not observed) expected balances – v1 legacy features only.
        "expectedOrigBalance": old_org - amount,
        "expectedDestBalance": old_dest + amount,
    }

    has_after = "newbalanceOrig" in records and "newbalanceDest" in records
    if has_after:
        new_org = _array(records, "newbalanceOrig")
        new_dest = _array(records, "newbalanceDest")
        if not (np.isfinite(new_org).all() and np.isfinite(new_dest).all()):
            raise ValueError("after-balances contain NaN or infinite values")
        orig_error = old_org - amount - new_org
        dest_error = old_dest + amount - new_dest
        # Round away float noise (inputs have 2 dp) so 0.1+0.2 style residue is 0.
        orig_error = np.where(np.abs(orig_error) <= TOLERANCE / 2, 0.0, orig_error)
        dest_error = np.where(np.abs(dest_error) <= TOLERANCE / 2, 0.0, dest_error)
        positive = amount > 0
        out.update(
            {
                "newbalanceOrig": new_org,
                "newbalanceDest": new_dest,
                "origBalanceError": orig_error,
                "destBalanceError": dest_error,
                "absOrigBalanceError": np.abs(orig_error),
                "absDestBalanceError": np.abs(dest_error),
                "origBalanceErrorRatio": _safe_ratio(
                    np.abs(orig_error), np.maximum(old_org, amount)
                ),
                "destBalanceErrorRatio": _safe_ratio(
                    np.abs(dest_error), np.maximum(old_dest, amount)
                ),
                "senderBalanceChange": old_org - new_org,
                "receiverBalanceChange": new_dest - old_dest,
                "senderDrained": (
                    (old_org > TOLERANCE)
                    & (new_org <= TOLERANCE)
                    & (np.abs(amount - old_org) <= TOLERANCE)
                ).astype(np.float64),
                "origZeroBoth": (
                    (old_org <= TOLERANCE) & (new_org <= TOLERANCE) & positive
                ).astype(np.float64),
                "destZeroBoth": (
                    (old_dest <= TOLERANCE) & (new_dest <= TOLERANCE) & positive
                ).astype(np.float64),
                "origDiscrepancy": (np.abs(orig_error) > TOLERANCE).astype(np.float64),
                "destDiscrepancy": (np.abs(dest_error) > TOLERANCE).astype(np.float64),
            }
        )
    return out


def build_matrix(records: Mapping[str, Any], feature_names: list[str]) -> np.ndarray:
    """Return a float64 matrix (rows × features) in the given order."""
    features = compute_all_features(records)
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise ValueError(f"Cannot compute features {missing} from the given inputs")
    return np.column_stack([features[name] for name in feature_names])
