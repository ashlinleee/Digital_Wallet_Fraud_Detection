"""Financial-consistency checks and the policy decision engine.

The ML score and the rules are independent inputs. The final decision is the
most severe of (a) the ML band and (b) every triggered rule. Rules never change
the ML score.

Decision severity: APPROVE < VERIFY < REVIEW < HOLD. INVALID is produced by
input validation before this module is reached.

Issue categories keep fraud risk apart from operational problems:
  FRAUD_RISK        – pattern associated with fraud
  RECONCILIATION    – money movement does not reconcile (settlement/ledger)
  PROCESSING_ERROR  – ledger moved differently from the instruction
  DATA_QUALITY      – balance information missing or untracked
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from api.config import RULES, RuleConfig, Thresholds

SEVERITY = {"APPROVE": 0, "VERIFY": 1, "REVIEW": 2, "HOLD": 3}


@dataclass
class RuleHit:
    code: str
    decision: str  # minimum decision this rule forces
    category: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    condition: str | None = None  # for APPROVE-level hits: what must be confirmed

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConsistencyReport:
    status: str  # PASSED | EXPLAINED | FAILED | PENDING | UNVERIFIABLE | NOT_APPLICABLE
    sender_expected: float | None
    sender_actual: float | None
    sender_difference: float | None  # expected − actual
    receiver_expected: float | None
    receiver_actual: float | None
    receiver_difference: float | None  # expected − actual (positive = shortfall)
    hits: list[RuleHit]


def _money(value: float) -> str:
    return f"{value:,.2f}"


def check_consistency(
    tx: dict[str, Any], mode: str, config: RuleConfig = RULES
) -> ConsistencyReport:
    tol = config.tolerance
    amount = float(tx["amount"])
    old_org = float(tx["oldbalanceOrg"])
    old_dest = float(tx["oldbalanceDest"])
    new_org = tx.get("newbalanceOrig")
    new_dest = tx.get("newbalanceDest")
    settlement = tx.get("settlement_status") or "COMPLETED"
    hits: list[RuleHit] = []

    sender_expected = old_org - amount
    receiver_expected = old_dest + amount

    # ---- rules that only need pre-transaction information -----------------
    full_balance = old_org > tol and abs(amount - old_org) <= tol
    insufficient = amount > old_org + tol
    if full_balance and tx["type"] == "TRANSFER":
        hits.append(RuleHit(
            "FULL_BALANCE_TRANSFER", "VERIFY", "FRAUD_RISK",
            "Transfer moves the sender's entire balance. Legitimate full-balance "
            "transfers exist, so this requests step-up verification, not a block.",
            {"amount": amount, "sender_balance_before": old_org},
        ))
    elif full_balance:
        hits.append(RuleHit(
            "FULL_BALANCE_CASH_OUT", "VERIFY", "FRAUD_RISK",
            "Cash-out empties the sender's balance; step-up verification requested.",
            {"amount": amount, "sender_balance_before": old_org},
        ))

    if mode == "pre_transaction":
        if insufficient:
            hits.append(RuleHit(
                "AMOUNT_EXCEEDS_BALANCE", "APPROVE", "DATA_QUALITY",
                f"Amount exceeds the recorded wallet balance by {_money(amount - old_org)}.",
                {"shortfall": amount - old_org},
                condition="Confirm a linked funding source covers the shortfall before settlement.",
            ))
        return ConsistencyReport(
            "NOT_APPLICABLE", sender_expected, None, None,
            receiver_expected, None, None, hits,
        )

    if new_org is None or new_dest is None:
        hits.append(RuleHit(
            "BALANCES_UNAVAILABLE", "REVIEW", "DATA_QUALITY",
            "After-transaction balances were not supplied, so settlement cannot be "
            "reconciled. Scored with the pre-transaction model instead.",
            {"newbalanceOrig_missing": new_org is None,
             "newbalanceDest_missing": new_dest is None},
        ))
        return ConsistencyReport(
            "UNVERIFIABLE", sender_expected,
            None if new_org is None else float(new_org), None,
            receiver_expected,
            None if new_dest is None else float(new_dest), None, hits,
        )

    new_org = float(new_org)
    new_dest = float(new_dest)
    sender_diff = sender_expected - new_org  # >0: debited more than amount
    receiver_diff = receiver_expected - new_dest  # >0: credited less than amount
    if abs(sender_diff) <= tol:
        sender_diff = 0.0
    if abs(receiver_diff) <= tol:
        receiver_diff = 0.0

    # ---- sender side -------------------------------------------------------
    if sender_diff > 0:
        fee_limit = min(config.fee_tolerance_ratio * amount, config.fee_tolerance_cap)
        if sender_diff <= fee_limit:
            hits.append(RuleHit(
                "POSSIBLE_FEE", "APPROVE", "RECONCILIATION",
                f"Sender was debited {_money(sender_diff)} more than the amount, "
                "within the configured fee tolerance.",
                {"extra_debit": sender_diff, "fee_limit": fee_limit},
                condition="Match the extra debit to the published fee schedule.",
            ))
        else:
            hits.append(RuleHit(
                "SENDER_OVER_DEBITED", "REVIEW", "PROCESSING_ERROR",
                f"Sender balance is {_money(sender_diff)} lower than expected after "
                "this transaction (more than any plausible fee).",
                {"expected": sender_expected, "actual": new_org, "difference": sender_diff},
            ))
    elif sender_diff < 0:
        if insufficient and new_org <= tol:
            untracked = old_org <= tol
            hits.append(RuleHit(
                "SENDER_BALANCE_NOT_TRACKED" if untracked else "AMOUNT_EXCEEDS_BALANCE",
                "APPROVE", "DATA_QUALITY",
                ("Sender wallet balance is not recorded (0 → 0)."
                 if untracked else
                 f"Amount exceeds the recorded wallet balance by {_money(amount - old_org)}; "
                 "balance ended at 0."),
                {"shortfall": amount - old_org},
                condition="Confirm the transaction was funded from a linked source "
                          "(card/bank) or an untracked balance.",
            ))
        else:
            hits.append(RuleHit(
                "SENDER_UNDER_DEBITED", "REVIEW", "PROCESSING_ERROR",
                f"Sender was debited {_money(-sender_diff)} less than the transaction "
                "amount.",
                {"expected": sender_expected, "actual": new_org, "difference": sender_diff},
            ))

    # ---- receiver side -----------------------------------------------------
    if receiver_diff > 0:
        details = {"expected": receiver_expected, "actual": new_dest,
                   "shortfall": receiver_diff, "settlement_status": settlement}
        partial = receiver_diff < amount - tol
        if settlement == "PENDING":
            hits.append(RuleHit(
                "SETTLEMENT_PENDING", "REVIEW", "RECONCILIATION",
                f"Receiver not yet credited ({_money(receiver_diff)} outstanding) and "
                "settlement is reported as pending. Re-check after the settlement "
                "window; escalate if still missing.",
                details,
            ))
        elif old_dest <= tol and new_dest <= tol:
            hits.append(RuleHit(
                "RECEIVER_ZERO_NOT_CREDITED", "REVIEW", "FRAUD_RISK",
                f"Receiver balance stayed 0 → 0 although {_money(amount)} was sent. "
                "In PaySim this pattern appears in 99.3% of fraudulent TRANSFERs.",
                details,
            ))
        else:
            hits.append(RuleHit(
                "RECEIVER_PARTIALLY_CREDITED" if partial else "RECEIVER_NOT_CREDITED",
                "REVIEW", "RECONCILIATION",
                f"Receiver balance is {_money(receiver_diff)} lower than expected "
                f"(expected {_money(receiver_expected)}, recorded {_money(new_dest)}).",
                details,
            ))
    elif receiver_diff < 0:
        hits.append(RuleHit(
            "RECEIVER_EXTRA_CREDIT", "APPROVE", "RECONCILIATION",
            f"Receiver balance rose {_money(-receiver_diff)} more than this amount, "
            "which is plausible if other credits arrived in the same period.",
            {"expected": receiver_expected, "actual": new_dest, "difference": receiver_diff},
            condition="Confirm the additional credit belongs to other transactions.",
        ))

    blocking = [h for h in hits if h.category != "FRAUD_RISK" and h.decision != "APPROVE"]
    explained = [h for h in hits if h.decision == "APPROVE" and h.condition]
    if any(h.code == "SETTLEMENT_PENDING" for h in hits):
        status = "PENDING"
    elif blocking or any(h.code == "RECEIVER_ZERO_NOT_CREDITED" for h in hits):
        status = "FAILED"
    elif explained:
        status = "EXPLAINED"
    else:
        status = "PASSED"
    return ConsistencyReport(
        status, sender_expected, new_org, sender_diff,
        receiver_expected, new_dest, receiver_diff, hits,
    )


def ml_band(score: float, thresholds: Thresholds) -> str:
    if score >= thresholds.hold:
        return "HOLD"
    if score >= thresholds.verify:
        return "VERIFY"
    return "APPROVE"


ACTIONS = {
    "APPROVE": "Process normally.",
    "VERIFY": "Ask the customer for step-up verification (OTP / biometric) before "
              "releasing this payment. The wallet stays usable.",
    "REVIEW": "Queue for investigation. Hold only this payment's settlement; the "
              "wallet stays usable. No customer accusation.",
    "HOLD": "Temporarily hold this transaction only, notify the customer with the "
            "reason, request verification and human review. Do not freeze the wallet.",
}
CATEGORY_ACTIONS = {
    "RECONCILIATION": "Verify transaction settlement with the receiving ledger.",
    "PROCESSING_ERROR": "Reconcile the ledger entries with the payment processor.",
    "DATA_QUALITY": "Obtain the missing balance information before final settlement.",
    "FRAUD_RISK": "Check for account takeover or mule-account activity.",
}


def decide(ml_score: float, thresholds: Thresholds,
           report: ConsistencyReport) -> dict[str, Any]:
    band = ml_band(ml_score, thresholds)
    final = band
    for hit in report.hits:
        if SEVERITY[hit.decision] > SEVERITY[final]:
            final = hit.decision
    conditions = [h.condition for h in report.hits if h.condition]

    reasons: list[str] = []
    if band != "APPROVE":
        limit = thresholds.hold if band == "HOLD" else thresholds.verify
        reasons.append(
            f"ML risk score {ml_score:.4%} is at or above the {band} threshold "
            f"({limit:.4%})."
        )
    for hit in report.hits:
        if hit.decision != "APPROVE" and SEVERITY[hit.decision] >= SEVERITY[band]:
            reasons.append(f"{hit.code}: {hit.message}")
    if not reasons:
        reasons.append(
            f"ML risk score {ml_score:.4%} is below the VERIFY threshold "
            f"({thresholds.verify:.4%}) and no rule requires escalation."
        )

    driving = [h for h in report.hits if h.decision == final]
    action = ACTIONS[final]
    if final in ("REVIEW", "HOLD") and driving:
        action = f"{action} {CATEGORY_ACTIONS[driving[0].category]}"
    elif final == "APPROVE" and conditions:
        action = "Approve on condition: " + " ".join(conditions)

    return {
        "decision": final,
        "ml_decision": band,
        "decided_by": (
            "ml_and_rules" if final == "APPROVE"
            else "ml_model" if band == final
            else "rules"
        ),
        "conditional": final == "APPROVE" and bool(conditions),
        "conditions": conditions,
        "reasons": reasons,
        "recommended_action": action,
    }
