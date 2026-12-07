# Customer-Protection Policy for Flagged Transactions (FDS-CO5)

WalletGuard is a study project trained on **synthetic PaySim data**. It is not connected to any bank or payment system. Holds, notifications, verification and appeals in the dashboard are browser-only simulations.

## 1. Why protection matters

**False positives harm genuine people.** For many mobile-money users the wallet *is* their bank account. A wrongful block can stop rent, salary withdrawal, school fees or a medical payment, trigger late fees, and push users towards riskier informal channels. Errors also fall unevenly: people with irregular income or unusual but honest habits are flagged more often, so a model can discriminate without anyone intending it.

**False negatives harm people too.** A missed fraud can empty an account within minutes, and recovering the money is slow and uncertain. The policy therefore balances both errors explicitly (Section 3) instead of maximising one metric.

**Emergency payments.** A hold must never stand between a customer and an urgent payment without a fast route out. Step-up verification releases VERIFY-level payments in about two minutes, and appeals marked as emergencies go to the front of the review queue.

**Privacy.** The API logs only a request ID, the decision and rule codes, never amounts or balances. Explanations shown to customers use the transaction's own facts (for example "the receiver balance did not increase"), not inferred personal attributes. No demographic, location or device features are used.

## 2. Principles

1. **Proportional, never total.** A model or rule can affect **one transaction only**. Restricting a whole wallet requires a documented human decision, and permanent closure is never automated.
2. **Separate the score from the decision.** The ML risk score is one input. Financial-consistency rules are another. The final decision is the more severe of the two and lists every reason.
3. **Distinguish fraud from operations.** A receiver that was not credited may be a settlement delay, a ledger error or fraud. Reconciliation issues go to REVIEW with the category `RECONCILIATION` or `PROCESSING_ERROR`, not to an accusation.
4. **Explained and reversible.** Customers are told what happened and how to resolve it, and genuine owners can release VERIFY-level holds themselves.
5. **Time-boxed.** Every hold ends in a human decision within a fixed SLA.

## 3. Decision bands

| Decision | Trigger | Effect on the customer |
|---|---|---|
| APPROVE | ML score below VERIFY threshold and no unresolved rule | Processed normally |
| APPROVE (conditional) | An explained discrepancy, for example an untracked sender balance or a possible fee | Processed, with a back-office check attached |
| VERIFY | ML score ≥ VERIFY threshold, or a full-balance transfer | Step-up OTP or biometric check. The wallet stays usable. |
| REVIEW | Unresolved financial inconsistency (receiver not credited, ledger mismatch, missing balances) | This payment's settlement waits for an analyst. The wallet stays usable. |
| HOLD | ML score ≥ HOLD threshold | This transaction is paused, the customer is notified, and verification plus human review follow. The wallet is **not** frozen. |
| INVALID | Malformed input | Rejected before scoring, with field-level messages |

The thresholds are chosen on **validation** data with an explicit cost model: a missed fraud costs 25, an unnecessary HOLD costs 1, and an unnecessary VERIFY costs 0.2. They live in `models/<mode>/metadata.json` and can be overridden with environment variables (`WG_POST_TRANSACTION_VERIFY_THRESHOLD` and similar). They are study values and would need re-validation on real outcomes before any production use.

## 4. Flow (implemented as a simulation in the dashboard)

1. **Flag.** A transaction is scored VERIFY, REVIEW or HOLD, or conditionally approved. A case is opened.
2. **Hold this payment only.** The wallet stays usable.
3. **Notify.** A plain-language reason is sent, for example "We paused this payment. Reason: the receiver balance is 20,000.00 lower than expected."
4. **Verify identity.** An OTP or biometric step-up (simulated; the code is shown on screen).
5. **Confirm or dispute.** "It was me" from a verified customer releases VERIFY-level cases automatically. REVIEW and HOLD cases always go to an analyst. "Not me" escalates to the fraud team.
6. **Human review.** The analyst sees the ML score, the top feature contributions, the triggered rules, the customer's actions and any appeal.
7. **Resolve.** Release, reject or escalate. A written resolution is required.
8. **Audit trail.** Every step is recorded with time, actor and event.

### Appeals

Customers can appeal any case. The form takes the transaction ID, a reason (with "Emergency payment" given priority) and additional information. Each appeal has a status (`SUBMITTED` → `UPHELD`, `DENIED` or `ESCALATED`), a reviewer decision and a resolution explanation.

Proposed service levels:

- urgent review within 30 minutes;
- formal appeal resolution within 24 hours;
- for wrongful holds: the hold is reversed, fees are refunded, compensation is paid according to policy, and the case is logged as a model or rule error.

## 5. Governance

- Each decision is recorded with its request ID, model version, rule codes and reviewer outcome.
- A monthly report covers average precision, recall, false-positive rate, the REVIEW rate caused by reconciliation rules, appeal volume and overturn rate, broken down by customer segment where lawful.
- If any segment is over-flagged, the thresholds are re-tuned. Appeal outcomes become labelled data for retraining.
- PaySim has known simulator artifacts. For example, most genuine rows show `amount > oldbalanceOrg`, and fraud almost always moves exactly the full balance. The deployed metrics are therefore **not** an estimate of real-world performance.
