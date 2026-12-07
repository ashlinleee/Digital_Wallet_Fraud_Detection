# Customer-Protection Policy for Flagged Transactions (FDS-CO5)

## The harm of a false positive
Freezing a genuine user's wallet is not a neutral "safe" outcome. For many mobile-money users the wallet *is* their bank: a freeze can block rent, salary withdrawal, school fees or medical payments, cause penalty fees, and push people to riskier informal channels. Wrong flags also fall unevenly — users with irregular income or unusual (but honest) patterns get flagged more — so a model can quietly discriminate. Trust lost from one wrongful freeze often means a churned customer.

## Principles
1. **Proportional, never total.** The model can only pause *the single scored transaction*. It can never freeze the wallet. A full account restriction requires a human analyst's decision.
2. **Reversible by the user.** Every pause can be released by the genuine owner through step-up verification.
3. **Explained.** The customer is told what happened and why, in plain language.
4. **Time-boxed.** Pauses expire into a human decision within a fixed SLA.

## Decision bands
| Score | Action |
|---|---|
| < 0.50 | Approve |
| 0.50 – selected validation hold threshold | Allow with short delay, queue for human review, notify customer |
| ≥ selected validation hold threshold | Hold this transaction only; step-up verification (OTP / biometric) + analyst review |

The validation threshold is stored in `models/threshold.json`; the example bands above must not be interpreted as a universal risk policy. Thresholds require ongoing validation with real operational outcomes before production use.

## The harm of a false negative

A false negative is a fraudulent transaction that the model allows. It can cause direct loss of customer funds, enable rapid account draining, create recovery and investigation costs, and reduce trust in the wallet provider. The operating point must balance this risk against false positives: maximizing recall without considering precision can subject many genuine customers to delays or verification.

## Human review

Reviewers should consider transaction amount and type, balance changes, recent transaction history, customer confirmation, supporting evidence, and the model score together. They must record the decision and reason, avoid relying on the score alone, and escalate consequential or disputed restrictions to a senior reviewer.

Customers must be told what transaction is delayed, how to verify it, and how to appeal. A successful step-up check should promptly release a legitimate payment. Provide an in-app appeal and support channel, a case identifier, and an explanation of the resolution. Proposed urgent-review target: within 30 minutes; formal appeal resolution: within 24 hours, subject to the provider's operational commitments.

## Appeal flow
1. **Instant notice** (push + SMS): "We paused your ₹X transfer to protect your account. Was this you?" with *Yes, it was me* / *No, block it*.
2. **Step-up verification**: passing OTP/biometric releases the payment automatically (target < 2 min).
3. **Human review**: if not verified, an analyst reviews within **30 min** using the score, reason codes (e.g. "sender balance drained to zero", "receiver balance did not change") and history.
4. **Formal appeal**: in-app form + helpline, resolution within **24 h**, a named case ID, escalation to a senior reviewer.
5. **Remedy**: wrongful holds are reversed, fees refunded, compensation per policy, and the case is logged.
6. **Learning loop**: appeal outcomes become labelled data; monthly audit of false-positive rate by user segment; threshold re-tuned if any segment is over-flagged.

## Governance
- Model decisions logged with features and score (for audit, 1 year).
- Monthly report: PR-AUC, recall, FPR, appeals, overturn rate.
- No automated permanent account closure — ever.
