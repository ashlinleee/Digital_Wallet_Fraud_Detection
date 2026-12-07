import pytest

from api.config import Thresholds
from api.rules import check_consistency, decide, ml_band

TH = Thresholds(verify=0.25, hold=0.5)
NORMAL = {"type": "CASH_OUT", "step": 100, "amount": 2000, "oldbalanceOrg": 20000,
          "newbalanceOrig": 18000, "oldbalanceDest": 5000, "newbalanceDest": 7000}
NEVER_ARRIVES = {"type": "TRANSFER", "step": 100, "amount": 20000, "oldbalanceOrg": 30000,
                 "newbalanceOrig": 10000, "oldbalanceDest": 5000, "newbalanceDest": 5000}
DRAIN = {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
         "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}
FULL_BALANCE_OK = {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
                   "newbalanceOrig": 0, "oldbalanceDest": 10000, "newbalanceDest": 60000}


def codes(report):
    return [h.code for h in report.hits]


def test_normal_transaction_passes_and_can_be_approved():
    report = check_consistency(NORMAL, "post_transaction")
    assert report.status == "PASSED" and report.hits == []
    result = decide(0.001, TH, report)
    assert result["decision"] == "APPROVE" and not result["conditional"]


def test_missing_receiver_credit_is_never_unconditionally_approved():
    report = check_consistency(NEVER_ARRIVES, "post_transaction")
    assert report.status == "FAILED"
    assert "RECEIVER_NOT_CREDITED" in codes(report)
    assert report.receiver_expected == 25000 and report.receiver_difference == 20000
    for ml_score in (0.0, 0.00141, 0.2499):
        result = decide(ml_score, TH, report)
        assert result["ml_decision"] == "APPROVE"
        assert result["decision"] == "REVIEW"
        assert result["decided_by"] == "rules"
        assert "settlement" in result["recommended_action"].lower()


def test_account_drain_flags_fraud_pattern():
    report = check_consistency(DRAIN, "post_transaction")
    assert set(codes(report)) == {"FULL_BALANCE_TRANSFER", "RECEIVER_ZERO_NOT_CREDITED"}
    assert decide(0.01, TH, report)["decision"] == "REVIEW"
    assert decide(0.9, TH, report)["decision"] == "HOLD"


def test_legitimate_full_balance_transfer_only_requests_verification():
    report = check_consistency(FULL_BALANCE_OK, "post_transaction")
    assert report.status == "PASSED"
    assert codes(report) == ["FULL_BALANCE_TRANSFER"]
    assert decide(0.0, TH, report)["decision"] == "VERIFY"


def test_pending_settlement_is_reconciliation_not_fraud():
    report = check_consistency({**NEVER_ARRIVES, "settlement_status": "PENDING"}, "post_transaction")
    assert report.status == "PENDING"
    hit = report.hits[0]
    assert hit.code == "SETTLEMENT_PENDING" and hit.category == "RECONCILIATION"
    assert decide(0.0, TH, report)["decision"] == "REVIEW"


def test_missing_after_balances_are_unverifiable():
    tx = {k: v for k, v in NORMAL.items() if k != "newbalanceDest"}
    report = check_consistency(tx, "post_transaction")
    assert report.status == "UNVERIFIABLE"
    assert codes(report) == ["BALANCES_UNAVAILABLE"]


def test_small_extra_debit_is_conditional_fee_not_approval():
    tx = {**NORMAL, "newbalanceOrig": 17990}  # 10 extra debited on 2000
    report = check_consistency(tx, "post_transaction")
    assert codes(report) == ["POSSIBLE_FEE"]
    result = decide(0.0, TH, report)
    assert result["decision"] == "APPROVE" and result["conditional"]
    assert report.status == "EXPLAINED"


def test_large_extra_debit_is_processing_error():
    tx = {**NORMAL, "newbalanceOrig": 10000}
    report = check_consistency(tx, "post_transaction")
    assert codes(report) == ["SENDER_OVER_DEBITED"]
    assert report.hits[0].category == "PROCESSING_ERROR"
    assert decide(0.0, TH, report)["decision"] == "REVIEW"


def test_untracked_sender_balance_is_conditional():
    tx = {**NORMAL, "oldbalanceOrg": 0, "newbalanceOrig": 0}
    report = check_consistency(tx, "post_transaction")
    assert codes(report) == ["SENDER_BALANCE_NOT_TRACKED"]
    assert decide(0.0, TH, report)["conditional"]


def test_zero_balances_everywhere():
    tx = {"type": "CASH_OUT", "step": 5, "amount": 100, "oldbalanceOrg": 0,
          "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0}
    report = check_consistency(tx, "post_transaction")
    assert "RECEIVER_ZERO_NOT_CREDITED" in codes(report)
    assert decide(0.0, TH, report)["decision"] == "REVIEW"


def test_pre_transaction_mode_skips_settlement_checks():
    report = check_consistency(NEVER_ARRIVES, "pre_transaction")
    assert report.status == "NOT_APPLICABLE" and report.hits == []
    over = check_consistency({**NORMAL, "amount": 30000}, "pre_transaction")
    assert codes(over) == ["AMOUNT_EXCEEDS_BALANCE"]


@pytest.mark.parametrize("score,band", [
    (0.0, "APPROVE"), (0.2499999, "APPROVE"), (0.25, "VERIFY"),
    (0.4999999, "VERIFY"), (0.5, "HOLD"), (1.0, "HOLD"),
])
def test_threshold_boundaries(score, band):
    assert ml_band(score, TH) == band


def test_rules_never_lower_the_ml_decision():
    report = check_consistency(FULL_BALANCE_OK, "post_transaction")  # VERIFY rule
    result = decide(0.9, TH, report)
    assert result["decision"] == "HOLD" and result["decided_by"] == "ml_model"


def test_explanations_do_not_blame_the_ml_model_for_rule_decisions():
    report = check_consistency(NEVER_ARRIVES, "post_transaction")
    result = decide(0.00141, TH, report)
    assert result["ml_decision"] == "APPROVE"
    assert all("ML risk score" not in r for r in result["reasons"])
    assert any("20,000.00 lower than expected" in r for r in result["reasons"])
