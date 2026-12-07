import numpy as np
import pandas as pd
import pytest

from api.features import (
    PRE_FEATURES,
    RATIO_CAP,
    build_matrix,
    compute_all_features,
)

TX = {"type": "TRANSFER", "step": 100, "amount": 500.0, "oldbalanceOrg": 1000.0,
      "newbalanceOrig": 450.0, "oldbalanceDest": 200.0, "newbalanceDest": 680.0}


def test_balance_error_formulas():
    f = compute_all_features(TX)
    assert f["origBalanceError"][0] == pytest.approx(1000 - 500 - 450)  # 50
    assert f["destBalanceError"][0] == pytest.approx(200 + 500 - 680)  # 20
    assert f["absOrigBalanceError"][0] == pytest.approx(50)
    assert f["origBalanceErrorRatio"][0] == pytest.approx(50 / 1000)
    assert f["destBalanceErrorRatio"][0] == pytest.approx(20 / 500)
    assert f["amountToSenderBalance"][0] == pytest.approx(0.5)
    assert f["senderBalanceChange"][0] == pytest.approx(550)
    assert f["receiverBalanceChange"][0] == pytest.approx(480)
    assert f["origDiscrepancy"][0] == 1 and f["destDiscrepancy"][0] == 1
    assert f["isTransfer"][0] == 1


def test_hour_of_day_from_step():
    assert compute_all_features({**TX, "step": 100})["hour"][0] == 4
    assert compute_all_features({**TX, "step": 24})["hour"][0] == 0
    assert compute_all_features({**TX, "step": 743})["hour"][0] == 23


def test_division_by_zero_is_finite_and_capped():
    f = compute_all_features({**TX, "oldbalanceOrg": 0.0, "newbalanceOrig": 0.0,
                              "oldbalanceDest": 0.0, "newbalanceDest": 0.0})
    for values in f.values():
        assert np.isfinite(values).all()
    assert f["amountToSenderBalance"][0] == RATIO_CAP
    assert f["origZeroBoth"][0] == 1 and f["destZeroBoth"][0] == 1
    assert f["insufficientBalance"][0] == 1


def test_drain_and_zero_indicators():
    f = compute_all_features({"type": "TRANSFER", "step": 1, "amount": 50000,
                              "oldbalanceOrg": 50000, "newbalanceOrig": 0,
                              "oldbalanceDest": 0, "newbalanceDest": 0})
    assert f["senderDrained"][0] == 1
    assert f["fullBalanceAttempt"][0] == 1
    assert f["destZeroBoth"][0] == 1
    assert f["origBalanceError"][0] == 0
    assert f["destBalanceError"][0] == 50000


def test_float_noise_is_not_a_discrepancy():
    f = compute_all_features({"type": "CASH_OUT", "step": 1, "amount": 0.1,
                              "oldbalanceOrg": 0.3, "newbalanceOrig": 0.2,
                              "oldbalanceDest": 0.1, "newbalanceDest": 0.2})
    assert f["origBalanceError"][0] == 0.0
    assert f["destBalanceError"][0] == 0.0
    assert f["origDiscrepancy"][0] == 0


def test_nan_and_infinity_are_rejected():
    with pytest.raises(ValueError):
        compute_all_features({**TX, "amount": float("nan")})
    with pytest.raises(ValueError):
        compute_all_features({**TX, "newbalanceDest": float("inf")})


def test_pre_transaction_features_do_not_need_after_balances():
    pre_only = {k: v for k, v in TX.items() if not k.startswith("newbalance")}
    matrix = build_matrix(pre_only, PRE_FEATURES)
    assert matrix.shape == (1, len(PRE_FEATURES))
    with pytest.raises(ValueError):
        build_matrix(pre_only, ["origBalanceError"])


def test_batch_and_single_request_features_are_identical():
    """Training (DataFrame batch) and serving (one dict) use the same code path."""
    rows = pd.DataFrame([TX, {**TX, "type": "CASH_OUT", "amount": 123.45, "step": 7}])
    batch = build_matrix(rows, PRE_FEATURES + ["origBalanceError", "destBalanceError"])
    for i, record in enumerate(rows.to_dict("records")):
        single = build_matrix(record, PRE_FEATURES + ["origBalanceError", "destBalanceError"])
        np.testing.assert_array_equal(batch[i], single[0])
