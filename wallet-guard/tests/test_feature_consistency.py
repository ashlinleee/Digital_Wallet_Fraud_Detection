import json
from pathlib import Path

import numpy as np
import pandas as pd

from api.predictor import (
    FEATURE_NAMES,
    engineer_features,
    load_artifacts,
    predict_transaction,
)


def test_api_features_match_documented_balance_formulas():
    transaction = {
        "type": "TRANSFER",
        "amount": 500,
        "oldbalanceOrg": 1000,
        "newbalanceOrig": 450,
        "oldbalanceDest": 200,
        "newbalanceDest": 680,
        "step": 25,
    }
    features = engineer_features(transaction).iloc[0]
    assert list(engineer_features(transaction).columns) == FEATURE_NAMES
    assert features["expectedOrigBalance"] == 500
    assert features["origBalanceError"] == 50
    assert features["absOrigBalanceError"] == 50
    assert np.isclose(features["origBalanceErrorRatio"], 50 / 1000)
    assert features["expectedDestBalance"] == 700
    assert features["destBalanceError"] == 20
    assert features["absDestBalanceError"] == 20
    assert np.isclose(features["destBalanceErrorRatio"], 20 / 500)
    assert features["hour"] == 1


def test_api_score_matches_direct_model_and_preprocessing_score():
    transaction = {
        "type": "CASH_OUT",
        "amount": 800,
        "oldbalanceOrg": 1000,
        "newbalanceOrig": 200,
        "oldbalanceDest": 200,
        "newbalanceDest": 1000,
        "step": 25,
    }
    model, preprocessor, _ = load_artifacts()
    direct_features = engineer_features(transaction)
    direct_probability = float(
        model.predict_proba(preprocessor.transform(direct_features))[0, 1]
    )
    api_probability, _ = predict_transaction(transaction)
    assert np.isclose(api_probability, direct_probability, rtol=0, atol=1e-12)


def test_float32_dataset_features_match_api_request_features():
    dataset_row = pd.DataFrame(
        [
            {
                "type": "CASH_OUT",
                "amount": np.float32(226595.703125),
                "oldbalanceOrg": np.float32(0),
                "newbalanceOrig": np.float32(0),
                "oldbalanceDest": np.float32(471074.03125),
                "newbalanceDest": np.float32(697669.75),
                "step": np.int16(393),
            }
        ]
    )
    request = {
        key: (value.item() if hasattr(value, "item") else value)
        for key, value in dataset_row.iloc[0].to_dict().items()
    }
    dataset_features = engineer_features(dataset_row).iloc[0].to_numpy()
    request_features = engineer_features(request).iloc[0].to_numpy()
    np.testing.assert_array_equal(dataset_features, request_features)


def test_selected_validation_threshold_is_saved_with_validation_metrics():
    root = Path(__file__).resolve().parents[1]
    summary = json.loads(
        (root / "reports" / "threshold_validation_summary.json").read_text()
    )
    table = pd.read_csv(root / "reports" / "threshold_validation.csv")
    selected = table.loc[table["selected"]]
    assert len(selected) == 1
    assert np.isclose(
        selected.iloc[0]["threshold"], summary["selected_threshold"]
    )
    assert summary["validation_metrics"]["recall"] >= summary["recall_floor"]


def test_model_comparison_includes_roc_auc_and_curve_plot():
    root = Path(__file__).resolve().parents[1]
    comparison = pd.read_csv(root / "reports" / "model_comparison.csv")
    assert comparison["roc_auc"].between(0, 1).all()
    assert (root / "reports" / "plots" / "roc_curves.png").is_file()
