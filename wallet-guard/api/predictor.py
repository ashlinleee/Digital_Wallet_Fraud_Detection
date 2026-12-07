from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import joblib
import pandas as pd

if TYPE_CHECKING:
    from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

FEATURE_NAMES = [
    "isTransfer",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "expectedOrigBalance",
    "origBalanceError",
    "absOrigBalanceError",
    "origBalanceErrorRatio",
    "expectedDestBalance",
    "destBalanceError",
    "absDestBalanceError",
    "destBalanceErrorRatio",
    "hour",
    "origZeroBoth",
    "destZeroBoth",
]


def engineer_features(records: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    """Return model-ordered numeric features from raw PaySim transaction fields."""
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame([records])
    required = {
        "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing transaction fields: {', '.join(sorted(missing))}")

    numeric = {
        column: pd.to_numeric(frame[column], errors="raise").astype("float64")
        for column in (
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        )
    }
    amount = numeric["amount"]
    oldbalance_org = numeric["oldbalanceOrg"]
    newbalance_orig = numeric["newbalanceOrig"]
    oldbalance_dest = numeric["oldbalanceDest"]
    newbalance_dest = numeric["newbalanceDest"]
    step = (
        pd.to_numeric(frame["step"], errors="raise").astype("float64")
        if "step" in frame
        else pd.Series(1.0, index=frame.index)
    )
    expected_orig = oldbalance_org - amount
    orig_error = expected_orig - newbalance_orig
    expected_dest = oldbalance_dest + amount
    dest_error = expected_dest - newbalance_dest

    features = pd.DataFrame(index=frame.index)
    features["isTransfer"] = (frame["type"] == "TRANSFER").astype("int8")
    for column, values in numeric.items():
        features[column] = values
    features["expectedOrigBalance"] = expected_orig
    features["origBalanceError"] = orig_error
    features["absOrigBalanceError"] = orig_error.abs()
    features["origBalanceErrorRatio"] = orig_error.abs() / pd.concat(
        [oldbalance_org, amount], axis=1
    ).max(axis=1).clip(lower=1)
    features["expectedDestBalance"] = expected_dest
    features["destBalanceError"] = dest_error
    features["absDestBalanceError"] = dest_error.abs()
    features["destBalanceErrorRatio"] = dest_error.abs() / pd.concat(
        [oldbalance_dest, amount], axis=1
    ).max(axis=1).clip(lower=1)
    features["hour"] = step % 24
    features["origZeroBoth"] = (
        (oldbalance_org == 0)
        & (newbalance_orig == 0)
        & (amount > 0)
    ).astype("int8")
    features["destZeroBoth"] = (
        (oldbalance_dest == 0)
        & (newbalance_dest == 0)
        & (amount > 0)
    ).astype("int8")
    return features[FEATURE_NAMES].astype("float64")


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[XGBClassifier, Any, dict[str, float]]:
    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(MODEL_DIR / "xgboost_model.json")
    preprocessor = joblib.load(MODEL_DIR / "preprocessing.joblib")
    import json

    with (MODEL_DIR / "threshold.json").open() as stream:
        threshold = json.load(stream)
    with (MODEL_DIR / "feature_names.json").open() as stream:
        saved_features = json.load(stream)
    if saved_features != FEATURE_NAMES:
        raise ValueError("Saved model feature names do not match API feature engineering.")
    return model, preprocessor, threshold


def predict_transaction(record: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    model, preprocessor, _ = load_artifacts()
    features = engineer_features(record)
    transformed = preprocessor.transform(features)
    probability = float(model.predict_proba(transformed)[0, 1])
    return probability, features.iloc[0].to_dict()
