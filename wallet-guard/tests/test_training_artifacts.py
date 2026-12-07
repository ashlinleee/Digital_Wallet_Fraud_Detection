"""Checks on exported training artifacts: leakage guards and consistency."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from api.features import FEATURE_AVAILABILITY, PRE_FEATURES, build_matrix

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "reports" / "model_metrics.json").read_text())


def test_chronological_splits_are_disjoint_and_ordered():
    s = METRICS["splits"]
    assert s["train"]["steps"][1] < s["validation"]["steps"][0]
    assert s["validation"]["steps"][1] < s["test"]["steps"][0]
    assert s["test"]["frauds"] > 1000 and s["validation"]["frauds"] > 500


def test_all_variants_evaluated_on_the_same_test_set():
    for mode in METRICS["modes"].values():
        totals = {v["test_at_0_5"]["tp"] + v["test_at_0_5"]["fp"] + v["test_at_0_5"]["fn"]
                  + v["test_at_0_5"]["tn"] for v in mode["variants"]}
        assert totals == {METRICS["splits"]["test"]["rows"]}


def test_resampling_only_changes_training_rows():
    for mode in METRICS["modes"].values():
        for v in mode["variants"]:
            grew = v["rows_after_resampling"] > v["rows_before_resampling"]
            assert grew == (v["sampling"] in ("smote", "smotenc"))
            assert v["rows_before_resampling"] == METRICS["splits"]["train_used"]["rows"]


def test_scale_pos_weight_uses_training_counts():
    t = METRICS["splits"]["train_used"]
    expected = (t["rows"] - t["frauds"]) / t["frauds"]
    assert METRICS["scale_pos_weight_train"] == pytest.approx(expected)


def test_pre_transaction_model_uses_only_pre_transaction_features():
    meta = json.loads((ROOT / "models/pre_transaction/metadata.json").read_text())
    assert meta["feature_names"] == PRE_FEATURES
    assert all(FEATURE_AVAILABILITY[f] == "pre" for f in meta["feature_names"])


def test_no_label_or_rule_flag_features():
    for mode in ("post_transaction", "pre_transaction"):
        names = json.loads((ROOT / f"models/{mode}/metadata.json").read_text())["feature_names"]
        assert not {"isFraud", "isFlaggedFraud", "nameOrig", "nameDest", "step"} & set(names)


def test_thresholds_are_ordered_and_from_validation():
    for mode, r in METRICS["modes"].items():
        meta = json.loads((ROOT / f"models/{mode}/metadata.json").read_text())
        assert 0 < meta["thresholds"]["verify"] <= meta["thresholds"]["hold"] <= 1
        assert "validation" in r["thresholds"]["verify_rule"]


def test_metrics_include_required_measures():
    keys = {"average_precision", "pr_auc_trapezoid", "roc_auc", "precision", "recall", "f1",
            "accuracy", "fpr", "fnr", "tp", "fp", "fn", "tn"}
    for mode in METRICS["modes"].values():
        for v in mode["variants"]:
            assert keys <= set(v["test_at_0_5"])
            assert v["train_seconds"] > 0 and v["single_row_inference_ms"] > 0


def test_examples_have_ground_truth_and_no_scores():
    examples = json.loads((ROOT / "public" / "examples.json").read_text())
    assert {e["label"] for e in examples} == {"genuine", "fraud"}
    assert all("score" not in json.dumps(e) for e in examples)


@pytest.mark.skipif(not (ROOT / "data/processed/filtered.parquet").exists(),
                    reason="processed dataset not available")
def test_training_rows_score_identically_through_api_path():
    from api.model import load_models
    data = pd.read_parquet(ROOT / "data/processed/filtered.parquet").sample(200, random_state=0)
    data["type"] = data["type"].astype(str)
    bundle = load_models()["post_transaction"]
    batch = bundle.booster.predict(xgb.DMatrix(build_matrix(data, bundle.feature_names),
                                               feature_names=bundle.feature_names))
    single = [bundle.score(r).raw_score for r in data.to_dict("records")]
    np.testing.assert_allclose(batch, single, rtol=0, atol=1e-7)
