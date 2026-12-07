"""Model loading, calibrated scoring and per-prediction explanations."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import xgboost as xgb

from api.config import MODEL_DIR, MODES, Thresholds, thresholds_for
from api.features import FEATURE_AVAILABILITY, build_matrix


def apply_calibration(raw: np.ndarray, calibration: dict) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    method = calibration.get("method", "none")
    if method == "isotonic":
        return np.interp(raw, calibration["x"], calibration["y"])
    if method == "sigmoid":
        clipped = np.clip(raw, 1e-12, 1 - 1e-12)
        logit = np.log(clipped / (1 - clipped))
        return 1.0 / (1.0 + np.exp(-(calibration["a"] * logit + calibration["b"])))
    return raw


@dataclass
class Score:
    raw_score: float
    risk_score: float
    features: dict[str, float]
    contributions: list[dict[str, Any]]
    inference_ms: float


class ModelBundle:
    def __init__(self, directory: Path):
        self.directory = directory
        self.metadata = json.loads((directory / "metadata.json").read_text())
        self.mode = self.metadata["mode"]
        self.version = self.metadata["version"]
        self.feature_names: list[str] = self.metadata["feature_names"]
        self.calibration: dict = self.metadata["calibration"]
        self.booster = xgb.Booster()
        self.booster.load_model(str(directory / "model.json"))
        self.booster.set_param({"nthread": 1})
        if self.booster.num_features() != len(self.feature_names):
            raise ValueError(f"{self.mode}: model/feature-list size mismatch")
        self.thresholds: Thresholds = thresholds_for(self.mode, self.metadata)

    def score(self, record: Mapping[str, Any], top_k: int = 6) -> Score:
        started = time.perf_counter()
        matrix = build_matrix(record, self.feature_names)
        dmatrix = xgb.DMatrix(matrix, feature_names=self.feature_names)
        raw = float(self.booster.predict(dmatrix)[0])
        risk = float(apply_calibration(np.array([raw]), self.calibration)[0])
        inference_ms = (time.perf_counter() - started) * 1000
        contribs = self.booster.predict(dmatrix, pred_contribs=True)[0]
        ranked = sorted(
            zip(self.feature_names, matrix[0], contribs[:-1]),
            key=lambda item: -abs(item[2]),
        )
        contributions = [
            {
                "feature": name,
                "value": float(value),
                "contribution_log_odds": float(c),
                "direction": "increases risk" if c > 0 else "decreases risk",
                "available": FEATURE_AVAILABILITY.get(name, "post"),
            }
            for name, value, c in ranked[:top_k]
            if abs(c) > 1e-6
        ]
        features = {n: float(v) for n, v in zip(self.feature_names, matrix[0])}
        return Score(raw, risk, features, contributions, inference_ms)

    def info(self) -> dict[str, Any]:
        meta = self.metadata
        return {
            "mode": self.mode,
            "version": self.version,
            "variant": meta.get("variant"),
            "trained_at": meta.get("trained_at"),
            "feature_names": self.feature_names,
            "calibration": self.calibration.get("method"),
            "thresholds": {"verify": self.thresholds.verify, "hold": self.thresholds.hold,
                           "source": self.thresholds.source},
            "test_metrics": meta.get("test_metrics"),
            "split": meta.get("split"),
        }


@lru_cache(maxsize=1)
def load_models(model_dir: str = str(MODEL_DIR)) -> dict[str, ModelBundle]:
    """Load every mode once per process (cached)."""
    return {mode: ModelBundle(Path(model_dir) / mode) for mode in MODES}
