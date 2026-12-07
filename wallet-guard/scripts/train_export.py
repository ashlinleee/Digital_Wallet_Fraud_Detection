"""Train, compare, and export WalletGuard XGBoost models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
ENGINEERED_FEATURE_NAMES = [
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
RAW_FEATURE_NAMES = ENGINEERED_FEATURE_NAMES[:6]


def _metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _select_threshold(
    y_true: np.ndarray, probabilities: np.ndarray, recall_floor: float = 0.99
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    eligible = np.flatnonzero(recall[:-1] >= recall_floor)
    if eligible.size:
        return float(thresholds[eligible[-1]])
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.nanargmax(f1[:-1]))])


def _make_model(scale_pos_weight: float, seed: int = 42) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=min(4, os.cpu_count() or 1),
    )


def _feature_frame(frame: pd.DataFrame, engineered: bool) -> pd.DataFrame:
    if engineered:
        from api.predictor import engineer_features

        return engineer_features(frame)
    raw = pd.DataFrame(index=frame.index)
    raw["isTransfer"] = (frame["type"] == "TRANSFER").astype("int8")
    for column in RAW_FEATURE_NAMES[1:]:
        raw[column] = frame[column]
    return raw[RAW_FEATURE_NAMES]


def train_and_export(
    data_path: Path | None = None,
    majority_cap: int = 200_000,
) -> pd.DataFrame:
    data_path = data_path or ROOT / "data" / "processed" / "features.parquet"
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    cm_dir = reports_dir / "confusion_matrices"
    plots_dir = reports_dir / "plots"
    for directory in (models_dir, cm_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    data = pd.read_parquet(data_path)
    labels = data["isFraud"].astype("int8").to_numpy()
    indices = np.arange(len(data))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=42
    )
    train_idx, validation_idx = train_test_split(
        train_val_idx,
        test_size=0.1875,
        stratify=labels[train_val_idx],
        random_state=42,
    )

    training = data.iloc[train_idx]
    training_labels = labels[train_idx]
    negative = np.flatnonzero(training_labels == 0)
    positive = np.flatnonzero(training_labels == 1)
    rng = np.random.default_rng(42)
    if len(negative) > majority_cap:
        negative = rng.choice(negative, majority_cap, replace=False)
    selected = np.sort(np.concatenate([negative, positive]))
    training = training.iloc[selected]
    training_labels = training_labels[selected]

    validation = data.iloc[validation_idx]
    validation_labels = labels[validation_idx]
    test = data.iloc[test_idx]
    test_labels = labels[test_idx]

    x_train_raw = _feature_frame(training, engineered=False)
    x_train_eng = _feature_frame(training, engineered=True)
    x_val_raw = _feature_frame(validation, engineered=False)
    x_val_eng = _feature_frame(validation, engineered=True)
    x_test_raw = _feature_frame(test, engineered=False)
    x_test_eng = _feature_frame(test, engineered=True)

    models: dict[str, tuple[XGBClassifier, SimpleImputer, np.ndarray, np.ndarray]] = {}
    weight = float(np.sum(training_labels == 0) / np.sum(training_labels == 1))
    variants = [
        ("baseline_xgboost", x_train_raw, x_val_raw, x_test_raw, 1.0),
        ("raw_scale_pos_weight", x_train_raw, x_val_raw, x_test_raw, weight),
        ("engineered_scale_pos_weight", x_train_eng, x_val_eng, x_test_eng, weight),
    ]

    for name, x_train, x_val, x_test, class_weight in variants:
        imputer = SimpleImputer(strategy="median")
        train_values = imputer.fit_transform(x_train)
        validation_values = imputer.transform(x_val)
        test_values = imputer.transform(x_test)
        model = _make_model(class_weight).fit(train_values, training_labels)
        models[name] = (model, imputer, validation_values, test_values)

    smote_imputer = SimpleImputer(strategy="median")
    smote_train = smote_imputer.fit_transform(x_train_eng)
    smote_train, smote_labels = SMOTE(
        sampling_strategy="auto", random_state=42, k_neighbors=5
    ).fit_resample(smote_train, training_labels)
    smote_model = _make_model(1.0).fit(smote_train, smote_labels)
    models["engineered_smote"] = (
        smote_model,
        smote_imputer,
        smote_imputer.transform(x_val_eng),
        smote_imputer.transform(x_test_eng),
    )

    rows: list[dict[str, Any]] = []
    test_probabilities: dict[str, np.ndarray] = {}
    for name, (model, _, _, test_values) in models.items():
        test_prob = model.predict_proba(test_values)[:, 1]
        test_probabilities[name] = test_prob
        rows.append({"model": name, **_metrics(test_labels, test_prob, 0.5)})
        matrix = confusion_matrix(test_labels, test_prob >= 0.5, labels=[0, 1])
        pd.DataFrame(
            matrix,
            index=["actual_legitimate", "actual_fraud"],
            columns=["predicted_legitimate", "predicted_fraud"],
        ).to_csv(cm_dir / f"{name}.csv")

    final_name = "engineered_scale_pos_weight"
    final_model, final_imputer, validation_values, _ = models[final_name]
    validation_probabilities = final_model.predict_proba(validation_values)[:, 1]
    threshold = _select_threshold(validation_labels, validation_probabilities)
    _write_threshold_validation(
        validation_labels,
        validation_probabilities,
        threshold,
        reports_dir,
    )
    rows.append(
        {
            "model": f"{final_name}_validation_threshold",
            **_metrics(test_labels, test_probabilities[final_name], threshold),
        }
    )

    final_model.save_model(models_dir / "xgboost_model.json")
    joblib.dump(final_imputer, models_dir / "preprocessing.joblib")
    with (models_dir / "feature_names.json").open("w") as stream:
        json.dump(ENGINEERED_FEATURE_NAMES, stream, indent=2)
    with (models_dir / "threshold.json").open("w") as stream:
        json.dump(
            {
                "review": 0.5,
                "hold": max(0.5, threshold),
                "validation_threshold": threshold,
                "validation_recall_floor": 0.99,
                "threshold_selection": "highest validation threshold meeting the recall floor; F1 fallback",
                "model": final_name,
            },
            stream,
            indent=2,
        )

    results = pd.DataFrame(rows)
    results.to_csv(reports_dir / "model_comparison.csv", index=False)
    _write_plots(
        test_labels,
        test_probabilities,
        final_model,
        threshold,
        cm_dir,
        plots_dir,
    )
    _write_ui_metrics(
        data,
        training,
        training_labels,
        test_labels,
        test_probabilities,
        final_model,
        results,
        reports_dir,
    )

    print(f"Training rows used: {len(training):,}")
    print(f"Training fraud ratio: {training_labels.mean():.6%}")
    print(f"Training scale_pos_weight: {weight:.6f}")
    print(f"Validation threshold selected: {threshold:.6f}")
    print(f"Test rows retained at natural prevalence: {len(test):,}")
    print(results.to_string(index=False))
    return results


def _write_plots(
    y_test: np.ndarray,
    probabilities: dict[str, np.ndarray],
    final_model: XGBClassifier,
    threshold: float,
    cm_dir: Path,
    plots_dir: Path,
) -> None:
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        PrecisionRecallDisplay,
        RocCurveDisplay,
    )

    fig, axis = plt.subplots(figsize=(8, 6))
    for name, score in probabilities.items():
        PrecisionRecallDisplay.from_predictions(
            y_test, score, name=name, ax=axis, plot_chance_level=False
        )
    fig.tight_layout()
    fig.savefig(plots_dir / "precision_recall_curves.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 6))
    for name, score in probabilities.items():
        RocCurveDisplay.from_predictions(y_test, score, name=name, ax=axis)
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    for name, score in probabilities.items():
        matrix = confusion_matrix(y_test, score >= 0.5, labels=[0, 1])
        _save_confusion_matrix(matrix, cm_dir / f"{name}.png", name)
    final_name = "engineered_scale_pos_weight"
    selected_matrix = confusion_matrix(
        y_test, probabilities[final_name] >= threshold, labels=[0, 1]
    )
    pd.DataFrame(
        selected_matrix,
        index=["actual_legitimate", "actual_fraud"],
        columns=["predicted_legitimate", "predicted_fraud"],
    ).to_csv(cm_dir / f"{final_name}_validation_threshold.csv")
    _save_confusion_matrix(
        selected_matrix,
        cm_dir / f"{final_name}_validation_threshold.png",
        f"{final_name} at validation threshold {threshold:.6f}",
    )

    importance = pd.Series(
        final_model.feature_importances_, index=ENGINEERED_FEATURE_NAMES
    ).sort_values()
    fig, axis = plt.subplots(figsize=(9, 7))
    importance.plot.barh(ax=axis)
    axis.set_title("XGBoost feature importance")
    fig.tight_layout()
    fig.savefig(plots_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def _save_confusion_matrix(matrix: np.ndarray, path: Path, title: str) -> None:
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        matrix, display_labels=["Legitimate", "Fraud"]
    ).plot(ax=axis, values_format="d", colorbar=False)
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_threshold_validation(
    y_validation: np.ndarray,
    probabilities: np.ndarray,
    selected_threshold: float,
    reports_dir: Path,
    recall_floor: float = 0.99,
) -> None:
    precision, recall, thresholds = precision_recall_curve(
        y_validation, probabilities
    )
    if not len(thresholds):
        raise ValueError("Validation probabilities did not produce any thresholds.")
    sample_indexes = set(
        np.linspace(
            0, len(thresholds) - 1, min(1000, len(thresholds)), dtype=int
        ).tolist()
    )
    selected_index = int(np.argmin(np.abs(thresholds - selected_threshold)))
    sample_indexes.add(selected_index)
    indexes = np.array(sorted(sample_indexes))
    threshold_values = thresholds[indexes]
    f1 = (
        2 * precision[indexes] * recall[indexes]
        / np.maximum(precision[indexes] + recall[indexes], 1e-12)
    )
    negatives = np.sort(probabilities[y_validation == 0])
    false_positives = len(negatives) - np.searchsorted(
        negatives, threshold_values, side="left"
    )
    fpr = false_positives / max(len(negatives), 1)
    table = pd.DataFrame(
        {
            "threshold": threshold_values,
            "precision": precision[indexes],
            "recall": recall[indexes],
            "f1": f1,
            "fpr": fpr,
            "meets_recall_floor": recall[indexes] >= recall_floor,
            "selected": np.isclose(
                threshold_values, selected_threshold, rtol=0, atol=1e-12
            ),
        }
    )
    table.to_csv(reports_dir / "threshold_validation.csv", index=False)
    selected_metrics = _metrics(y_validation, probabilities, selected_threshold)
    (reports_dir / "threshold_validation_summary.json").write_text(
        json.dumps(
            {
                "selected_threshold": selected_threshold,
                "recall_floor": recall_floor,
                "meets_recall_floor": selected_metrics["recall"] >= recall_floor,
                "selection_method": "highest validation threshold meeting recall floor; F1 fallback",
                "validation_metrics": selected_metrics,
            },
            indent=2,
        )
    )


def _write_ui_metrics(
    data: pd.DataFrame,
    training: pd.DataFrame,
    training_labels: np.ndarray,
    y_test: np.ndarray,
    probabilities: dict[str, np.ndarray],
    final_model: XGBClassifier,
    results: pd.DataFrame,
    reports_dir: Path,
) -> None:
    precision, recall, thresholds = precision_recall_curve(
        y_test, probabilities["engineered_scale_pos_weight"]
    )
    sample_indexes = np.linspace(
        0, len(thresholds) - 1, min(60, len(thresholds)), dtype=int
    )
    fraud = data["isFraud"] == 1
    legitimate = ~fraud
    payload = {
        "rows": int(len(data)),
        "frauds": int(fraud.sum()),
        "spw": float(
            np.sum(training_labels == 0) / np.sum(training_labels == 1)
        ),
        "training_rows": int(len(training)),
        "results": [
            {
                key: (value.item() if isinstance(value, np.generic) else value)
                for key, value in row.items()
            }
            for row in results.to_dict(orient="records")
        ],
        "importance": {
            name: float(value)
            for name, value in zip(
                ENGINEERED_FEATURE_NAMES, final_model.feature_importances_
            )
        },
        "pr_curve": [
            {
                "p": float(precision[index]),
                "r": float(recall[index]),
                "t": float(thresholds[index]),
            }
            for index in sample_indexes
        ],
        "stats": {
            "fraud_errOrig_nonzero": float(
                (data.loc[fraud, "origBalanceError"].abs() > 0.01).mean()
            ),
            "legit_errOrig_nonzero": float(
                (data.loc[legitimate, "origBalanceError"].abs() > 0.01).mean()
            ),
            "fraud_destZero": float(data.loc[fraud, "destZeroBoth"].mean()),
            "legit_destZero": float(data.loc[legitimate, "destZeroBoth"].mean()),
        },
    }
    encoded = json.dumps(payload, indent=2)
    (reports_dir / "model_metrics.json").write_text(encoded)
    for destination in (ROOT / "public" / "metrics.json", ROOT / "api" / "metrics.json"):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(encoded)


if __name__ == "__main__":
    train_and_export()
