"""Train, compare, calibrate and export WalletGuard models (MLB-CO1, MLB-CO3).

Protocol (no test-set leakage):
  * Chronological split on PaySim ``step``: train 1–300, validation 301–400,
    test 401–743. Every model is evaluated on the same untouched test set.
  * Training majority class is randomly capped (all frauds kept) for speed;
    ``scale_pos_weight`` is computed on that actual training set.
  * SMOTE / SMOTENC are fitted on training rows only.
  * Feature selection, model selection, calibration and thresholds use the
    validation set only. The test set is touched once, for reporting.
  * ``isFraud`` is the label; ``isFlaggedFraud`` (a 16-row rule output) and
    account names are never used as features.

Two modes are exported:
  post_transaction – monitoring with before/after balances
  pre_transaction  – authorization with before-transaction information only

Usage: python scripts/train_export.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.config import RULES, Thresholds  # noqa: E402
from api.features import (  # noqa: E402
    LEGACY_V1_FEATURES,
    POST_CANDIDATE_FEATURES,
    POST_FEATURE_GROUPS,
    PRE_FEATURES,
    RAW_FEATURES,
    build_matrix,
    compute_all_features,
)
from api.model import apply_calibration  # noqa: E402
from api.rules import check_consistency, decide  # noqa: E402

DATA_PATH = ROOT / "data" / "processed" / "filtered.parquet"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PLOTS = REPORTS / "plots"
CM_DIR = REPORTS / "confusion_matrices"
PUBLIC = ROOT / "public"

SPLITS = {"train": (1, 300), "validation": (301, 400), "test": (401, 743)}
MAJORITY_CAP = 500_000
SEED = 42
VERSION = "2.0.0"
# Cost assumptions (relative units): a missed fraud costs 25× an unnecessary
# HOLD; an unnecessary step-up verification costs a fifth of a HOLD.
COST_FN = 25.0
COST_HOLD = 1.0
COST_VERIFY = 0.2
ABLATION_TOLERANCE = 0.0005
BINARY_FEATURES = {
    "isTransfer", "senderDrained", "origZeroBoth", "destZeroBoth",
    "insufficientBalance", "origDiscrepancy", "destDiscrepancy",
    "fullBalanceAttempt", "origZeroBalance", "destZeroBalance",
}
PARAMS = dict(
    n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.9,
    colsample_bytree=0.9, tree_method="hist", eval_metric="aucpr",
    random_state=SEED, n_jobs=os.cpu_count() or 4,
)


# ---------------------------------------------------------------- utilities
def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec, rec, _ = precision_recall_curve(y, p)
    return {
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y, p)),
        "pr_auc_trapezoid": float(auc(rec, prec)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def split_data(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    parts = {
        name: data[(data["step"] >= lo) & (data["step"] <= hi)].reset_index(drop=True)
        for name, (lo, hi) in SPLITS.items()
    }
    train = parts["train"]
    rng = np.random.default_rng(SEED)
    neg = np.flatnonzero(train["isFraud"].to_numpy() == 0)
    pos = np.flatnonzero(train["isFraud"].to_numpy() == 1)
    if len(neg) > MAJORITY_CAP:
        neg = rng.choice(neg, MAJORITY_CAP, replace=False)
    parts["train_used"] = train.iloc[np.sort(np.concatenate([neg, pos]))].reset_index(drop=True)
    return parts


def fit(x: np.ndarray, y: np.ndarray, names: list[str], sampling: str,
        weighted: bool) -> tuple[XGBClassifier, float, dict]:
    started = time.perf_counter()
    info: dict[str, Any] = {"rows_before_resampling": int(len(y))}
    if sampling == "smote":
        x, y = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(x, y)
    elif sampling == "smotenc":
        categorical = [i for i, n in enumerate(names) if n in BINARY_FEATURES]
        x, y = SMOTENC(categorical_features=categorical, random_state=SEED,
                       k_neighbors=5).fit_resample(x, y)
    info["rows_after_resampling"] = int(len(y))
    spw = float(np.sum(y == 0) / np.sum(y == 1)) if weighted else 1.0
    info["scale_pos_weight"] = spw
    model = XGBClassifier(scale_pos_weight=spw, **PARAMS).fit(x, y)
    return model, time.perf_counter() - started, info


def single_row_latency_ms(model: XGBClassifier, row: np.ndarray, repeats: int = 300) -> float:
    import xgboost as xgb
    booster = model.get_booster()
    booster.set_param({"nthread": 1})
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        booster.predict(xgb.DMatrix(row.reshape(1, -1)))
        times.append((time.perf_counter() - start) * 1000)
    booster.set_param({"nthread": PARAMS["n_jobs"]})
    return float(np.median(times))


def fit_calibration(scores: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Choose isotonic vs sigmoid by 5-fold CV Brier on validation, then refit."""
    scores = np.asarray(scores, dtype=np.float64)

    def fit_one(method: str, s: np.ndarray, t: np.ndarray) -> dict:
        if method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, t)
            return {"method": "isotonic", "x": iso.X_thresholds_.tolist(),
                    "y": iso.y_thresholds_.tolist()}
        clipped = np.clip(s, 1e-12, 1 - 1e-12)
        logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, t)
        return {"method": "sigmoid", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}

    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv = {"none": [], "isotonic": [], "sigmoid": []}
    cv_ap = {"none": [], "isotonic": [], "sigmoid": []}
    for tr, te in folds.split(scores, y):
        cv["none"].append(brier_score_loss(y[te], scores[te]))
        cv_ap["none"].append(average_precision_score(y[te], scores[te]))
        for method in ("isotonic", "sigmoid"):
            cal = fit_one(method, scores[tr], y[tr])
            calibrated = apply_calibration(scores[te], cal)
            cv[method].append(brier_score_loss(y[te], calibrated))
            cv_ap[method].append(average_precision_score(y[te], calibrated))
    cv_mean = {k: float(np.mean(v)) for k, v in cv.items()}
    ap_mean = {k: float(np.mean(v)) for k, v in cv_ap.items()}
    # Only methods that keep the ranking (isotonic can collapse a cleanly
    # separated score into a few steps) compete on Brier score.
    keeps_ranking = [k for k in cv_mean if ap_mean[k] >= ap_mean["none"] - 1e-4]
    best = min(keeps_ranking, key=cv_mean.get)
    chosen = {"method": "none"} if best == "none" else fit_one(best, scores, y)
    chosen["cv_brier_validation"] = cv_mean
    chosen["cv_ap_validation"] = ap_mean
    chosen["selection_rule"] = ("lowest 5-fold CV Brier on validation among methods whose CV "
                                "average precision is within 1e-4 of the uncalibrated score")
    return chosen


def choose_thresholds(y: np.ndarray, p: np.ndarray) -> tuple[dict, list[dict]]:
    """Cost-sensitive thresholds per action, chosen on validation data.

    VERIFY threshold minimises C_FN·FN + C_VERIFY·FP; HOLD minimises
    C_FN·FN + C_HOLD·FP. When the cost curve is flat (PaySim separates very
    cleanly), ties go to the less intrusive choice: VERIFY takes the lowest
    tied threshold (catch more with cheap friction) and HOLD the highest
    (hold only when needed) – HOLD uses the midpoint of its tied range.
    """
    grid = np.unique(np.concatenate([np.linspace(0.001, 0.999, 999), np.unique(p)]))
    order = np.argsort(p)
    sorted_p, sorted_y = p[order], y[order]
    total_pos = int(y.sum())
    idx = np.searchsorted(sorted_p, grid, side="left")
    pos_above = total_pos - np.concatenate([[0], np.cumsum(sorted_y)])[idx]
    neg_above = (len(y) - idx) - pos_above
    fn = total_pos - pos_above
    precision = np.where(pos_above + neg_above > 0,
                         pos_above / np.maximum(pos_above + neg_above, 1), 1.0)
    recall = pos_above / max(total_pos, 1)
    cost_verify = COST_FN * fn + COST_VERIFY * neg_above
    cost_hold = COST_FN * fn + COST_HOLD * neg_above
    verify_ties = np.flatnonzero(np.isclose(cost_verify, cost_verify.min()))
    hold_ties = np.flatnonzero(np.isclose(cost_hold, cost_hold.min()))
    verify = float(grid[verify_ties[0]])
    hold = max(float((grid[hold_ties[0]] + grid[hold_ties[-1]]) / 2), verify)
    marks = {round(verify, 6), round(hold, 6)}
    table = []
    for t in sorted(set(np.round(np.linspace(0.0, 1.0, 41), 3).tolist()) | marks):
        k = min(int(np.searchsorted(grid, t, side="left")), len(grid) - 1)
        table.append({
            "threshold": float(t), "precision": float(precision[k]), "recall": float(recall[k]),
            "flagged": int(pos_above[k] + neg_above[k]), "false_positives": int(neg_above[k]),
            "missed_frauds": int(fn[k]), "cost_verify": float(cost_verify[k]),
            "cost_hold": float(cost_hold[k]),
        })
    return {
        "verify": verify,
        "hold": hold,
        "verify_rule": (f"minimum validation cost C_FN·FN + C_VERIFY·FP with C_FN={COST_FN:g}, "
                        f"C_VERIFY={COST_VERIFY:g}; lowest tied threshold (Bayes-optimal for "
                        f"calibrated scores ≈ {COST_VERIFY / (COST_VERIFY + COST_FN):.4f})"),
        "hold_rule": (f"minimum validation cost C_FN·FN + C_HOLD·FP with C_FN={COST_FN:g}, "
                      f"C_HOLD={COST_HOLD:g}; midpoint of the tied range (Bayes-optimal ≈ "
                      f"{COST_HOLD / (COST_HOLD + COST_FN):.4f})"),
        "validation_flat_cost_range_verify": [float(grid[verify_ties[0]]), float(grid[verify_ties[-1]])],
        "validation_flat_cost_range_hold": [float(grid[hold_ties[0]]), float(grid[hold_ties[-1]])],
    }, table


def curve_points(y: np.ndarray, p: np.ndarray, n: int = 80) -> dict[str, list]:
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    pi = np.unique(np.linspace(0, len(prec) - 1, n).astype(int))
    ri = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return {"pr": [[float(rec[i]), float(prec[i])] for i in pi],
            "roc": [[float(fpr[i]), float(tpr[i])] for i in ri]}


def save_cm_plot(matrix: np.ndarray, path: Path, title: str) -> None:
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ConfusionMatrixDisplay(matrix, display_labels=["Genuine", "Fraud"]).plot(
        ax=ax, values_format="d", colorbar=False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- pipeline
def feature_selection(parts: dict, y_tr: np.ndarray, y_va: np.ndarray) -> dict:
    def val_ap(names: list[str]) -> float:
        x_tr = build_matrix(parts["train_used"], names)
        x_va = build_matrix(parts["validation"], names)
        model, _, _ = fit(x_tr, y_tr, names, "none", weighted=True)
        return float(average_precision_score(y_va, model.predict_proba(x_va)[:, 1]))

    full = val_ap(POST_CANDIDATE_FEATURES)
    ablation = []
    droppable = []
    for group, members in POST_FEATURE_GROUPS.items():
        names = [n for n in POST_CANDIDATE_FEATURES if n not in members]
        score = val_ap(names)
        ablation.append({"group": group, "features": members,
                         "validation_ap_without": score, "delta": full - score})
        if full - score < ABLATION_TOLERANCE:
            droppable.extend(members)
        print(f"  ablation {group:26s} AP without={score:.5f} Δ={full - score:+.5f}")
    selected = [n for n in POST_CANDIDATE_FEATURES if n not in droppable]
    selected_ap = val_ap(selected)
    if selected_ap < full - 2 * ABLATION_TOLERANCE:
        # Dropping the groups jointly hurt; keep everything.
        selected, selected_ap, droppable = list(POST_CANDIDATE_FEATURES), full, []
    return {
        "candidates": POST_CANDIDATE_FEATURES,
        "full_validation_ap": full,
        "ablation": ablation,
        "dropped": droppable,
        "selected": selected,
        "selected_validation_ap": selected_ap,
        "rule": f"drop a group if removing it lowers validation AP by < {ABLATION_TOLERANCE}; "
                f"keep all if the joint drop costs > {2 * ABLATION_TOLERANCE}",
    }


def run_mode(mode: str, variants: list[tuple], parts: dict, y: dict) -> dict:
    results = []
    trained = {}
    for name, names, sampling, weighted in variants:
        x_tr = build_matrix(parts["train_used"], names)
        x_va = build_matrix(parts["validation"], names)
        x_te = build_matrix(parts["test"], names)
        model, seconds, info = fit(x_tr, y["train"], names, sampling, weighted)
        p_va = model.predict_proba(x_va)[:, 1].astype(np.float64)
        p_te = model.predict_proba(x_te)[:, 1].astype(np.float64)
        row = {
            "name": name, "features": names, "n_features": len(names),
            "sampling": sampling, "weighted": weighted, **info,
            "train_seconds": round(seconds, 2),
            "single_row_inference_ms": round(single_row_latency_ms(model, x_te[0]), 4),
            "validation": metrics(y["validation"], p_va, 0.5),
            "test_at_0_5": metrics(y["test"], p_te, 0.5),
        }
        results.append(row)
        trained[name] = (model, names, p_va, p_te)
        print(f"  {mode} {name:28s} val AP={row['validation']['average_precision']:.5f} "
              f"test AP={row['test_at_0_5']['average_precision']:.5f} "
              f"recall@0.5={row['test_at_0_5']['recall']:.4f} fpr={row['test_at_0_5']['fpr']:.5f} "
              f"({seconds:.1f}s)")
    return {"results": results, "trained": trained}


def select_final(run: dict, eligible: list[str]) -> tuple[str, str]:
    rows = {r["name"]: r for r in run["results"] if r["name"] in eligible}
    best_ap = max(r["validation"]["average_precision"] for r in rows.values())
    close = [n for n in eligible if rows[n]["validation"]["average_precision"] >= best_ap - 0.001]
    # Among statistically tied variants prefer the lowest validation FPR, then
    # the simplest training (no synthetic data).
    preference = {"none": 0, "smotenc": 1, "smote": 2}
    chosen = min(close, key=lambda n: (rows[n]["validation"]["fpr"],
                                       preference[rows[n]["sampling"]]))
    reason = (f"Highest validation average precision (best {best_ap:.5f}; variants within 0.001 "
              f"treated as tied: {', '.join(close)}); tie broken by lowest validation false-positive "
              f"rate at 0.5, then by avoiding synthetic samples. Test set not used for selection.")
    return chosen, reason


def finalize(mode: str, name: str, reason: str, run: dict, parts: dict, y: dict,
             timestamp: str) -> dict:
    model, names, p_va, p_te = run["trained"][name]
    calibration = fit_calibration(p_va, y["validation"])
    c_va = apply_calibration(p_va, calibration)
    c_te = apply_calibration(p_te, calibration)
    thresholds, table = choose_thresholds(y["validation"], c_va)

    frac_raw, mean_raw = calibration_curve(y["test"], p_te, n_bins=10, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y["test"], c_te, n_bins=10, strategy="quantile")
    calib_report = {
        "method": calibration["method"],
        "cv_brier_validation": calibration["cv_brier_validation"],
        "cv_ap_validation": calibration["cv_ap_validation"],
        "selection_rule": calibration["selection_rule"],
        "test_brier_uncalibrated": float(brier_score_loss(y["test"], p_te)),
        "test_brier_calibrated": float(brier_score_loss(y["test"], c_te)),
        "reliability_uncalibrated": [[float(a), float(b)] for a, b in zip(mean_raw, frac_raw)],
        "reliability_calibrated": [[float(a), float(b)] for a, b in zip(mean_cal, frac_cal)],
        "note": "Calibrated on validation steps 301–400 (fraud rate "
                f"{y['validation'].mean():.4%}); test steps 401–743 have fraud rate "
                f"{y['test'].mean():.4%}, so calibrated scores under-state test-period risk. "
                "Scores are presented as an ML risk score, not a real-world fraud probability.",
    }
    test_verify = metrics(y["test"], c_te, thresholds["verify"])
    test_hold = metrics(y["test"], c_te, thresholds["hold"])

    out_dir = MODELS / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    model.get_booster().save_model(str(out_dir / "model.json"))
    gain = model.get_booster().get_score(importance_type="gain")
    importance = {n: float(gain.get(f"f{i}", 0.0)) for i, n in enumerate(names)}
    total = sum(importance.values()) or 1.0
    importance = {k: v / total for k, v in sorted(importance.items(), key=lambda kv: -kv[1])}
    metadata = {
        "mode": mode,
        "version": f"{mode.split('_')[0]}-v{VERSION}",
        "variant": name,
        "trained_at": timestamp,
        "feature_names": names,
        "calibration": {k: v for k, v in calibration.items()
                        if k not in ("cv_brier_validation", "cv_ap_validation", "selection_rule")},
        "thresholds": {"verify": thresholds["verify"], "hold": thresholds["hold"]},
        "threshold_rules": {k: thresholds[k] for k in ("verify_rule", "hold_rule")},
        "split": {k: list(v) for k, v in SPLITS.items()},
        "test_metrics": {"at_verify": test_verify, "at_hold": test_hold},
        "params": PARAMS,
    }
    (out_dir / "metadata.json").write_text(json.dumps(jsonable(metadata), indent=2))

    # plots
    matrix = confusion_matrix(y["test"], c_te >= thresholds["verify"], labels=[0, 1])
    save_cm_plot(matrix, CM_DIR / f"{mode}_selected_at_verify.png",
                 f"{mode}: {name} @ VERIFY {thresholds['verify']:.3f}")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.plot(mean_raw, frac_raw, "o-", label=f"uncalibrated (Brier {calib_report['test_brier_uncalibrated']:.5f})")
    ax.plot(mean_cal, frac_cal, "s-", label=f"{calibration['method']} (Brier {calib_report['test_brier_calibrated']:.5f})")
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("mean predicted score (test, quantile bins)")
    ax.set_ylabel("observed fraud rate")
    ax.set_title(f"Reliability – {mode}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / f"calibration_{mode}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    t = [r["threshold"] for r in table]
    ax.plot(t, [r["precision"] for r in table], label="precision")
    ax.plot(t, [r["recall"] for r in table], label="recall")
    for value, label in ((thresholds["verify"], "VERIFY"), (thresholds["hold"], "HOLD")):
        ax.axvline(value, ls="--", color="grey")
        ax.text(value, 0.02, f" {label}", fontsize=8)
    ax.set_xlabel("calibrated score threshold (validation)")
    ax.set_title(f"Threshold analysis – {mode}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / f"threshold_{mode}.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    pd.Series(importance).iloc[:15][::-1].plot.barh(ax=ax)
    ax.set_title(f"Feature importance (gain share) – {mode}")
    fig.tight_layout()
    fig.savefig(PLOTS / f"feature_importance_{mode}.png", dpi=130)
    plt.close(fig)

    return {
        "selected": name,
        "selection_reason": reason,
        "version": metadata["version"],
        "features": names,
        "calibration": calib_report,
        "thresholds": thresholds,
        "threshold_table": table,
        "test_at_verify": test_verify,
        "test_at_hold": test_hold,
        "importance": importance,
        "curves": curve_points(y["test"], c_te),
        "calibrated_test_scores": c_te,
    }


def evaluate_policy(mode: str, test: pd.DataFrame, scores: np.ndarray, thresholds: dict) -> dict:
    th = Thresholds(verify=thresholds["verify"], hold=thresholds["hold"])
    records = test.to_dict("records")
    labels = test["isFraud"].to_numpy()
    decisions = {0: {}, 1: {}}
    rule_counts = {0: {}, 1: {}}
    ml_counts = {0: {}, 1: {}}
    for record, score, label in zip(records, scores, labels):
        record["type"] = str(record["type"])
        report = check_consistency(record, mode, RULES)
        result = decide(float(score), th, report)
        key = result["decision"] + ("*" if result["conditional"] else "")
        decisions[label][key] = decisions[label].get(key, 0) + 1
        ml_counts[label][result["ml_decision"]] = ml_counts[label].get(result["ml_decision"], 0) + 1
        for hit in report.hits:
            rule_counts[label][hit.code] = rule_counts[label].get(hit.code, 0) + 1
    names = {0: "genuine", 1: "fraud"}
    totals = {names[k]: int((labels == k).sum()) for k in (0, 1)}
    return {
        "note": "Decision distribution on the untouched test set. '*' = conditional APPROVE.",
        "totals": totals,
        "final_decisions": {names[k]: v for k, v in decisions.items()},
        "ml_only_decisions": {names[k]: v for k, v in ml_counts.items()},
        "rule_hits": {names[k]: v for k, v in rule_counts.items()},
    }


def export_examples(test: pd.DataFrame) -> list[dict]:
    rng = np.random.default_rng(7)
    examples = []
    for label in (0, 1):
        for tx_type in ("TRANSFER", "CASH_OUT"):
            subset = test[(test["isFraud"] == label) & (test["type"] == tx_type)]
            if label == 0:
                # a genuine row whose ledger reconciles on both sides, plus any genuine row
                feats = compute_all_features(subset)
                clean = subset[(feats["origDiscrepancy"] == 0) & (feats["destDiscrepancy"] == 0)]
                pool = clean if len(clean) else subset
            else:
                pool = subset
            row = pool.iloc[int(rng.integers(len(pool)))]
            examples.append({
                "label": "fraud" if label else "genuine",
                "source": "PaySim held-out test set (steps 401–743)",
                "transaction": {
                    "type": tx_type, "step": int(row["step"]),
                    **{c: round(float(row[c]), 2) for c in (
                        "amount", "oldbalanceOrg", "newbalanceOrig",
                        "oldbalanceDest", "newbalanceDest")},
                },
            })
    return examples


def main() -> None:
    for d in (MODELS, PLOTS, CM_DIR, PUBLIC / "plots"):
        d.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = pd.read_parquet(DATA_PATH)
    data["type"] = data["type"].astype(str)
    parts = split_data(data)
    y = {k: parts[k]["isFraud"].to_numpy().astype(int)
         for k in ("validation", "test")}
    y["train"] = parts["train_used"]["isFraud"].to_numpy().astype(int)
    split_stats = {
        k: {"steps": list(SPLITS.get(k, SPLITS["train"])), "rows": int(len(v)),
            "frauds": int(v["isFraud"].sum()), "fraud_rate": float(v["isFraud"].mean())}
        for k, v in parts.items()
    }
    spw = float(np.sum(y["train"] == 0) / np.sum(y["train"] == 1))
    print(json.dumps(split_stats, indent=1))

    print("Feature selection (validation only)…")
    selection = feature_selection(parts, y["train"], y["validation"])
    engineered = selection["selected"]

    post_variants = [
        ("baseline_raw", RAW_FEATURES, "none", False),
        ("raw_scale_pos_weight", RAW_FEATURES, "none", True),
        ("legacy_v1_features_spw", LEGACY_V1_FEATURES, "none", True),
        ("engineered", engineered, "none", False),
        ("engineered_scale_pos_weight", engineered, "none", True),
        ("engineered_smote", engineered, "smote", False),
        ("engineered_smotenc", engineered, "smotenc", False),
    ]
    pre_variants = [
        ("pre_baseline", PRE_FEATURES, "none", False),
        ("pre_scale_pos_weight", PRE_FEATURES, "none", True),
        ("pre_smotenc", PRE_FEATURES, "smotenc", False),
    ]
    report: dict[str, Any] = {
        "generated_at": timestamp,
        "dataset_note": "PaySim is a synthetic mobile-money simulation. Results do not "
                        "guarantee equivalent real-world fraud-detection performance.",
        "splits": split_stats,
        "majority_cap": MAJORITY_CAP,
        "scale_pos_weight_train": spw,
        "feature_selection": selection,
        "cost_assumption": {"C_FN": COST_FN, "C_HOLD": COST_HOLD, "C_VERIFY": COST_VERIFY},
        "modes": {},
    }
    loading = REPORTS / "data_loading.json"
    if loading.exists():
        report["data_loading"] = json.loads(loading.read_text())

    for mode, variants, eligible in (
        ("post_transaction", post_variants,
         ["engineered", "engineered_scale_pos_weight", "engineered_smote", "engineered_smotenc"]),
        ("pre_transaction", pre_variants, [v[0] for v in pre_variants]),
    ):
        print(f"Training {mode}…")
        run = run_mode(mode, variants, parts, y)
        name, reason = select_final(run, eligible)
        final = finalize(mode, name, reason, run, parts, y, timestamp)
        print(f"  selected {name}; thresholds verify={final['thresholds']['verify']:.4f} "
              f"hold={final['thresholds']['hold']:.4f}; calibration={final['calibration']['method']}")
        scores = final.pop("calibrated_test_scores")
        final["policy_evaluation"] = evaluate_policy(mode, parts["test"], scores, final["thresholds"])

        # comparison plots across variants (test set)
        for kind in ("pr", "roc"):
            fig, ax = plt.subplots(figsize=(6.5, 5))
            for vname, (_, _, _, p_te) in run["trained"].items():
                if kind == "pr":
                    prec, rec, _ = precision_recall_curve(y["test"], p_te)
                    ax.plot(rec, prec, label=f"{vname} (AP {average_precision_score(y['test'], p_te):.4f})")
                else:
                    fpr, tpr, _ = roc_curve(y["test"], p_te)
                    ax.plot(fpr, tpr, label=f"{vname} (AUC {roc_auc_score(y['test'], p_te):.4f})")
            ax.set_xlabel("Recall" if kind == "pr" else "False-positive rate")
            ax.set_ylabel("Precision" if kind == "pr" else "True-positive rate")
            if kind == "roc":
                ax.set_xscale("log")
                ax.set_xlim(1e-5, 1)
            ax.set_title(f"{'Precision–Recall' if kind == 'pr' else 'ROC'} – {mode} (test)")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(PLOTS / f"{kind}_curves_{mode}.png", dpi=130)
            plt.close(fig)
        for row in run["results"]:
            m = row["test_at_0_5"]
            save_cm_plot(np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]),
                         CM_DIR / f"{mode}_{row['name']}.png", f"{row['name']} @ 0.5 (test)")
        final["variants"] = run["results"]
        report["modes"][mode] = final

    # ablation plot
    fig, ax = plt.subplots(figsize=(6.5, 4))
    abl = pd.DataFrame(selection["ablation"]).set_index("group")["delta"].sort_values()
    abl.plot.barh(ax=ax, color=["#ef4444" if v >= ABLATION_TOLERANCE else "#8b97ad" for v in abl])
    ax.axvline(ABLATION_TOLERANCE, ls="--", color="grey")
    ax.set_xlabel("validation AP lost when the group is removed")
    ax.set_title("Feature-group ablation (post_transaction)")
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_ablation.png", dpi=130)
    plt.close(fig)

    report["examples"] = export_examples(parts["test"])
    encoded = json.dumps(jsonable(report), indent=1)
    (REPORTS / "model_metrics.json").write_text(encoded)
    (PUBLIC / "metrics.json").write_text(encoded)
    (PUBLIC / "examples.json").write_text(json.dumps(report["examples"], indent=1))
    for png in list(PLOTS.glob("*.png")) + list(CM_DIR.glob("*_selected_at_verify.png")):
        shutil.copy(png, PUBLIC / "plots" / png.name)
    rows = []
    for mode, final in report["modes"].items():
        for row in final["variants"]:
            rows.append({"mode": mode, "model": row["name"], "sampling": row["sampling"],
                         "weighted": row["weighted"], "n_features": row["n_features"],
                         "train_seconds": row["train_seconds"],
                         "inference_ms": row["single_row_inference_ms"],
                         **{f"val_{k}": v for k, v in row["validation"].items() if k in ("average_precision", "fpr", "recall")},
                         **{f"test_{k}": v for k, v in row["test_at_0_5"].items()}})
    pd.DataFrame(rows).to_csv(REPORTS / "model_comparison.csv", index=False)
    print("Done.")


if __name__ == "__main__":
    main()
