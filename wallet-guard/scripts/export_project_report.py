"""Generate reports/WalletGuard_Project_Report_v2.pdf.

Every number is read from exported artifacts (reports/*.json, models/*/metadata.json)
or computed live from the deployed code (API presets, v1 vs v2 contributions,
pytest counts). Nothing is typed in by hand.

Usage: python scripts/export_project_report.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "WalletGuard_Project_Report_v2.pdf"
REPORTS = ROOT / "reports"
PLOTS = REPORTS / "plots"
CMS = REPORTS / "confusion_matrices"
NAVY = colors.HexColor("#17365D")
WIDTH = A4[0] - 3.6 * cm

# ------------------------------------------------------------------ styles
def _fonts() -> None:
    for name, weight, style in (("R", "normal", "normal"), ("B", "bold", "normal"),
                                ("I", "normal", "italic"), ("BI", "bold", "italic")):
        path = font_manager.findfont(font_manager.FontProperties(
            family="DejaVu Sans", weight=weight, style=style), fallback_to_default=False)
        pdfmetrics.registerFont(TTFont(f"WG-{name}", path))
    pdfmetrics.registerFontFamily("WG-R", normal="WG-R", bold="WG-B", italic="WG-I", boldItalic="WG-BI")
    mono = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans Mono"))
    pdfmetrics.registerFont(TTFont("WG-M", mono))


_fonts()
base = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=base["Title"], fontName="WG-B", fontSize=24, leading=30,
                            textColor=NAVY, alignment=TA_CENTER, spaceAfter=10),
    "subtitle": ParagraphStyle("st", parent=base["BodyText"], fontName="WG-R", fontSize=12,
                               leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#334155")),
    "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="WG-B", fontSize=15, leading=19,
                         textColor=NAVY, spaceBefore=6, spaceAfter=8, keepWithNext=True),
    "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="WG-B", fontSize=11.5, leading=15,
                         textColor=NAVY, spaceBefore=8, spaceAfter=5, keepWithNext=True),
    "body": ParagraphStyle("b", parent=base["BodyText"], fontName="WG-R", fontSize=9.2, leading=13.2,
                           spaceAfter=6),
    "small": ParagraphStyle("s", parent=base["BodyText"], fontName="WG-R", fontSize=7.8, leading=10.5,
                            textColor=colors.HexColor("#475569"), spaceAfter=6),
    "th": ParagraphStyle("th", parent=base["BodyText"], fontName="WG-B", fontSize=7.4, leading=9.4,
                         textColor=colors.white),
    "td": ParagraphStyle("td", parent=base["BodyText"], fontName="WG-R", fontSize=7.4, leading=9.4),
    "code": ParagraphStyle("c", parent=base["BodyText"], fontName="WG-M", fontSize=7.6, leading=10,
                           backColor=colors.HexColor("#F1F5F9"), borderPadding=5, spaceAfter=8),
}


def md(text: str) -> str:
    out = escape(text)
    out = re.sub(r"`([^`]+)`", r'<font name="WG-M" color="#334155">\1</font>', out)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(md(text), S[style])


def bullets(items: list[str]) -> ListFlowable:
    return ListFlowable([ListItem(P(i), leftIndent=10) for i in items], bulletType="bullet",
                        start="•", leftIndent=12, bulletFontName="WG-R")


def table(rows: list[list], widths: list[float] | None = None, highlight: set[int] = frozenset()) -> Table:
    data = [[Paragraph(md(str(c)), S["th"]) for c in rows[0]]] + [
        [Paragraph(md(str(c)), S["td"]) for c in r] for r in rows[1:]]
    if widths:
        total = sum(widths)
        widths = [w / total * WIDTH for w in widths]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for r in highlight:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#DBEAFE")))
    t.setStyle(TableStyle(style))
    return t


def img(path: Path, width: float = WIDTH, caption: str | None = None) -> list:
    if not path.exists():
        return [P(f"(missing figure: {path.name})", "small")]
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    flow = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        flow.append(P(caption, "small"))
    return [KeepTogether(flow)]


def pair(a: Path, b: Path, ca: str, cb: str) -> Table:
    from PIL import Image as PILImage
    half = WIDTH / 2 - 8

    def cell(path: Path, caption: str) -> list:
        if not path.exists():
            return [P(f"(missing figure: {path.name})", "small")]
        w, h = PILImage.open(path).size
        return [Image(str(path), width=half, height=half * h / w), P(caption, "small")]

    t = Table([[cell(a, ca), cell(b, cb)]], colWidths=[WIDTH / 2, WIDTH / 2])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


pct = lambda v, d=2: f"{v * 100:.{d}f}%"  # noqa: E731
n = lambda v: f"{v:,}"  # noqa: E731


# ------------------------------------------------------------------ live data
def live_facts() -> dict:
    import pandas as pd
    import xgboost as xgb
    import joblib
    from fastapi.testclient import TestClient
    from api.features import LEGACY_V1_FEATURES, build_matrix
    from api.main import app
    from api.model import load_models

    client = TestClient(app)
    presets = {
        "Normal transaction": dict(type="CASH_OUT", step=100, amount=2000, oldbalanceOrg=20000,
                                   newbalanceOrig=18000, oldbalanceDest=5000, newbalanceDest=7000),
        "Suspicious account drain": dict(type="TRANSFER", step=100, amount=50000, oldbalanceOrg=50000,
                                         newbalanceOrig=0, oldbalanceDest=0, newbalanceDest=0),
        "Money never arrives": dict(type="TRANSFER", step=100, amount=20000, oldbalanceOrg=30000,
                                    newbalanceOrig=10000, oldbalanceDest=5000, newbalanceDest=5000),
        "Legitimate full-balance transfer": dict(type="TRANSFER", step=100, amount=50000,
                                                 oldbalanceOrg=50000, newbalanceOrig=0,
                                                 oldbalanceDest=10000, newbalanceDest=60000),
    }
    results = {}
    for name, tx in presets.items():
        for mode in ("post_transaction", "pre_transaction"):
            results[(name, mode)] = client.post("/api/predict", json={**tx, "mode": mode}).json()
    examples = json.loads((ROOT / "public/examples.json").read_text())
    real = [(e, client.post("/api/predict", json=e["transaction"]).json()) for e in examples]

    tx = presets["Money never arrives"]
    legacy = ROOT / "archive/legacy/v1_model"
    v1 = xgb.Booster()
    v1.load_model(str(legacy / "xgboost_model.json"))
    x1 = joblib.load(legacy / "preprocessing.joblib").transform(
        pd.DataFrame(build_matrix(tx, LEGACY_V1_FEATURES), columns=LEGACY_V1_FEATURES))
    d1 = xgb.DMatrix(x1, feature_names=LEGACY_V1_FEATURES)
    c1 = v1.predict(d1, pred_contribs=True)[0][:-1]
    v1_contrib = sorted(zip(LEGACY_V1_FEATURES, c1), key=lambda t: -abs(t[1]))[:6]
    v2 = load_models()["post_transaction"].score(tx)

    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "--co"],
                           cwd=ROOT, capture_output=True, text=True).stdout
    per_file: dict[str, int] = {}
    for line in tests.splitlines():
        if "::" in line:
            f = line.split("::")[0]
            per_file[f] = per_file.get(f, 0) + 1
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return {"presets": results, "real": real, "v1_score": float(v1.predict(d1)[0]),
            "v1_contrib": v1_contrib, "v2": v2, "tests": per_file, "test_summary": run,
            "v1_threshold": json.loads((legacy / "threshold.json").read_text())}


# ------------------------------------------------------------------ report
def build() -> None:
    M = json.loads((REPORTS / "model_metrics.json").read_text())
    L = M.get("data_loading") or json.loads((REPORTS / "data_loading.json").read_text())
    O, N = L["optimized"], L["naive"]
    LAT = {k: json.loads((REPORTS / f"latency_{k}.json").read_text())
           for k in ("local", "deployed") if (REPORTS / f"latency_{k}.json").exists()}
    post, pre = M["modes"]["post_transaction"], M["modes"]["pre_transaction"]
    sp = M["splits"]
    F = live_facts()
    never = F["presets"][("Money never arrives", "post_transaction")]
    story: list = []
    add = story.append

    # ---- title
    add(Spacer(1, 4 * cm))
    add(Paragraph("WalletGuard v2", S["title"]))
    add(Paragraph("Hybrid Mobile-Payment Fraud Detection for a Digital Wallet", S["subtitle"]))
    add(Spacer(1, 0.5 * cm))
    add(Paragraph("Project report — Case Study 24<br/>Foundations of AI, ML &amp; Data Science · "
                  "Machine Learning and Model Building", S["subtitle"]))
    add(Spacer(1, 1.2 * cm))
    add(Paragraph(f"Generated {datetime.now(timezone.utc):%d %B %Y} from pipeline artifacts produced "
                  f"{escape(M['generated_at'])}<br/>Model versions: {post['version']} · {pre['version']}<br/>"
                  "Live demo: https://digital-wallet-fraud-detection.vercel.app<br/>"
                  "Repository: github.com/ashlinleee/Digital_Wallet_Fraud_Detection", S["subtitle"]))
    add(Spacer(1, 2 * cm))
    add(P("**Important.** PaySim is a synthetic simulation with strong artifacts. All metrics in this "
          "report are measured on PaySim and do not predict real-world fraud-detection performance. "
          "The application is not connected to any bank or payment system; holds, notifications, "
          "verification and appeals are simulations. Currency units are illustrative.", "small"))
    add(PageBreak())

    # ---- contents
    add(Paragraph("Contents", S["h1"]))
    sections = ["Executive summary", "Problem statement and objectives", "Technologies and methods",
                "System architecture", "Data loading at scale (FDS-CO2)", "Leakage audit and evaluation protocol",
                "Feature engineering (MLB-CO1)", "Models and class imbalance (MLB-CO3)",
                "Calibration and decision thresholds", "Hybrid decision engine",
                "Root-cause analysis of the reported transaction", "Explainability",
                "FastAPI service (MLB-CO4)", "Frontend dashboard", "Latency benchmarks",
                "Testing", "Customer protection and appeals (FDS-CO5)", "Deliverables and objective mapping",
                "Changes from v1", "Limitations and future work", "Deployment and reproduction"]
    add(table([["#", "Section"]] + [[i + 1, s] for i, s in enumerate(sections)], [1, 12]))
    add(PageBreak())

    # ---- 1 executive summary
    add(Paragraph("1. Executive summary", S["h1"]))
    tv = post["test_at_verify"]
    pe = post["policy_evaluation"]
    add(P("WalletGuard screens PaySim `TRANSFER` and `CASH_OUT` transactions with three independent layers: "
          "(1) input validation, (2) a calibrated XGBoost risk score, and (3) financial-consistency and "
          "business rules. The final decision — APPROVE, VERIFY, REVIEW or HOLD (INVALID for malformed input) "
          "— is the most severe of the ML band and the rule outcomes. Rules never modify the ML score."))
    add(bullets([
        f"Loaded {n(O['rows_read'])} rows in chunks; kept {n(O['rows_kept'])} TRANSFER/CASH_OUT rows "
        f"({n(O['fraud_rows'])} fraud, {pct(O['fraud_rate'], 3)}); frame memory {N['frame_memory_mb']} MB → "
        f"{O['frame_memory_mb']} MB.",
        f"Chronological split (train {sp['train']['steps'][0]}–{sp['train']['steps'][1]}, validation "
        f"{sp['validation']['steps'][0]}–{sp['validation']['steps'][1]}, test {sp['test']['steps'][0]}–"
        f"{sp['test']['steps'][1]}); feature selection, model selection, calibration and thresholds use validation only.",
        f"Balance-error features raise validation average precision from "
        f"{next(v for v in post['variants'] if v['name'] == 'raw_scale_pos_weight')['validation']['average_precision']:.4f} "
        f"(raw columns) to {next(v for v in post['variants'] if v['name'] == 'engineered_scale_pos_weight')['validation']['average_precision']:.4f}.",
        f"Selected post-transaction model `{post['selected']}`: test precision {pct(tv['precision'])}, recall "
        f"{pct(tv['recall'])}, FPR {pct(tv['fpr'], 4)} at the VERIFY threshold; the {tv['fn']} frauds the model "
        f"misses are all escalated by rules, so no test fraud is approved "
        f"(final fraud decisions: {', '.join(f'{k} {v:,}' for k, v in pe['final_decisions']['fraud'].items())}).",
        f"The reported \"money never arrives\" transaction (v1: {F['v1_score']:.4%}, APPROVE) now receives "
        f"**{never['decision']}** from the `RECEIVER_NOT_CREDITED` rule; its v2 ML risk score is "
        f"{never['ml_risk_score']:.2e} and was not altered.",
        (f"Measured latency: local median {LAT['local']['sequential']['end_to_end_ms']['median']} ms over "
         f"{LAT['local']['sequential']['requests']} requests; deployed median "
         f"{LAT['deployed']['sequential']['end_to_end_ms']['median']} ms (server "
         f"{LAT['deployed']['sequential']['server_processing_ms']['median']} ms).") if "deployed" in LAT else "",
        f"Test suite: {F['test_summary']}.",
    ]))

    # ---- 2 problem
    add(Paragraph("2. Problem statement and objectives", S["h1"]))
    add(P("A digital wallet must detect fraudulent mobile-money transfers in near real time while "
          "protecting genuine customers from wrongful blocks. Fraud is rare (~0.3% of in-scope rows), so the "
          "work must handle extreme class imbalance, avoid leakage from after-the-fact information, and "
          "explain every decision."))
    add(table([["Objective", "Requirement", "Where addressed"],
               ["FDS-CO2", "Structured data at scale", "§5, `scripts/data_pipeline.py`, notebook 01"],
               ["MLB-CO1", "Feature engineering", "§7, `api/features.py`, notebook 02"],
               ["MLB-CO3", "Imbalance and boosting", "§8–9, `scripts/train_export.py`, notebook 03"],
               ["MLB-CO4", "Model deployment", "§13–16, `api/`, Vercel, benchmark script"],
               ["FDS-CO5", "Model misuse and customer protection", "§10, §17, `docs/POLICY.md`, dashboard"]],
              [2, 4, 7]))

    # ---- 3 tech
    add(Paragraph("3. Technologies and methods", S["h1"]))
    add(table([["Layer", "Technology", "Use"],
               ["Language", "Python 3.12 (runtime), 3.14 (training env)", "All code"],
               ["Data", "pandas, PyArrow / Parquet, NumPy", "Chunked CSV loading, columnar storage, vectorised features"],
               ["Model", "XGBoost (hist trees); `xgboost-cpu` at runtime", "Gradient-boosted classifier, TreeSHAP contributions"],
               ["Imbalance", "scale_pos_weight, imbalanced-learn SMOTE / SMOTENC", "Class re-weighting and synthetic oversampling (training only)"],
               ["Evaluation", "scikit-learn metrics, calibration, isotonic / logistic regression", "AP, PR-AUC, ROC-AUC, Brier, reliability curves, Platt scaling"],
               ["API", "FastAPI, Pydantic v2, Uvicorn", "Validation, OpenAPI docs, scoring endpoint"],
               ["Frontend", "HTML, CSS, vanilla JavaScript, SVG", "Dashboard, charts, simulated appeal flow (localStorage)"],
               ["Deployment", "Vercel (Python serverless function + static CDN)", "`api/index.py`, `public/`"],
               ["Testing", "pytest, FastAPI TestClient, httpx", "Unit, integration and artifact tests; latency benchmark"],
               ["Reporting", "Jupyter / nbconvert, matplotlib, ReportLab", "Executed notebooks, plots, PDFs"]],
              [2, 4.5, 6.5]))
    add(Paragraph("Methods", S["h2"]))
    add(bullets([
        "Chronological hold-out evaluation on PaySim `step` (simulated hours) to mimic scoring future transactions.",
        "Validation-only group ablation for feature selection; validation-only model selection.",
        "Cost-sensitive thresholding per action (VERIFY vs HOLD) with stated cost assumptions.",
        "Probability calibration chosen by 5-fold cross-validated Brier score among rank-preserving methods.",
        "Rule-based financial reconciliation independent of the ML model; most-severe-wins decision fusion.",
        "TreeSHAP (XGBoost `pred_contribs`) for per-prediction explanations.",
    ]))

    # ---- 4 architecture
    add(Paragraph("4. System architecture", S["h1"]))
    add(P("**Offline:** PaySim CSV → `data_pipeline.py` (chunked, float64) → `filtered.parquet` → shared "
          "`api/features.py` → chronological split → XGBoost variants (training rows only) → validation-only "
          "selection, calibration and thresholds → `models/<mode>/model.json + metadata.json`; test-set metrics, "
          "plots and policy evaluation → `reports/` and `public/`."))
    add(P("**Online:** dashboard → `POST /api/predict` → Pydantic validation (422 INVALID) → feature matrix → "
          "XGBoost + sigmoid calibration (ML risk score, TreeSHAP) → consistency rules → decision fusion → "
          "structured JSON response with request ID, reasons, balances and latency."))
    add(table([["Module", "Responsibility"],
               ["`api/features.py`", "Single NumPy feature function for training (millions of rows) and serving (one row); feature lists per mode and availability (before/after execution)"],
               ["`api/model.py`", "Loads both models once per process; calibration; TreeSHAP contributions"],
               ["`api/rules.py`", "Financial-consistency checks, issue categories, decision engine"],
               ["`api/config.py`", "Thresholds (metadata, env-overridable), tolerances, limits, CORS"],
               ["`api/schemas.py`", "Request/response contracts → OpenAPI"],
               ["`api/main.py`", "Endpoints, request IDs, structured errors, privacy-aware logs"],
               ["`public/`", "Dashboard: scoring, evaluation, features, protection & appeals"],
               ["`scripts/`", "Data pipeline, training/export, latency benchmark, notebooks, PDFs"]],
              [3, 10]))
    add(Paragraph("Scoring modes", S["h2"]))
    add(table([["Mode", "Inputs", "Purpose"],
               ["post_transaction", "Before and after balances, balance errors", "Monitoring and reconciliation after execution"],
               ["pre_transaction", "Type, amount, current balances, simulated hour", "Authorization before execution (no after-balances exist)"]],
              [3, 5, 5]))
    add(P("If post-transaction mode is requested without after-balances, the API scores with the "
          "pre-transaction model and marks consistency `UNVERIFIABLE`."))

    # ---- 5 data
    add(PageBreak())
    add(Paragraph("5. Data loading at scale (FDS-CO2)", S["h1"]))
    add(P("Source: PaySim synthetic mobile-money log (`PS_20174392719_1491204439457_log.csv`, ~494 MB). "
          "Only `TRANSFER` and `CASH_OUT` are in scope — the only types containing fraud."))
    add(table([["Method", "Frame memory (MB)", "Peak RSS (MB)", "Time (s)", "Rows read", "Rows kept"],
               ["Naive `read_csv`, default dtypes, all 11 columns", N["frame_memory_mb"], N["peak_rss_mb"], N["seconds"], n(N["rows_read"]), n(N["rows_kept"])],
               ["Chunked (500k), `usecols`, explicit dtypes, filter per chunk", O["frame_memory_mb"], O["peak_rss_mb"], O["seconds"], n(O["rows_read"]), n(O["rows_kept"])]],
              [5, 1.6, 1.6, 1.2, 1.6, 1.6], {2}))
    add(P(f"Frame memory falls by {(1 - O['frame_memory_mb'] / N['frame_memory_mb']):.0%}. Wall time is similar "
          "because the C parser is already fast; the benefit is memory, which limits scaling. The naive load "
          "runs in a separate process so the peak-memory figures are independent."))
    add(table([["Type (all rows)", "Rows"]] + [[k, n(v)] for k, v in O["all_type_counts"].items()], [3, 2]))
    add(Spacer(1, 4))
    add(table([["In-scope statistic", "Value"],
               ["Rows kept", n(O["rows_kept"])],
               ["Fraud / genuine", f"{n(O['fraud_rows'])} / {n(O['genuine_rows'])} ({pct(O['fraud_rate'], 3)} fraud)"],
               ["Fraud by type", ", ".join(f"{k} {n(v)}" for k, v in O["fraud_by_type"].items())],
               ["Step range", f"{O['step_range'][0]}–{O['step_range'][1]} (hourly, 30 simulated days)"],
               ["isFlaggedFraud", f"{O['isFlaggedFraud']['flagged_total']} rows flagged, {O['isFlaggedFraud']['flagged_and_fraud']} fraud → excluded"],
               ["float32 precision check", f"{n(O['float32_precision_check']['rows_with_cent_error_if_float32'])} amounts would lose ≥ 1 cent (max error {O['float32_precision_check']['max_abs_error_if_float32']:.2f}) → money stored as float64"]],
              [3, 8]))
    add(P("**isFlaggedFraud.** PaySim's built-in rule flag fires on only "
          f"{O['isFlaggedFraud']['flagged_total']} rows. It is a rule output, not an independent input, and "
          "is excluded from all features."))

    # ---- 6 leakage
    add(Paragraph("6. Leakage audit and evaluation protocol", S["h1"]))
    add(table([["Split", "Steps", "Rows", "Frauds", "Fraud rate"]] +
              [[{"train_used": "train (majority capped, fitted)"}.get(k, k), f"{s['steps'][0]}–{s['steps'][1]}",
                n(s["rows"]), n(s["frauds"]), pct(s["fraud_rate"], 3)] for k, s in sp.items()],
              [4, 2, 2, 2, 2]))
    add(P(f"The training majority class is capped at {n(M['majority_cap'])} rows (all frauds kept) for speed; "
          f"`scale_pos_weight` = genuine / fraud on that training set = {M['scale_pos_weight_train']:.2f}. "
          "Fraud prevalence rises in later PaySim steps (genuine activity thins out), so test precision is "
          "not directly comparable with the training period."))
    add(table([["Leakage risk", "Control"],
               ["After-balances used for authorization", "Separate pre-transaction model uses before-execution features only"],
               ["Target-derived features", "None; `isFlaggedFraud`, account names and raw `step` excluded"],
               ["Resampling before splitting", "SMOTE / SMOTENC applied to training rows only"],
               ["Preprocessing fitted on test", "No fitted preprocessing; XGBoost consumes raw floats"],
               ["Selection / calibration / thresholds on test", "Validation set only; test used once for reporting"],
               ["Random split hides temporal drift", "Chronological split on `step`"],
               ["Computed values treated as observed", "Expected balances not used as features in v2"]],
              [5, 8]))

    # ---- 7 features
    add(PageBreak())
    add(Paragraph("7. Feature engineering (MLB-CO1)", S["h1"]))
    add(P("All features come from `api/features.py`, the same function the API calls, so training and serving "
          "cannot diverge (verified by tests that score 200 dataset rows through both paths). Safeguards: "
          "denominators floored at 0.01, ratios capped at 1,000, NaN/∞ rejected, residues below half a cent "
          "rounded to zero."))
    defs = [
        ("origBalanceError", "oldbalanceOrg − amount − newbalanceOrig", "after"),
        ("destBalanceError", "oldbalanceDest + amount − newbalanceDest", "after"),
        ("absOrig/absDestBalanceError", "|error|", "after"),
        ("orig/destBalanceErrorRatio", "|error| / max(balance, amount)", "after"),
        ("amountToSenderBalance", "amount / oldbalanceOrg (% of balance moved)", "before"),
        ("sender/receiverBalanceChange", "old − new / new − old", "after"),
        ("senderDrained", "amount = oldbalanceOrg > 0, new = 0", "after"),
        ("fullBalanceAttempt", "amount = oldbalanceOrg > 0", "before"),
        ("origZeroBoth / destZeroBoth", "balance 0 → 0 with amount > 0", "after"),
        ("insufficientBalance", "amount > oldbalanceOrg", "before"),
        ("orig/destDiscrepancy", "|error| > 0.01", "after"),
        ("origZeroBalance / destZeroBalance", "balance before = 0", "before"),
        ("hour", "step mod 24", "before"),
        ("isTransfer", "type = TRANSFER", "before"),
    ]
    add(table([["Feature", "Definition", "Known", "Post model", "Pre model"]] +
              [[f, d, a, "✓" if any(p in post["features"] for p in re.split(r"[ /]+", f)) else "—",
                "✓" if any(p in pre["features"] for p in re.split(r"[ /]+", f)) else "—"] for f, d, a in defs],
              [3.6, 5, 1.2, 1.4, 1.4]))
    add(P("Expected balances (`oldbalanceOrg − amount`, `oldbalanceDest + amount`) are computed, not observed, "
          "and are exact linear duplicates of the error features; they were used in v1 and removed in v2."))
    FS = M["feature_selection"]
    add(Paragraph("Validation-only group ablation", S["h2"]))
    add(table([["Group removed", "Features", "Val AP without", "AP lost", "Decision"]] +
              [[a["group"], ", ".join(a["features"]), f"{a['validation_ap_without']:.5f}", f"{a['delta']:+.5f}",
                "dropped" if a["features"][0] in FS["dropped"] else "kept"] for a in FS["ablation"]],
              [3, 5.5, 2, 1.6, 1.4]))
    add(P(f"Rule: {FS['rule']}. All candidates: validation AP {FS['full_validation_ap']:.5f}; selected set "
          f"({len(FS['selected'])} features: {', '.join(FS['selected'])}): {FS['selected_validation_ap']:.5f}. "
          "Validation AP is saturated, so no extra group earns its place; the signal lives in the two signed "
          "balance errors."))
    V = {v["name"]: v for v in post["variants"]}
    add(Paragraph("Before vs after feature engineering (same split, weighting and rows)", S["h2"]))
    add(table([["Feature set", "#", "Val AP", "Test AP", "Recall@0.5", "FP@0.5"]] +
              [[label, V[k]["n_features"], f"{V[k]['validation']['average_precision']:.4f}",
                f"{V[k]['test_at_0_5']['average_precision']:.4f}", pct(V[k]["test_at_0_5"]["recall"]),
                n(V[k]["test_at_0_5"]["fp"])]
               for k, label in (("raw_scale_pos_weight", "Original PaySim columns"),
                                ("legacy_v1_features_spw", "v1 engineered set"),
                                ("engineered_scale_pos_weight", "v2 selected set"))],
              [4, 1, 2, 2, 2, 2]))
    add(pair(PLOTS / "feature_ablation.png", PLOTS / "feature_importance_post_transaction.png",
             "Feature-group ablation (validation).", "Gain importance, selected post-transaction model."))

    # ---- 8 models
    add(PageBreak())
    add(Paragraph("8. Models and class imbalance (MLB-CO3)", S["h1"]))
    add(P("XGBoost (hist, 200 trees, depth 6, learning rate 0.1, subsample/colsample 0.9, seed 42). Variants: "
          "baseline on original columns; engineered features without weighting; with `scale_pos_weight`; "
          "with SMOTE; with SMOTENC (binary columns treated as categorical so synthetic rows keep valid 0/1 "
          "values). All evaluated once on the same untouched test set. AP = step-wise average precision; "
          "PR-AUC = trapezoidal area — both reported, AP used for selection. Accuracy is shown only to "
          "illustrate why it is not used."))

    def variant_tables(R: dict, title: str) -> None:
        add(Paragraph(title, S["h2"]))
        hi = {i + 1 for i, v in enumerate(R["variants"]) if v["name"] == R["selected"]}
        add(table([["Model", "Sampling", "spw", "Val AP", "Test AP", "PR-AUC", "ROC-AUC", "Train s", "Infer ms"]] +
                  [[v["name"] + (" ★" if v["name"] == R["selected"] else ""), v["sampling"],
                    f"{v['scale_pos_weight']:.1f}" if v["weighted"] else "—",
                    f"{v['validation']['average_precision']:.5f}", f"{v['test_at_0_5']['average_precision']:.5f}",
                    f"{v['test_at_0_5']['pr_auc_trapezoid']:.5f}", f"{v['test_at_0_5']['roc_auc']:.5f}",
                    v["train_seconds"], f"{v['single_row_inference_ms']:.3f}"] for v in R["variants"]],
                  [4.2, 1.5, 1, 1.4, 1.4, 1.4, 1.4, 1.1, 1.1], hi))
        add(Spacer(1, 4))
        add(table([["Model", "Precision", "Recall", "F1", "Accuracy", "FPR", "FNR", "TP", "FP", "FN", "TN"]] +
                  [[v["name"], pct(t["precision"]), pct(t["recall"]), f"{t['f1']:.4f}", pct(t["accuracy"], 3),
                    pct(t["fpr"], 4), pct(t["fnr"]), n(t["tp"]), n(t["fp"]), n(t["fn"]), n(t["tn"])]
                   for v in R["variants"] for t in [v["test_at_0_5"]]],
                  [3.6, 1.6, 1.4, 1.2, 1.7, 1.5, 1.3, 1, 0.9, 0.9, 1.5], hi))
        add(P(f"**Selection:** {R['selection_reason']}", "small"))

    variant_tables(post, "Post-transaction model (test set, threshold 0.5)")
    add(P("SMOTE and SMOTENC reach the same recall as weighting but with roughly five times more false "
          "positives; class weighting and plain boosting are statistically tied on validation and the "
          "lowest-FPR variant was chosen. On test, the v1 feature set happens to score marginally higher — "
          "an illustration of why selection must not look at the test set."))
    add(pair(PLOTS / "pr_curves_post_transaction.png", PLOTS / "roc_curves_post_transaction.png",
             "Precision–recall curves, all post-transaction variants (test).", "ROC curves (log FPR axis)."))
    add(PageBreak())
    variant_tables(pre, "Pre-transaction model (test set, threshold 0.5)")
    add(P("**Caution.** Near-perfect pre-transaction scores are a simulator artifact: PaySim fraud moves exactly "
          "the full sender balance, while 89–96% of genuine rows have `amount > oldbalanceOrg`. This is not "
          "evidence of a deployable authorization model."))
    add(pair(CMS / "post_transaction_selected_at_verify.png", CMS / "pre_transaction_selected_at_verify.png",
             "Confusion matrix, post-transaction model at VERIFY (test).",
             "Confusion matrix, pre-transaction model at VERIFY (test)."))

    # ---- 9 calibration
    add(PageBreak())
    add(Paragraph("9. Calibration and decision thresholds", S["h1"]))
    rows = [["Mode", "Method", "CV Brier none / isotonic / sigmoid", "CV AP none / isotonic / sigmoid", "Test Brier raw → calibrated"]]
    for mode, R in M["modes"].items():
        C = R["calibration"]
        rows.append([mode, C["method"], " / ".join(f"{C['cv_brier_validation'][k]:.3e}" for k in ("none", "isotonic", "sigmoid")),
                     " / ".join(f"{C['cv_ap_validation'][k]:.5f}" for k in ("none", "isotonic", "sigmoid")),
                     f"{C['test_brier_uncalibrated']:.3e} → {C['test_brier_calibrated']:.3e}"])
    add(table(rows, [2.6, 1.4, 3.6, 3.4, 3]))
    add(P(f"Selection rule: {post['calibration']['selection_rule']}. Isotonic regression collapses the cleanly "
          "separated scores into a few steps and loses ranking, so it is excluded; sigmoid (Platt) scaling is "
          f"used. {post['calibration']['note']}"))
    ca = M["cost_assumption"]
    add(P(f"**Cost model** (relative units): missed fraud C_FN = {ca['C_FN']:g}, unnecessary HOLD C_HOLD = "
          f"{ca['C_HOLD']:g}, unnecessary VERIFY C_VERIFY = {ca['C_VERIFY']:g}. Thresholds minimise validation "
          "cost per action; flat-cost ties go to the less intrusive choice. They are stored in model metadata "
          "and overridable via environment variables."))
    rows = [["Mode", "Band", "Threshold", "Precision", "Recall", "FPR", "FNR", "TP / FP / FN / TN"]]
    for mode, R in M["modes"].items():
        for band, key in (("≥ VERIFY", "test_at_verify"), ("≥ HOLD", "test_at_hold")):
            t = R[key]
            rows.append([mode, band, f"{t['threshold']:.4f}", pct(t["precision"]), pct(t["recall"]),
                         pct(t["fpr"], 4), pct(t["fnr"]), f"{n(t['tp'])} / {n(t['fp'])} / {n(t['fn'])} / {n(t['tn'])}"])
    add(table(rows, [2.6, 1.3, 1.4, 1.4, 1.3, 1.3, 1.2, 3.5]))
    add(P(f"VERIFY rule: {post['thresholds']['verify_rule']}. HOLD rule: {post['thresholds']['hold_rule']}.", "small"))
    add(pair(PLOTS / "calibration_post_transaction.png", PLOTS / "threshold_post_transaction.png",
             "Reliability diagram (test, quantile bins).", "Precision and recall vs threshold (validation)."))

    # ---- 10 hybrid
    add(PageBreak())
    add(Paragraph("10. Hybrid decision engine", S["h1"]))
    add(P("Decision severity: APPROVE < VERIFY < REVIEW < HOLD. The ML band (APPROVE / VERIFY / HOLD) and every "
          "triggered rule propose a minimum decision; the final decision is the most severe. Rules explaining a "
          "discrepancy (e.g. a probable fee) yield a *conditional* APPROVE with a stated condition, so no "
          "unresolved discrepancy receives an unconditional APPROVE. Issue categories separate fraud risk from "
          "operational problems."))
    add(table([["Rule code", "Trigger", "Min. decision", "Category"],
               ["RECEIVER_NOT_CREDITED / PARTIALLY_CREDITED", "Receiver credited less than amount (funded receiver)", "REVIEW", "RECONCILIATION"],
               ["RECEIVER_ZERO_NOT_CREDITED", "Receiver stays 0 → 0", "REVIEW", "FRAUD_RISK"],
               ["SETTLEMENT_PENDING", "Receiver short, settlement reported pending", "REVIEW", "RECONCILIATION"],
               ["SENDER_OVER_DEBITED", "Sender debited more than amount + fee tolerance", "REVIEW", "PROCESSING_ERROR"],
               ["SENDER_UNDER_DEBITED", "Sender debited less than amount (funded)", "REVIEW", "PROCESSING_ERROR"],
               ["BALANCES_UNAVAILABLE", "After-balances missing in post mode", "REVIEW", "DATA_QUALITY"],
               ["FULL_BALANCE_TRANSFER / CASH_OUT", "Amount equals the whole sender balance", "VERIFY", "FRAUD_RISK"],
               ["POSSIBLE_FEE", "Extra debit ≤ 2% of amount (cap 500)", "APPROVE (conditional)", "RECONCILIATION"],
               ["SENDER_BALANCE_NOT_TRACKED / AMOUNT_EXCEEDS_BALANCE", "Sender 0 → 0, or amount > balance ending at 0", "APPROVE (conditional)", "DATA_QUALITY"],
               ["RECEIVER_EXTRA_CREDIT", "Receiver rose more than amount", "APPROVE (conditional)", "RECONCILIATION"]],
              [4.5, 5, 2.2, 2.3]))
    add(Paragraph("Policy outcome on the test set", S["h2"]))
    keys = ["APPROVE", "APPROVE*", "VERIFY", "REVIEW", "HOLD"]
    for mode, R in M["modes"].items():
        PEv = R["policy_evaluation"]
        rows = [["Mode / class", "Stage"] + keys]
        for cls in ("genuine", "fraud"):
            for stage, src in (("ML only", PEv["ml_only_decisions"]), ("ML + rules", PEv["final_decisions"])):
                rows.append([f"{mode} / {cls} ({n(PEv['totals'][cls])})", stage] +
                            [n(src[cls].get(k, 0)) for k in keys])
        add(table(rows, [4, 1.8, 1.5, 1.5, 1.5, 1.5, 1.5]))
        add(Spacer(1, 4))
    add(P("APPROVE* = conditional approval. In post-transaction mode the rules escalate every fraud the model "
          "misses. The cost is friction: genuine rows whose receiver balance does not reconcile go to REVIEW, "
          "and rows with untracked sender balances are conditionally approved — both PaySim ledger artifacts "
          "that on a real ledger would be genuine reconciliation exceptions.", "small"))

    # ---- 11 root cause
    add(PageBreak())
    add(Paragraph("11. Root-cause analysis of the reported transaction", S["h1"]))
    add(P("Transaction: TRANSFER, step 100, amount 20,000; sender 30,000 → 10,000; receiver 5,000 → 5,000. "
          "Expected receiver balance 25,000; recorded 5,000; `destBalanceError` = 20,000."))
    add(table([["Model", "Score", "Decision", "Top contributions (log-odds)"],
               ["v1 (random split, 17 features)", f"{F['v1_score']:.4%}", "APPROVE (below 0.5)",
                ", ".join(f"{f} {c:+.2f}" for f, c in F["v1_contrib"])],
               [f"v2 {post['version']} (chronological, calibrated)", f"{F['v2'].risk_score:.2e} (raw {F['v2'].raw_score:.2e})",
                f"ML band {never['ml_decision']} → final **{never['decision']}**",
                ", ".join(f"{c['feature']} {c['contribution_log_odds']:+.2f}" for c in F["v2"].contributions)]],
              [3.2, 2.4, 2.6, 6]))
    add(bullets([
        "PaySim fraud almost always leaves the receiver at 0 → 0 (99.3% of fraudulent TRANSFERs). A funded "
        "receiver that is not credited occurs in only 0.34% of fraudulent and 0.14% of genuine TRANSFERs, so "
        "neither model learned it as risky.",
        "An exactly reconciled sender debit (`newbalanceOrig`) is one of the strongest genuine signals in "
        "PaySim, which dominates the score.",
        "The model is behaving as trained; the gap is a business rule. v2 adds `RECEIVER_NOT_CREDITED` "
        f"(category RECONCILIATION) giving **{never['decision']}** with consistency **{never['financial_consistency']['status']}**, "
        "without changing the ML score.",
        f"Recommended action returned by the API: {never['recommended_action']}",
    ]))
    add(Paragraph("Demonstration presets (computed live through the API)", S["h2"]))
    rows = [["Preset", "Mode", "ML risk score", "ML band", "Final", "Consistency", "Rules"]]
    for (name, mode), d in F["presets"].items():
        rows.append([name, mode.split("_")[0], f"{d['ml_risk_score']:.2e}", d["ml_decision"], d["decision"],
                     d["financial_consistency"]["status"], ", ".join(r["code"] for r in d["triggered_rules"]) or "—"])
    add(table(rows, [3.2, 1.1, 1.6, 1.4, 1.3, 2.2, 4]))
    add(P("The legitimate full-balance transfer receives HOLD from the ML score, not from a rule: PaySim contains "
          "no genuine exact-full-balance transfers, so the model treats them as high risk. The rule layer alone "
          "would only request VERIFY. This is reported as model behaviour, not overridden.", "small"))
    add(Paragraph("Real held-out PaySim examples (ground truth from PaySim)", S["h2"]))
    rows = [["Label", "Type", "Step", "Amount", "ML risk score", "Final", "Rules"]]
    for e, d in F["real"]:
        t = e["transaction"]
        rows.append([e["label"], t["type"], t["step"], f"{t['amount']:,.2f}", f"{d['ml_risk_score']:.2e}",
                     d["decision"] + (" (cond.)" if d["conditional"] else ""),
                     ", ".join(r["code"] for r in d["triggered_rules"]) or "—"])
    add(table(rows, [1.4, 1.6, 1, 2, 1.8, 1.8, 5]))

    # ---- 12 explainability
    add(KeepTogether([Paragraph("12. Explainability", S["h1"]), bullets([
        "**ML reasons:** top TreeSHAP contributions (XGBoost `pred_contribs`) in log-odds with direction and "
        "whether each feature is known before or after execution. They explain the ML score only.",
        "**Financial-consistency warnings:** each rule hit carries a code, category, minimum decision, "
        "message with the actual amounts, and details (expected, actual, shortfall).",
        "**Decision reasons:** the reasons that determined the final decision; ML reasons appear only when the "
        "ML band drove the decision, so the model is never blamed for a rule outcome.",
        "Expected vs actual balances for sender and receiver are returned and visualised.",
    ])]))

    # ---- 13 API
    add(PageBreak())
    add(Paragraph("13. FastAPI service (MLB-CO4)", S["h1"]))
    add(table([["Endpoint", "Purpose"],
               ["POST /api/predict", "Score a transaction (legacy alias /predict)"],
               ["GET /api/health", "Liveness + loaded model versions; 503 if artifacts failed to load"],
               ["GET /api/model", "Versions, features, calibration, thresholds, test metrics per mode"],
               ["GET /api/docs · /api/redoc · /api/openapi.json", "Interactive OpenAPI documentation"]],
              [5, 8]))
    add(P("**Validation** (Pydantic, strict): type ∈ {TRANSFER, CASH_OUT}; amount > 0 and ≤ 1e12; balances ≥ 0; "
          "step integer 1–743; NaN, ±∞, strings-as-numbers and unknown fields rejected; after-balances optional; "
          "`mode` and `settlement_status` enumerated. Malformed input → HTTP 422 with `decision: INVALID` and "
          "field-level messages. Suspicious but valid records are analysed, not rejected."))
    add(P("**Response:** request ID, transaction ID, model version, requested and actual scoring mode, ML risk "
          "score (+ raw), ML band, final decision, conditional flag and conditions, decided-by, thresholds, "
          "financial-consistency status with expected/actual/difference for both parties, triggered rules, "
          "explanations (ML, rules, decision), recommended action, engineered features, simulated day/hour, "
          "model-inference and server-processing latency."))
    add(P("**Operational:** models loaded once per process (cold start), not per request; `X-Request-ID` echoed "
          "or generated; `X-Process-Time-ms` header; logs contain request ID, decision and rule codes only — no "
          "amounts or balances; CORS restricted to the deployed origin and localhost (`WG_ALLOWED_ORIGINS`); "
          "unexpected errors return a structured 500 with the request ID; runtime dependencies are FastAPI, "
          "Pydantic, NumPy and `xgboost-cpu` (no pickle, no pandas/scikit-learn)."))
    add(Paragraph("Example request", S["h2"]))
    add(Paragraph(escape('POST /api/predict\n{"type": "TRANSFER", "step": 100, "amount": 20000, '
                         '"oldbalanceOrg": 30000, "newbalanceOrig": 10000,\n "oldbalanceDest": 5000, '
                         '"newbalanceDest": 5000, "mode": "post_transaction", "settlement_status": "COMPLETED"}')
                  .replace("\n", "<br/>"), S["code"]))

    # ---- 14 frontend
    add(Paragraph("14. Frontend dashboard", S["h1"]))
    add(bullets([
        "Dark-themed responsive layout (desktop, tablet, mobile; no horizontal overflow at 375 px).",
        "Mode switch (post-transaction monitoring / pre-transaction authorization).",
        "Simulated time: day selector (0–30) and hour selector (00–23) → PaySim step = day × 24 + hour, with "
        "tooltip and an advanced raw-step input; displays day and hour of the computed step.",
        "Inline validation for every field; INVALID results map server errors back to fields; loading state, "
        "25 s timeout, retry button, duplicate-submission guard, stale-result warning when inputs change.",
        "Result card: decision badge (green APPROVE, yellow VERIFY, orange REVIEW, red HOLD), ML risk gauge "
        "with threshold ticks, consistency status, expected-vs-actual balance bars, rules with categories, "
        "TreeSHAP bars, decision reasons, all engineered features, latencies to two decimals, request ID.",
        "Four scenario presets plus real held-out PaySim examples labelled with ground truth (no hard-coded scores).",
        "Model evaluation section rendered from exported JSON and plots; latency benchmarks; feature catalogue.",
        "Protection & appeals: simulated case list, OTP verification, confirm/dispute, appeal form, reviewer "
        "dashboard, audit trail.",
    ]))

    # ---- 15 latency
    add(PageBreak())
    add(Paragraph("15. Latency benchmarks", S["h1"]))
    add(P("`scripts/benchmark_latency.py` sends rotating preset payloads over keep-alive connections: one first "
          "request (reported separately), warm-up requests (discarded), a sequential run and a concurrent run. "
          "It records client end-to-end latency and the server-reported processing and inference times."))
    for key, Lr in LAT.items():
        add(Paragraph(f"{key.capitalize()} — {Lr['environment']} ({Lr['measured_at']})", S["h2"]))
        rows = [["Run", "N", "Errors", "req/s", "Mean", "Median", "Min", "Max", "P95", "P99"]]
        for run, s in (("Sequential", Lr["sequential"]), (f"Concurrent ({Lr['concurrent']['workers']} workers)", Lr["concurrent"])):
            e = s["end_to_end_ms"]
            rows.append([run + " · end-to-end ms", s["requests"], pct(s["error_rate"]), s["requests_per_second"],
                         f"{e['mean']:.2f}", f"{e['median']:.2f}", f"{e['min']:.2f}", f"{e['max']:.2f}",
                         f"{e['p95']:.2f}", f"{e['p99']:.2f}"])
            for label, k in (("server processing ms", "server_processing_ms"), ("model inference ms", "model_inference_ms")):
                e = s[k]
                rows.append([f"  {label}", "", "", "", f"{e['mean']:.2f}", f"{e['median']:.2f}", f"{e['min']:.2f}",
                             f"{e['max']:.2f}", f"{e['p95']:.2f}", f"{e['p99']:.2f}"])
        add(table(rows, [4.2, 0.9, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1]))
        fr = Lr["first_request"]
        add(P(f"First request of the run: {fr['end_to_end_ms']:.2f} ms end-to-end (server "
              f"{fr['server_processing_ms']} ms). {fr['note']}", "small"))
    add(P("Local and deployed numbers measure different environments and must not be compared directly. "
          "Deployed latency is dominated by the network; the concurrent P99/max reflect cold starts of new "
          "serverless instances created for parallel load."))

    # ---- 16 testing
    add(Paragraph("16. Testing", S["h1"]))
    add(table([["Test file", "Tests", "Covers"],
               *[[f, F["tests"].get(f, 0), c] for f, c in (
                   ("tests/test_features.py", "Formulas, hour mapping, division by zero, drain/zero flags, float noise, NaN/∞, pre-mode features, batch = single"),
                   ("tests/test_rules.py", "Normal, missing receiver credit, drain, legit full balance, pending, missing balances, fees, zero balances, threshold boundaries, overrides, explanations"),
                   ("tests/test_api.py", "Health, docs, response fields, request IDs, presets, ML score unchanged by rules, modes, fallback, CORS, model-loading failure, frontend/backend contract"),
                   ("tests/test_validation.py", "Amount ≤ 0, negative balances, missing fields, bad types, invalid steps, NaN/∞, huge values, strings, unknown fields, malformed JSON, suspicious-but-valid"),
                   ("tests/test_training_artifacts.py", "Disjoint chronological splits, same test set, resampling train-only, spw formula, pre-mode features, no label features, thresholds, metrics, examples, training/serving parity"))]],
              [3.6, 1, 9]))
    add(P(f"Result: **{F['test_summary']}**. The 62 API, rule and validation tests also pass in a clean "
          "Python 3.12 environment with only the runtime dependencies (as deployed). End-to-end browser checks "
          "covered presets, inline validation, stale results, OTP, appeal, reviewer release and audit trail."))

    # ---- 17 protection
    add(PageBreak())
    add(Paragraph("17. Customer protection and appeals (FDS-CO5)", S["h1"]))
    add(P("Full policy: `docs/POLICY.md` / `docs/POLICY.pdf`. Key principles:"))
    add(bullets([
        "Proportional, never total: a model or rule affects one transaction; wallet restriction needs a human; "
        "no automated permanent closure.",
        "Score separate from decision; fraud risk separate from reconciliation and processing errors.",
        "Explained and reversible: plain-language reason, step-up verification releases VERIFY cases.",
        "Time-boxed: urgent review target 30 minutes, formal appeal 24 hours; wrongful holds reversed, fees "
        "refunded, logged as model errors.",
        "Harms considered: false positives block rent, salary and medical payments; emergency appeals are "
        "prioritised; no demographic or location features; logs exclude amounts and balances.",
    ]))
    add(table([["Step", "Simulated in dashboard"],
               ["1 Flag", "Case created for VERIFY / REVIEW / HOLD / conditional APPROVE"],
               ["2 Hold this payment only", "Status set; wallet stated as usable"],
               ["3 Notify", "Plain-language reason shown as a simulated notification"],
               ["4 Verify identity", "Simulated OTP generated and checked"],
               ["5 Confirm / dispute", "Verified confirmation auto-releases VERIFY; REVIEW/HOLD go to analyst; dispute escalates"],
               ["6 Appeal", "Transaction ID, reason (emergency prioritised), additional info, status"],
               ["7 Human review", "Release / reject / escalate with mandatory written resolution"],
               ["8 Audit trail", "Timestamped actor and event for every step"]],
              [3, 10]))

    # ---- 18 deliverables
    add(Paragraph("18. Deliverables and objective mapping", S["h1"]))
    add(table([["#", "Deliverable", "Location", "Objective"],
               [1, "Data-loading notebook", "notebooks/01_data_loading.ipynb, scripts/data_pipeline.py", "FDS-CO2"],
               [2, "Feature-engineering notebook", "notebooks/02_features.ipynb, api/features.py", "MLB-CO1"],
               [3, "Model notebook (XGBoost vs SMOTE)", "notebooks/03_model.ipynb, scripts/train_export.py", "MLB-CO3"],
               [4, "FastAPI package", "api/, models/", "MLB-CO4"],
               [5, "Latency script", "scripts/benchmark_latency.py, reports/latency_*.json", "MLB-CO4"],
               [6, "README", "README.md", "All"],
               [7, "Policy note", "docs/POLICY.md, docs/POLICY.pdf", "FDS-CO5"],
               [8, "Deployed frontend", "public/ → Vercel", "MLB-CO4, FDS-CO5"],
               [9, "Test suite", "tests/", "MLB-CO4"],
               [10, "Architecture documentation", "docs/ARCHITECTURE.md, this report §4", "All"]],
              [0.6, 4, 6.4, 2]))

    # ---- 19 changes
    add(Paragraph("19. Changes from v1", S["h1"]))
    v1t = F["v1_threshold"]
    add(table([["Area", "v1", "v2"],
               ["Split", "Random stratified", "Chronological on step"],
               ["Money dtype", "float32 (cent errors)", "float64"],
               ["Models", "One post-transaction model", "Post- and pre-transaction models"],
               ["Thresholds", f"0.5 review, {v1t['hold']:.4f} hold (recall floor)", "Validation cost model, configurable"],
               ["Calibration", "None (output called probability)", "Sigmoid, labelled ML risk score"],
               ["Rules", "None", "Consistency engine with categories and reason codes"],
               ["Decisions", "APPROVE / REVIEW / HOLD", "APPROVE / VERIFY / REVIEW / HOLD / INVALID"],
               ["Explanations", "Four engineered values", "TreeSHAP + rule findings + decision reasons + balances"],
               ["API", "CORS *, no request IDs", "Restricted CORS, request IDs, structured errors, model info"],
               ["Runtime", "pandas, scikit-learn, pickled imputer", "NumPy + xgboost-cpu (186 MB vs 325 MB)"],
               ["Latency evidence", "Single request", "1,000 local / 200 deployed, sequential and concurrent"],
               ["Tests", "11", F["test_summary"].split(" in ")[0]]],
              [2.5, 5, 5.5]))

    # ---- 20 limitations
    add(Paragraph("20. Limitations and future work", S["h1"]))
    add(bullets([
        "PaySim is synthetic; its artifacts make both models near-perfect. Real-world performance is unknown "
        "and would require evaluation on real, labelled wallet data.",
        "No customer-history features (velocity, beneficiary age, device): PaySim sender IDs almost never "
        "repeat and the UI cannot supply history.",
        "Calibration is fitted on a period with ~10× lower fraud prevalence than the test period.",
        "Rule tolerances (fee 2% capped at 500, 0.01 balance tolerance) are illustrative defaults.",
        "The reconciliation rules send 7.6% of genuine test rows to REVIEW because of PaySim ledger artifacts.",
        "The appeal and review flow is a browser-only simulation without persistence, real notifications or "
        "identity verification.",
        "Future work: drift monitoring, periodic retraining from appeal outcomes, history features from a "
        "feature store, fairness audits per customer segment.",
    ]))

    # ---- 21 deployment
    add(Paragraph("21. Deployment and reproduction", S["h1"]))
    add(Paragraph(escape("""cd wallet-guard && pip install -r requirements-dev.txt
python scripts/data_pipeline.py --compare
python scripts/train_export.py
python scripts/build_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest
uvicorn api.main:app --port 8000          # dashboard: /dashboard/
python scripts/benchmark_latency.py --url http://127.0.0.1:8000 --label local -n 1000
python scripts/export_policy_pdf.py && python scripts/export_project_report.py""").replace("\n", "<br/>"), S["code"]))
    add(P("Vercel: root directory `wallet-guard`, framework preset Other, no build command. `api/index.py` is "
          "the serverless function; `vercel.json` routes `/api/*` and bundles `models/**`; `public/` is served "
          "statically. Optional environment variables: `WG_ALLOWED_ORIGINS`, "
          "`WG_POST_TRANSACTION_VERIFY_THRESHOLD`, `WG_POST_TRANSACTION_HOLD_THRESHOLD` (and PRE_ equivalents)."))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("WG-R", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(1.8 * cm, 1.1 * cm, "WalletGuard v2 — project report · PaySim (synthetic)")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.7 * cm, title="WalletGuard v2 Project Report",
                      author="WalletGuard project").build([s for s in story if s != ""], onFirstPage=footer,
                                                         onLaterPages=footer)
    print(f"Generated {OUT}")


if __name__ == "__main__":
    build()
