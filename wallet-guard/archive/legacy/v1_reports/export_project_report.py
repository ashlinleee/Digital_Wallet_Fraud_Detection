"""Build a submission PDF from the project's executed reports and figures."""

from __future__ import annotations

import json
import re
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "WalletGuard_Project_Report.pdf"
NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#2F75B5")
PALE_BLUE = colors.HexColor("#EAF1F8")
GRID = colors.HexColor("#CBD5E1")
TEXT = colors.HexColor("#1F2937")
MUTED = colors.HexColor("#64748B")

MODEL_LABELS = {
    "baseline_xgboost": "Baseline XGBoost",
    "raw_scale_pos_weight": "Raw features + class weight",
    "engineered_scale_pos_weight": "Engineered features + class weight",
    "engineered_smote": "Engineered features + SMOTE",
    "engineered_scale_pos_weight_validation_threshold": "Engineered + class weight (hold cutoff)",
}


def _register_fonts() -> None:
    for name, weight, style in (
        ("WalletGuard", "normal", "normal"),
        ("WalletGuard-Bold", "bold", "normal"),
        ("WalletGuard-Italic", "normal", "italic"),
        ("WalletGuard-BoldItalic", "bold", "italic"),
    ):
        path = font_manager.findfont(
            font_manager.FontProperties(
                family="DejaVu Sans", weight=weight, style=style
            ),
            fallback_to_default=False,
        )
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily(
        "WalletGuard",
        normal="WalletGuard",
        bold="WalletGuard-Bold",
        italic="WalletGuard-Italic",
        boldItalic="WalletGuard-BoldItalic",
    )


def _rich(text: str) -> str:
    result = escape(str(text))
    result = re.sub(r"`([^`]+)`", r'<font color="#334155">\1</font>', result)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", result)


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="WalletGuard-Bold",
            fontSize=25,
            leading=31,
            alignment=TA_CENTER,
            textColor=NAVY,
            spaceAfter=12,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="WalletGuard",
            fontSize=13,
            leading=18,
            alignment=TA_CENTER,
            textColor=MUTED,
            spaceAfter=12,
        ),
        "heading1": ParagraphStyle(
            "ReportHeading1",
            parent=base["Heading1"],
            fontName="WalletGuard-Bold",
            fontSize=16,
            leading=20,
            textColor=NAVY,
            spaceBefore=5,
            spaceAfter=9,
            keepWithNext=True,
        ),
        "heading2": ParagraphStyle(
            "ReportHeading2",
            parent=base["Heading2"],
            fontName="WalletGuard-Bold",
            fontSize=11,
            leading=14,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName="WalletGuard",
            fontSize=9,
            leading=13,
            textColor=TEXT,
            spaceAfter=7,
            allowWidows=0,
            allowOrphans=0,
        ),
        "small": ParagraphStyle(
            "ReportSmall",
            parent=base["BodyText"],
            fontName="WalletGuard",
            fontSize=7.6,
            leading=10,
            textColor=TEXT,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "ReportCaption",
            parent=base["BodyText"],
            fontName="WalletGuard-Italic",
            fontSize=8,
            leading=11,
            alignment=TA_CENTER,
            textColor=MUTED,
            spaceBefore=4,
            spaceAfter=9,
        ),
        "table_header": ParagraphStyle(
            "ReportTableHeader",
            parent=base["BodyText"],
            fontName="WalletGuard-Bold",
            fontSize=7.2,
            leading=9,
            textColor=colors.white,
        ),
        "table_cell": ParagraphStyle(
            "ReportTableCell",
            parent=base["BodyText"],
            fontName="WalletGuard",
            fontSize=7.4,
            leading=9.4,
            textColor=TEXT,
        ),
        "table_cell_small": ParagraphStyle(
            "ReportTableCellSmall",
            parent=base["BodyText"],
            fontName="WalletGuard",
            fontSize=6.4,
            leading=8,
            textColor=TEXT,
        ),
    }


def _p(text: str, styles, style: str = "body") -> Paragraph:
    return Paragraph(_rich(text), styles[style])


def _table(
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    styles,
    small: bool = False,
) -> Table:
    cell_style = styles["table_cell_small"] if small else styles["table_cell"]
    data = [
        [Paragraph(_rich(value), styles["table_header"]) for value in headers]
    ]
    data.extend(
        [[Paragraph(_rich(value), cell_style) for value in row] for row in rows]
    )
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("GRID", (0, 0), (-1, -1), 0.35, GRID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE_BLUE]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _figure(story: list, path: Path, caption: str, width: float, max_height: float) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required report figure is missing: {path}")
    image = Image(str(path))
    scale = min(width / image.imageWidth, max_height / image.imageHeight)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    story.extend([image, _p(caption, _STYLES, "caption")])


def _metric_rows(comparison: pd.DataFrame) -> list[list[str]]:
    rows = []
    for item in comparison.to_dict(orient="records"):
        rows.append(
            [
                MODEL_LABELS[item["model"]],
                f'{item["threshold"]:.4f}',
                f'{item["pr_auc"]:.4f}',
                f'{item["roc_auc"]:.4f}',
                f'{item["precision"]:.2%}',
                f'{item["recall"]:.2%}',
                f'{item["f1"]:.2%}',
                f'{item["accuracy"]:.3%}',
                f'{item["fpr"]:.4%}',
            ]
        )
    return rows


def _confusion_rows(comparison: pd.DataFrame) -> list[list[str]]:
    return [
        [
            MODEL_LABELS[row["model"]],
            f'{int(row["tn"]):,}',
            f'{int(row["fp"]):,}',
            f'{int(row["fn"]):,}',
            f'{int(row["tp"]):,}',
        ]
        for row in comparison.to_dict(orient="records")
    ]


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(document.leftMargin, 34, letter[0] - document.rightMargin, 34)
    canvas.setFont("WalletGuard", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(document.leftMargin, 22, "WalletGuard | Project Report")
    canvas.drawRightString(
        letter[0] - document.rightMargin, 22, f"Page {document.page}"
    )
    canvas.restoreState()


def export_project_report() -> Path:
    inputs = [
        REPORTS / "model_metrics.json",
        REPORTS / "model_comparison.csv",
        REPORTS / "threshold_validation_summary.json",
        REPORTS / "latency_report.csv",
        REPORTS / "notebook_api_consistency.json",
        REPORTS / "error_analysis.md",
        ROOT / "models" / "threshold.json",
        ROOT / "models" / "feature_names.json",
        ROOT / "docs" / "POLICY.md",
        ROOT / "docs" / "POLICY.pdf",
    ]
    missing = [str(path.relative_to(ROOT)) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run the notebooks and finish required evidence before exporting: "
            + ", ".join(missing)
        )

    metrics = json.loads((REPORTS / "model_metrics.json").read_text())
    comparison = pd.read_csv(REPORTS / "model_comparison.csv")
    threshold = json.loads(
        (REPORTS / "threshold_validation_summary.json").read_text()
    )
    latency = pd.read_csv(REPORTS / "latency_report.csv").iloc[0].to_dict()
    consistency = json.loads(
        (REPORTS / "notebook_api_consistency.json").read_text()
    )
    threshold_config = json.loads(
        (ROOT / "models" / "threshold.json").read_text()
    )
    feature_names = json.loads(
        (ROOT / "models" / "feature_names.json").read_text()
    )
    if len(comparison) != 5 or comparison["roc_auc"].isna().any():
        raise ValueError("Model comparison report is incomplete.")
    if feature_names != [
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
    ]:
        raise ValueError("Saved feature order is unexpected; refusing report export.")

    _register_fonts()
    global _STYLES
    _STYLES = _styles()
    styles = _STYLES
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=50,
        bottomMargin=48,
        title="WalletGuard PaySim Fraud Detection Project Report",
        author="WalletGuard",
        subject="Methods, results, model validation, API, and submission evidence",
    )
    content_width = document.width
    story = []

    story.extend(
        [
            Spacer(1, 58),
            _p("WalletGuard", styles, "title"),
            _p("PaySim Transaction-Fraud Detection", styles, "subtitle"),
            _p("Project Implementation and Evaluation Report", styles, "subtitle"),
            Spacer(1, 8),
            _p(
                f"Submission report generated {datetime.now().astimezone().strftime('%B %d, %Y')}",
                styles,
                "caption",
            ),
            Spacer(1, 12),
            _p("Executive summary", styles, "heading1"),
            _p(
                "WalletGuard is an end-to-end fraud-detection project for PaySim "
                "TRANSFER and CASH_OUT transactions. The implemented workflow filters "
                "the source data in chunks, engineers balance-behavior features, "
                "compares four XGBoost training strategies on a shared untouched test "
                "set, exports a selected model and API, and records threshold, "
                "latency, consistency, and customer-protection evidence.",
                styles,
            ),
            _table(
                ["Project measure", "Executed result"],
                [
                    ["Filtered transactions", f'{metrics["rows"]:,}'],
                    ["Fraud cases / prevalence", f'{metrics["frauds"]:,} / {metrics["frauds"] / metrics["rows"]:.4%}'],
                    ["Held-out test rows", f'{int(comparison.iloc[0]["tn"] + comparison.iloc[0]["fp"] + comparison.iloc[0]["fn"] + comparison.iloc[0]["tp"]):,}'],
                    ["Selected model", "Engineered features + scale_pos_weight XGBoost"],
                    ["Test PR-AUC / ROC-AUC", "0.9972 / 0.9988"],
                    ["Selected hold threshold", f'{threshold_config["hold"]:.6f}'],
                    ["API latency p95", f'{latency["p95_latency_ms"]:.3f} ms (200 requests)'],
                ],
                [180, content_width - 180],
                styles,
            ),
            Spacer(1, 10),
            _p(
                "Important evaluation note: the validation-selected threshold met the "
                "99% recall floor on validation (99.03%) but achieved 98.78% recall on "
                "the untouched test set. Results are from synthetic PaySim data and "
                "are not a production performance guarantee.",
                styles,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("1. Project scope and data preparation", styles, "heading1"),
            _p(
                "The goal is transaction-level fraud risk scoring with reversible, "
                "proportionate actions. Only TRANSFER and CASH_OUT are in scope. "
                "Account identifiers and the existing isFlaggedFraud rule output are "
                "excluded from model inputs to avoid memorizing identities or relying "
                "on a pre-existing fraud rule.",
                styles,
            ),
            _p("Data-loading method", styles, "heading2"),
            _p(
                "Notebook 01 reads data/raw/PaySim_dataset.csv in 250,000-row chunks, "
                "uses compact column dtypes, selects only required transaction "
                "columns, filters the two transaction types, and appends each chunk "
                "to data/processed/filtered.parquet. The source CSV was 470.67 MiB. "
                "This avoids retaining the full CSV in memory.",
                styles,
            ),
            _table(
                ["Measure", "Executed value"],
                [
                    ["Source rows", "6,362,620"],
                    ["TRANSFER + CASH_OUT retained", f'{metrics["rows"]:,} (43.54%)'],
                    ["Legitimate / fraud", f'{metrics["rows"] - metrics["frauds"]:,} / {metrics["frauds"]:,}'],
                    ["Fraud prevalence", f'{metrics["frauds"] / metrics["rows"]:.4%}'],
                    ["Majority:minority ratio", "336.3:1"],
                    ["Exact duplicate rows observed", "16 (reported; not silently removed)"],
                    ["100k-row sample memory reduction", "11.63 MB to 6.20 MB (46.73%)"],
                    ["Filtered Parquet size", "55.53 MiB"],
                ],
                [220, content_width - 220],
                styles,
            ),
            Spacer(1, 6),
            _p(
                "Data loading was checked for readable Parquet output, allowed transaction "
                "types, binary labels, nulls, duplicates, and class distribution. The "
                "observed 336:1 imbalance makes accuracy alone an insufficient selection "
                "metric; PR-AUC, precision, recall, and error counts are emphasized.",
                styles,
            ),
        ]
    )
    _figure(
        story,
        REPORTS / "plots" / "class_and_amount_distribution.png",
        "Figure 1. Filtered class balance and transaction-amount distribution.",
        content_width,
        205,
    )
    story.append(PageBreak())

    story.extend(
        [
            _p("2. Feature engineering", styles, "heading1"),
            _p(
                "Notebook 02 calls the same feature-engineering function used by the API, "
                "casts numeric values to float64 before arithmetic, validates finite "
                "values and balance formulas, and writes 2,770,409 rows to "
                "data/processed/features.parquet. Seventeen ordered numeric features "
                "are saved with the model.",
                styles,
            ),
            _table(
                ["Feature family", "Definition"],
                [
                    ["Sender expected balance", "oldbalanceOrg - amount"],
                    ["Sender balance error", "expectedOrigBalance - newbalanceOrig"],
                    ["Destination expected balance", "oldbalanceDest + amount"],
                    ["Destination balance error", "expectedDestBalance - newbalanceDest"],
                    ["Error magnitude / normalization", "Absolute error; absolute error divided by max(starting balance, amount, 1)"],
                    ["Transaction timing", "step modulo 24 (hour feature)"],
                    ["Zero-balance indicators", "Sender or destination starts and ends at zero for a positive amount"],
                    ["Type indicator", "isTransfer = 1 for TRANSFER, otherwise 0"],
                ],
                [170, content_width - 170],
                styles,
            ),
            Spacer(1, 6),
            _p(
                "Feature order: isTransfer, amount, oldbalanceOrg, newbalanceOrig, "
                "oldbalanceDest, newbalanceDest, expectedOrigBalance, origBalanceError, "
                "absOrigBalanceError, origBalanceErrorRatio, expectedDestBalance, "
                "destBalanceError, absDestBalanceError, destBalanceErrorRatio, hour, "
                "origZeroBoth, destZeroBoth. Balance discrepancies are indicators, "
                "not proof of fraud.",
                styles,
                "small",
            ),
        ]
    )
    _figure(
        story,
        REPORTS / "plots" / "balance_errors_by_class.png",
        "Figure 2. Sender and destination balance-error patterns by class.",
        content_width,
        360,
    )
    story.append(PageBreak())

    story.extend(
        [
            _p("3. Training and evaluation protocol", styles, "heading1"),
            _p(
                "The data is split with stratification and random_state=42. Twenty "
                "percent is held out as the final untouched test set; 18.75% of the "
                "remaining 80% is validation (15% of the full filtered data), leaving "
                "65% as the initial training partition. Validation and test retain "
                "natural prevalence. To bound training cost, the majority training "
                "class is capped at 200,000 rows and all fraud examples are retained, "
                "giving 205,338 training rows and scale_pos_weight=37.4672. This "
                "sampling constraint applies to all model comparisons.",
                styles,
            ),
            _p("Compared approaches", styles, "heading2"),
            _p(
                "1) Baseline XGBoost on six raw numeric/type inputs with no class "
                "weight; 2) raw features with scale_pos_weight; 3) 17 engineered "
                "features with scale_pos_weight; and 4) engineered features with "
                "SMOTE. SMOTE is applied only to the training data. Each model uses "
                "median imputation learned on its training data. XGBoost uses 150 "
                "estimators, max_depth=5, learning_rate=0.1, subsample=0.9, "
                "colsample_bytree=0.9, histogram tree method, and seed 42.",
                styles,
            ),
            _p(
                "All four models share the same untouched 554,082-row test set. "
                "Threshold 0.50 results are reported for each model; an additional "
                "row applies the selected validation hold threshold to the engineered "
                "weighted model. PR-AUC is the primary ranking metric because fraud "
                "prevalence is approximately 0.30%.",
                styles,
            ),
            PageBreak(),
            _p("4. Model comparison results", styles, "heading1"),
            _p(
                "Metrics below are computed from the executed model run. AUC values "
                "are threshold-independent; the remaining classification metrics "
                "use the cutoff shown. FPR is the percentage of legitimate "
                "transactions classified positive.",
                styles,
            ),
        ]
    )
    story.append(
        _table(
            ["Model", "Cutoff", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "FPR"],
            _metric_rows(comparison),
            [104, 42, 48, 48, 58, 50, 42, 56, 56],
            styles,
            small=True,
        )
    )
    story.extend(
        [
            Spacer(1, 9),
            _p("Confusion counts (TN / FP / FN / TP)", styles, "heading2"),
            _table(
                ["Model / operating point", "TN", "FP", "FN", "TP"],
                _confusion_rows(comparison),
                [190, 78.5, 78.5, 78.5, 78.5],
                styles,
            ),
            Spacer(1, 8),
            _p(
                "At 0.50, engineered + class-weighted XGBoost gives PR-AUC 0.9972, "
                "99.70% recall, 95.01% precision, and 86 false positives. SMOTE has "
                "the highest PR-AUC (0.9976) and recall (99.76%) at 0.50, with 88 "
                "false positives. The deployed weighted model is selected for API "
                "consistency and the validation-selected operating threshold; the "
                "SMOTE result remains a comparison, not the deployed artifact.",
                styles,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("5. Ranking curves and feature evidence", styles, "heading1"),
            _p(
                "The plotted curves are generated from held-out test probabilities "
                "for the baseline, raw weighted, engineered weighted, and SMOTE "
                "models. ROC-AUC complements PR-AUC but does not replace precision/"
                "recall review under severe class imbalance.",
                styles,
            ),
        ]
    )
    _figure(
        story,
        REPORTS / "plots" / "precision_recall_curves.png",
        "Figure 3. Precision-recall curves on the untouched test set.",
        content_width,
        420,
    )
    story.append(PageBreak())
    story.append(_p("ROC curves", styles, "heading1"))
    _figure(
        story,
        REPORTS / "plots" / "roc_curves.png",
        "Figure 4. Receiver operating characteristic curves on the untouched test set.",
        content_width,
        420,
    )
    story.append(PageBreak())
    story.extend(
        [
            _p("Feature importance and selected operating point", styles, "heading1"),
        ]
    )
    _figure(
        story,
        REPORTS / "plots" / "feature_importance.png",
        "Figure 5. XGBoost feature importance for the selected engineered weighted model.",
        content_width,
        340,
    )
    _figure(
        story,
        REPORTS
        / "confusion_matrices"
        / "engineered_scale_pos_weight_validation_threshold.png",
        "Figure 6. Confusion matrix on the test set at the validation-selected hold threshold.",
        content_width * 0.78,
        280,
    )
    story.append(PageBreak())

    validation_metrics = threshold["validation_metrics"]
    test_operating = comparison.loc[
        comparison["model"] == "engineered_scale_pos_weight_validation_threshold"
    ].iloc[0]
    story.extend(
        [
            _p("6. Threshold selection and error analysis", styles, "heading1"),
            _p(
                "The threshold search selects the highest validation threshold meeting "
                "a 99% recall floor, with F1 fallback if no candidate qualifies. "
                f"The selected threshold is {threshold['selected_threshold']:.6f}. "
                "Threshold selection uses validation predictions only; final "
                "generalization is measured on the untouched test set.",
                styles,
            ),
            _table(
                ["Measure", "Validation at selected cutoff", "Test at selected cutoff"],
                [
                    ["Precision", f'{validation_metrics["precision"]:.2%}', f'{test_operating["precision"]:.2%}'],
                    ["Recall", f'{validation_metrics["recall"]:.2%}', f'{test_operating["recall"]:.2%}'],
                    ["F1", f'{validation_metrics["f1"]:.2%}', f'{test_operating["f1"]:.2%}'],
                    ["FPR", f'{validation_metrics["fpr"]:.4%}', f'{test_operating["fpr"]:.4%}'],
                    ["ROC-AUC", f'{validation_metrics["roc_auc"]:.4f}', f'{test_operating["roc_auc"]:.4f}'],
                    ["TN / FP / FN / TP", "414,308 / 22 / 12 / 1,220", "552,417 / 22 / 20 / 1,623"],
                ],
                [150, 177, content_width - 327],
                styles,
            ),
            Spacer(1, 8),
            _p(
                "On validation, recall was 99.03%, meeting the floor. On test, recall "
                "was 98.78%, below target: a 0.25 percentage-point drop. At the 0.50 "
                "review boundary, 86 legitimate transactions were flagged and 5 "
                "frauds fell below the boundary. At the 0.999127 high-risk hold "
                "boundary, 22 legitimate transactions were held and 20 frauds fell "
                "below the hold threshold; 15 of those were still in the review band "
                "and 5 were below 0.50 and would be approved.",
                styles,
            ),
            _p(
                "Increasing the threshold reduces high-band false holds from 86 to "
                "22 but increases frauds below the selected threshold from 5 to 20. "
                "This is a risk trade-off, not evidence that a score proves fraud. "
                "The API holds a single transaction only; it does not freeze a wallet.",
                styles,
            ),
            _p(
                "See reports/error_analysis.md, reports/threshold_validation.csv, "
                "reports/threshold_validation_summary.json, and the per-model "
                "confusion-matrix CSV/PNG outputs for the detailed evidence.",
                styles,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("7. API, model artifacts, and consistency", styles, "heading1"),
            _p(
                "FastAPI loads the exported XGBoost JSON model and fitted median "
                "imputer. A saved feature-order check prevents the API schema from "
                "silently drifting from training. Inputs are validated for supported "
                "transaction types, required nonnegative numeric fields, and finite "
                "amounts. Invalid requests receive HTTP 422.",
                styles,
            ),
            _table(
                ["Artifact / route", "Purpose"],
                [
                    ["models/xgboost_model.json", "Selected engineered scale_pos_weight XGBoost model"],
                    ["models/preprocessing.joblib", "Fitted median imputer"],
                    ["models/feature_names.json", "Ordered 17-feature contract"],
                    ["models/threshold.json", "Review (0.50) and selected hold thresholds"],
                    ["POST /predict and /api/predict", "Transaction scoring and risk action"],
                    ["GET /health and /api/health", "Model/API readiness"],
                    ["GET /dashboard/", "Local results dashboard"],
                ],
                [180, content_width - 180],
                styles,
            ),
            Spacer(1, 8),
            _p("Notebook/API prediction consistency", styles, "heading2"),
            _p(
                f"On a fixed held-out row (index {consistency['test_row_index']:,}), "
                f"feature order matched: {consistency['feature_order_matches']}; "
                f"feature values matched: {consistency['feature_values_match']}; "
                f"notebook and API probability: "
                f"{consistency['notebook_probability']:.15f}; absolute difference: "
                f"{consistency['absolute_probability_difference']:.1f}.",
                styles,
            ),
            _p(
                "Automated verification: 11 tests passed in the final run. Coverage "
                "includes API health/dashboard and prediction responses, validation "
                "errors, documented feature formulas, direct-model/API score "
                "agreement, float32 input consistency, saved threshold evidence, "
                "and ROC-AUC report/plot generation.",
                styles,
            ),
            _p("Measured API latency", styles, "heading2"),
            _table(
                ["Requests", "Success / failures", "Average", "Median", "p95", "Min / max"],
                [[
                    f'{int(latency["requests_attempted"])}',
                    f'{int(latency["successful_requests"])} / {int(latency["failed_requests"])}',
                    f'{latency["average_latency_ms"]:.3f} ms',
                    f'{latency["median_latency_ms"]:.3f} ms',
                    f'{latency["p95_latency_ms"]:.3f} ms',
                    f'{latency["minimum_latency_ms"]:.3f} / {latency["maximum_latency_ms"]:.3f} ms',
                ]],
                [65, 87, 72, 72, 65, content_width - 361],
                styles,
                small=True,
            ),
            _p(
                "Latency is client-observed on localhost and includes request handling; "
                "it is not a production network or load-test guarantee. The raw "
                "measurements are retained in reports/latency_report.csv.",
                styles,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("8. Customer protection, limitations, and reproducibility", styles, "heading1"),
            _p(
                "The customer-protection policy requires proportional, reversible "
                "actions, clear notice, time-bounded review, step-up verification, "
                "human review, appeal, and monitoring of false-positive rates. "
                "The source policy and submission PDF are docs/POLICY.md and "
                "docs/POLICY.pdf. A regeneration command is provided by "
                "scripts/export_policy_pdf.py.",
                styles,
            ),
            _p("Limitations", styles, "heading2"),
            _p(
                "PaySim is synthetic and may not represent a real provider's users, "
                "balances, fraud mix, or transaction patterns. The model was trained "
                "on a capped majority-class sample and evaluated with a random "
                "stratified split rather than a future-time holdout. The test-set "
                "recall shortfall at the selected threshold shows that validation "
                "targets may not transfer exactly. Production use requires external "
                "validation, drift and segment monitoring, calibrated customer "
                "remedies, and human governance.",
                styles,
            ),
            _p("Reproducing the submission", styles, "heading2"),
            _p(
                "Use Python 3.11, install requirements.txt, put the source CSV at "
                "data/raw/PaySim_dataset.csv, run notebooks 01, 02, and 03 in order, "
                "run pytest -q, and start the API with uvicorn api.main:app. "
                "Generate this PDF with python scripts/export_project_report.py. "
                "The execution instructions and environment notes are in README.md.",
                styles,
            ),
            _p("Project evidence included", styles, "heading2"),
            _p(
                "The final folder contains executed notebooks; raw and processed "
                "data; model, preprocessing, feature-order, and threshold artifacts; "
                "model comparison and threshold reports; confusion matrices; PR, ROC, "
                "feature, and data plots; latency and notebook/API consistency "
                "evidence; browser screenshots; API and validation tests; policy "
                "source/PDF; and an archive that preserves superseded artifacts "
                "outside the active pipeline.",
                styles,
            ),
            _p(
                "Primary references: README.md; reports/model_comparison.csv; "
                "reports/error_analysis.md; reports/threshold_validation.csv; "
                "reports/latency_report.csv; reports/notebook_api_consistency.json; "
                "docs/POLICY.md.",
                styles,
                "small",
            ),
        ]
    )

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return OUTPUT


if __name__ == "__main__":
    print(f"Generated {export_project_report()}")
