"""Render docs/POLICY.md as the submission PDF."""

from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "POLICY.md"
DESTINATION = ROOT / "docs" / "POLICY.pdf"


def _register_fonts() -> None:
    for name, weight, style in (
        ("WalletGuard", "normal", "normal"),
        ("WalletGuard-Bold", "bold", "normal"),
        ("WalletGuard-Italic", "normal", "italic"),
        ("WalletGuard-BoldItalic", "bold", "italic"),
    ):
        font_path = font_manager.findfont(
            font_manager.FontProperties(
                family="DejaVu Sans", weight=weight, style=style
            ),
            fallback_to_default=False,
        )
        pdfmetrics.registerFont(TTFont(name, font_path))
    pdfmetrics.registerFontFamily(
        "WalletGuard",
        normal="WalletGuard",
        bold="WalletGuard-Bold",
        italic="WalletGuard-Italic",
        boldItalic="WalletGuard-BoldItalic",
    )


def _inline_markup(text: str) -> str:
    result = escape(text)
    result = re.sub(r"`([^`]+)`", r'<font color="#334155">\1</font>', result)
    result = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", result)
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", result)


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _is_table_separator(line: str) -> bool:
    cells = _table_cells(line)
    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell) for cell in cells
    )


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "WalletGuardTitle",
            parent=base["Title"],
            fontName="WalletGuard-Bold",
            fontSize=20,
            leading=26,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=18,
        ),
        "heading": ParagraphStyle(
            "WalletGuardHeading",
            parent=base["Heading2"],
            fontName="WalletGuard-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=11,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "WalletGuardBody",
            parent=base["BodyText"],
            fontName="WalletGuard",
            fontSize=9.2,
            leading=13.3,
            spaceAfter=7,
            allowWidows=0,
            allowOrphans=0,
        ),
        "table_header": ParagraphStyle(
            "WalletGuardTableHeader",
            parent=base["BodyText"],
            fontName="WalletGuard-Bold",
            fontSize=8.3,
            leading=10.5,
            textColor=colors.white,
        ),
        "table_cell": ParagraphStyle(
            "WalletGuardTableCell",
            parent=base["BodyText"],
            fontName="WalletGuard",
            fontSize=8.3,
            leading=10.5,
        ),
    }


def _markdown_story(markdown: str, styles) -> list:
    lines = markdown.splitlines()
    story = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(_inline_markup(line[2:]), styles["title"]))
            index += 1
            continue
        if line.startswith("## "):
            story.append(Paragraph(_inline_markup(line[3:]), styles["heading"]))
            index += 1
            continue
        if (
            index + 1 < len(lines)
            and "|" in line
            and _is_table_separator(lines[index + 1].strip())
        ):
            header = _table_cells(line)
            rows = [
                [
                    Paragraph(_inline_markup(cell), styles["table_header"])
                    for cell in header
                ]
            ]
            index += 2
            while index < len(lines) and "|" in lines[index]:
                cells = _table_cells(lines[index])
                if len(cells) != len(header):
                    raise ValueError(f"Table row has unexpected column count: {lines[index]}")
                rows.append(
                    [
                        Paragraph(_inline_markup(cell), styles["table_cell"])
                        for cell in cells
                    ]
                )
                index += 1
            widths = [468 / len(header)] * len(header)
            table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BCC7D5")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F9")]),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.extend([table, Spacer(1, 8)])
            continue
        if re.match(r"^\d+\.\s+", line) or re.match(r"^[-*]\s+", line):
            numbered = bool(re.match(r"^\d+\.\s+", line))
            items = []
            while index < len(lines):
                current = lines[index].strip()
                match = re.match(r"^(?:\d+\.|[-*])\s+(.*)$", current)
                if not match:
                    break
                items.append(ListItem(Paragraph(_inline_markup(match.group(1)), styles["body"])))
                index += 1
            story.append(
                ListFlowable(
                    items,
                    bulletType="1" if numbered else "bullet",
                    start="1",
                    leftIndent=20,
                    bulletFontName="WalletGuard",
                    bulletFontSize=8,
                    spaceAfter=6,
                )
            )
            continue
        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            following = lines[index].strip()
            if (
                not following
                or following.startswith(("# ", "## "))
                or (index + 1 < len(lines) and _is_table_separator(lines[index + 1].strip()))
                or re.match(r"^(?:\d+\.|[-*])\s+", following)
            ):
                break
            paragraph_lines.append(following)
            index += 1
        story.append(
            Paragraph(_inline_markup(" ".join(paragraph_lines)), styles["body"])
        )
    return story


def _draw_footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("WalletGuard", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(document.leftMargin, 24, "WalletGuard | Customer-Protection Policy")
    canvas.drawRightString(letter[0] - document.rightMargin, 24, f"Page {document.page}")
    canvas.restoreState()


def export_policy_pdf() -> Path:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Policy source not found: {SOURCE}")
    _register_fonts()
    document = SimpleDocTemplate(
        str(DESTINATION),
        pagesize=letter,
        rightMargin=58,
        leftMargin=58,
        topMargin=54,
        bottomMargin=44,
        title="WalletGuard Customer-Protection Policy",
        author="WalletGuard",
    )
    document.build(
        _markdown_story(SOURCE.read_text(encoding="utf-8"), _styles()),
        onFirstPage=_draw_footer,
        onLaterPages=_draw_footer,
    )
    return DESTINATION


if __name__ == "__main__":
    print(f"Generated {export_policy_pdf()}")
