"""Export generated Turkmen question sets to DOCX, PDF, CSV, and JSON."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

from django.conf import settings
from docx import Document
from docx.shared import Pt


def export_to_json(question_set) -> str:
    questions = []
    for q in question_set.questions.filter(is_approved=True):
        questions.append(
            {
                "order": q.order,
                "type": q.question_type,
                "bloom_level": q.bloom_level,
                "difficulty": q.difficulty,
                "question": q.question_text,
                "options": q.options,
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
                "source_evidence": q.source_evidence,
                "is_grounded": q.is_grounded,
                "quality_score": q.quality_score,
            }
        )

    payload = {
        "title": question_set.title,
        "document_title": question_set.document.title,
        "strategy": question_set.strategy,
        "engine": "Türkmen QG Model",
        "avg_quality_score": question_set.avg_quality_score,
        "grounded_percent": question_set.grounded_percent,
        "questions": questions,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_to_csv(question_set) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "Order",
            "Type",
            "Bloom Level",
            "Difficulty",
            "Question",
            "Option A",
            "Option B",
            "Option C",
            "Option D",
            "Correct Answer",
            "Explanation",
            "Source Evidence",
            "Quality Score",
        ]
    )
    for q in question_set.questions.filter(is_approved=True):
        opts = list(q.options or [])
        opts += [""] * (4 - len(opts))
        writer.writerow(
            [
                q.order,
                q.question_type,
                q.bloom_level,
                q.difficulty,
                q.question_text,
                opts[0],
                opts[1],
                opts[2],
                opts[3],
                q.correct_answer,
                q.explanation,
                q.source_evidence,
                q.quality_score,
            ]
        )
    return buffer.getvalue()


def export_to_docx(question_set) -> bytes:
    doc = Document()
    title = doc.add_heading(question_set.title, level=1)
    title.runs[0].font.size = Pt(16)

    meta = doc.add_paragraph()
    meta.add_run(f"Çeşme / Source: {question_set.document.title}\n").bold = True
    meta.add_run(
        f"Strategiýa: {question_set.get_strategy_display()} | "
        f"Ortaça hil: {question_set.avg_quality_score}/100"
    )

    doc.add_heading("Soraglar / Questions", level=2)
    approved = list(question_set.questions.filter(is_approved=True))

    letters = ["A", "B", "C", "D"]
    for idx, q in enumerate(approved, start=1):
        p = doc.add_paragraph()
        p.add_run(
            f"{idx}. [{q.get_question_type_display()} | {q.bloom_level.title()}] "
        ).bold = True
        p.add_run(q.question_text)

        if q.options:
            for opt_i, opt in enumerate(q.options):
                prefix = letters[opt_i] if opt_i < len(letters) else str(opt_i + 1)
                doc.add_paragraph(f"   {prefix}) {opt}")

    doc.add_page_break()
    doc.add_heading("Jogaplar we düşündirişler / Answer Key", level=2)
    for idx, q in enumerate(approved, start=1):
        p = doc.add_paragraph()
        p.add_run(f"{idx}. Jogap: ").bold = True
        p.add_run(q.correct_answer)
        if q.explanation:
            p.add_run(f"\n   Düşündiriş: {q.explanation}")
        if q.source_evidence:
            p.add_run(f"\n   Çeşme delili: «{q.source_evidence}»")

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def _register_pdf_fonts() -> tuple[str, str]:
    """Register a Unicode TrueType font supporting all Turkmen characters (ä, ç, ň, ö, ş, ü, ý, ž)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "TurkmenSans" in pdfmetrics.getRegisteredFontNames():
        bold_name = "TurkmenSans-Bold" if "TurkmenSans-Bold" in pdfmetrics.getRegisteredFontNames() else "TurkmenSans"
        return "TurkmenSans", bold_name

    fonts_dir = Path(settings.BASE_DIR) / "static" / "fonts"
    candidates = [
        (fonts_dir / "DejaVuSans.ttf", fonts_dir / "DejaVuSans-Bold.ttf"),
        (fonts_dir / "NotoSans.ttf", fonts_dir / "NotoSans.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/System/Library/Fonts/Supplemental/Arial.ttf"), Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")),
    ]
    for regular_path, bold_path in candidates:
        if regular_path.exists():
            try:
                pdfmetrics.registerFont(TTFont("TurkmenSans", str(regular_path)))
                if bold_path.exists() and bold_path != regular_path:
                    pdfmetrics.registerFont(TTFont("TurkmenSans-Bold", str(bold_path)))
                    return "TurkmenSans", "TurkmenSans-Bold"
                return "TurkmenSans", "TurkmenSans"
            except Exception:
                continue

    return "Helvetica", "Helvetica-Bold"


def export_to_pdf(question_set) -> bytes:
    """Export approved Turkmen questions and answer key as a formatted A4 PDF."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    regular_font, bold_font = _register_pdf_fonts()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title=question_set.title,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TmTitle",
        parent=styles["Heading1"],
        fontName=bold_font,
        fontSize=16,
        leading=21,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "TmMeta",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "TmH2",
        parent=styles["Heading2"],
        fontName=bold_font,
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#0f766e"),
        spaceBefore=8,
        spaceAfter=10,
    )
    q_style = ParagraphStyle(
        "TmQuestion",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=10.5,
        leading=15,
        spaceBefore=6,
        spaceAfter=3,
    )
    opt_style = ParagraphStyle(
        "TmOption",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=10,
        leading=14,
        leftIndent=16,
        spaceAfter=2,
    )
    note_style = ParagraphStyle(
        "TmNote",
        parent=styles["Normal"],
        fontName=regular_font,
        fontSize=9.5,
        leading=13.5,
        leftIndent=14,
        textColor=colors.HexColor("#334155"),
        spaceAfter=4,
    )

    story = []
    story.append(Paragraph(escape(question_set.title), title_style))
    meta_html = (
        f"<b>Çeşme / Source:</b> {escape(question_set.document.title)}<br/>"
        f"<b>Strategiýa:</b> {escape(question_set.get_strategy_display())} &nbsp;|&nbsp; "
        f"<b>Ortaça hil:</b> {question_set.avg_quality_score}/100"
    )
    story.append(Paragraph(meta_html, meta_style))
    story.append(Paragraph("Soraglar / Questions", h2_style))

    approved = list(question_set.questions.filter(is_approved=True))
    letters = ["A", "B", "C", "D"]
    for idx, q in enumerate(approved, start=1):
        header = f"<b>{idx}. [{escape(q.get_question_type_display())} | {escape(q.bloom_level.title())}]</b> "
        story.append(Paragraph(header + escape(q.question_text), q_style))
        if q.options:
            for opt_i, opt in enumerate(q.options):
                prefix = letters[opt_i] if opt_i < len(letters) else str(opt_i + 1)
                story.append(Paragraph(f"{prefix}) {escape(str(opt))}", opt_style))
        story.append(Spacer(1, 4))

    story.append(PageBreak())
    story.append(Paragraph("Jogaplar we düşündirişler / Answer Key", h2_style))
    for idx, q in enumerate(approved, start=1):
        story.append(
            Paragraph(f"<b>{idx}. Jogap:</b> {escape(q.correct_answer)}", q_style)
        )
        if q.explanation:
            story.append(
                Paragraph(f"<b>Düşündiriş:</b> {escape(q.explanation)}", note_style)
            )
        if q.source_evidence:
            story.append(
                Paragraph(f"<b>Çeşme delili:</b> «{escape(q.source_evidence)}»", note_style)
            )

    doc.build(story)
    return buf.getvalue()
