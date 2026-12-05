"""Export generated Turkmen question sets to DOCX, CSV, and JSON."""
from __future__ import annotations

import csv
import io
import json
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
