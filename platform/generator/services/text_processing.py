"""Turkmen text normalization, document extraction, and grounding verification."""
from __future__ import annotations

import io
import re
from typing import Dict, List, Tuple

TURKMEN_SPECIAL_CHARS = set("äçňöşüýžÄÇŇÖŞÜÝŽ")


def normalize_turkmen_text(text: str) -> str:
    """Clean whitespace while preserving Turkmen Latin diacritics."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> List[str]:
    """Split Turkmen text into sentences."""
    cleaned = normalize_turkmen_text(text)
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?…])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


def analyze_text_stats(text: str) -> Dict[str, object]:
    """Return basic linguistic and readability statistics for a Turkmen text."""
    cleaned = normalize_turkmen_text(text)
    words = re.findall(r"\b\w+\b", cleaned, flags=re.UNICODE)
    sentences = split_sentences(cleaned)
    word_count = len(words)
    sentence_count = len(sentences)
    avg_word_len = round(sum(len(w) for w in words) / word_count, 2) if word_count else 0.0
    avg_sent_len = round(word_count / sentence_count, 1) if sentence_count else 0.0
    special_count = sum(1 for ch in cleaned if ch in TURKMEN_SPECIAL_CHARS)
    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    special_ratio = round((special_count / alpha_count) * 100, 1) if alpha_count else 0.0

    return {
        "char_count": len(cleaned),
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": avg_word_len,
        "avg_sentence_length": avg_sent_len,
        "turkmen_diacritic_percent": special_ratio,
    }


def _normalize_for_match(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower(), flags=re.UNICODE).strip()


def check_evidence_grounding(source_text: str, evidence_quote: str) -> Tuple[bool, float]:
    """Check whether an evidence quote is faithfully grounded in the source text.

    Returns (is_grounded, overlap_score_0_to_1).
    """
    if not source_text or not evidence_quote:
        return False, 0.0

    norm_source = _normalize_for_match(source_text)
    norm_quote = _normalize_for_match(evidence_quote)
    if not norm_quote:
        return False, 0.0

    if norm_quote in norm_source:
        return True, 1.0

    quote_tokens = [t for t in norm_quote.split() if len(t) > 1]
    if not quote_tokens:
        return False, 0.0

    source_tokens = set(norm_source.split())
    matched = sum(1 for t in quote_tokens if t in source_tokens)
    overlap = round(matched / len(quote_tokens), 3)
    return overlap >= 0.65, overlap


def extract_text_from_upload(uploaded_file) -> Tuple[str, str]:
    """Extract plain text from uploaded .txt, .docx, or .pdf file.

    Returns (extracted_text, detected_source_type).
    """
    name = (getattr(uploaded_file, "name", "") or "").lower()
    raw_bytes = uploaded_file.read()

    if name.endswith(".txt"):
        for encoding in ("utf-8", "utf-8-sig", "cp1254", "latin-1"):
            try:
                return normalize_turkmen_text(raw_bytes.decode(encoding)), "txt"
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode TXT file. Please save it as UTF-8.")

    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return normalize_turkmen_text("\n\n".join(paragraphs)), "docx"

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())
        return normalize_turkmen_text("\n\n".join(pages)), "pdf"

    raise ValueError("Unsupported file format. Please upload .txt, .docx, or .pdf.")
