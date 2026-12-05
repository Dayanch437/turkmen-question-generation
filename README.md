# AI-Powered Question Generation from Turkmen Texts

A Django web platform and NLP evaluation benchmark for automated **Turkmen Question Generation (QG)** powered by the **Google Gemini API** (`google-genai`).

## Key Features
- **Multi-Stage Gemini Pipeline** (`multistage_verified`):
  1. **Stage 1 — Fact & Answer-Span Extraction:** Extracts key facts and supporting quotes from Turkmen passages.
  2. **Stage 2 — Controlled Question Generation:** Uses Gemini Structured JSON Output to generate **MCQ, Open-Ended, True/False, and Fill-in-the-Blank (Cloze)** questions in grammatical Turkmen with Bloom's Taxonomy and difficulty control.
  3. **Stage 3 — Verification & Evidence Grounding:** Combines round-trip QA fluency/answerability scoring with deterministic source-text overlap verification.
- **Document Upload & Sample Corpus:** Paste Turkmen text, upload `.txt`, `.docx`, or `.pdf`, or load built-in Turkmen sample texts.
- **Interactive Quiz Mode:** Students can take generated tests online with automatic grading and source-evidence explanations.
- **Teacher Exports:** Export approved question sets + answer keys to **DOCX**, **CSV**, and **JSON**.
- **Evaluation & Benchmark Lab:** Compare `zero_shot`, `few_shot`, and `multistage_verified` strategies on curated Turkmen passages using **chrF**, **ROUGE-L**, **Grounded %**, **Quality**, **Fluency**, and **Latency**.

## Quick Start

1. **Run migrations & create a Django Admin account:**
   ```bash
   .venv/bin/python platform/manage.py migrate
   .venv/bin/python platform/manage.py createsuperuser
   ```

2. **Start the server:**
   ```bash
   .venv/bin/python platform/manage.py runserver
   ```

3. **Add rotatable Gemini API keys (no `.env` needed):**
   - Open Django Admin at `http://127.0.0.1:8000/admin/generator/geminiapikey/` (or the **API Settings** tab at `http://127.0.0.1:8000/settings/`) and add one or more Gemini API keys.
   - Keys automatically rotate in round-robin (least-recently-used) order, and if any key hits a `429` rate limit or error, it is placed on temporary cooldown and the pipeline automatically fails over to the next active key.

4. Open `http://127.0.0.1:8000/` in your browser.

## Running Tests
```bash
.venv/bin/python platform/manage.py test generator
```
