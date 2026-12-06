"""Multi-stage Gemini API pipeline for Turkmen Question Generation & Verification."""
from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

from django.conf import settings
from pydantic import BaseModel, Field

from .key_manager import (
    NoAvailableAPIKeyError,
    get_ordered_available_keys,
    mark_key_failure,
    mark_key_success,
)
from .text_processing import check_evidence_grounding, normalize_turkmen_text


class GeminiPipelineError(Exception):
    """Raised when the Gemini API cannot be called or returns invalid output."""


# ---------- Pydantic schemas for Gemini Structured Output ----------


class ExtractedFactItem(BaseModel):
    fact: str = Field(description="Key factual statement extracted from the Turkmen text.")
    answer_span: str = Field(description="Concise target answer span in Turkmen.")
    source_sentence: str = Field(description="Exact supporting sentence copied from the text.")


class FactExtractionOutput(BaseModel):
    facts: List[ExtractedFactItem] = Field(default_factory=list)


class GeneratedQuestionItem(BaseModel):
    question_type: str = Field(description="One of: mcq, open, true_false, cloze")
    bloom_level: str = Field(description="One of: remember, understand, apply, analyze")
    difficulty: str = Field(description="One of: easy, medium, hard")
    question_text: str = Field(description="The question written in natural, grammatical Turkmen.")
    options: List[str] = Field(
        default_factory=list,
        description="4 options for mcq, ['Dogry', 'Ýalňyş'] for true_false, empty list for open/cloze.",
    )
    correct_answer: str = Field(
        description="Exact correct answer in Turkmen (must match one option verbatim for mcq/true_false)."
    )
    explanation: str = Field(
        description="Short explanation in Turkmen stating why the answer is correct."
    )
    source_evidence: str = Field(
        description="Exact quote/sentence from the Turkmen source text supporting the answer."
    )


class QuestionGenerationOutput(BaseModel):
    questions: List[GeneratedQuestionItem] = Field(default_factory=list)


class VerificationItem(BaseModel):
    question_index: int = Field(description="1-based index of the question.")
    is_answerable_from_text: bool = Field(
        description="True only if the question can be answered strictly from the source text."
    )
    fluency_score: float = Field(description="Turkmen grammar & naturalness score from 1.0 to 5.0.")
    answerability_score: float = Field(
        description="Clarity, unambiguity, and answerability score from 1.0 to 5.0."
    )
    notes: str = Field(description="Brief evaluation note in Turkmen or English.")


class VerificationOutput(BaseModel):
    evaluations: List[VerificationItem] = Field(default_factory=list)


# ---------- Prompt builders ----------

SYSTEM_INSTRUCTION = (
    "Sen türkmen dili we bilim tehnologiýalary boýunça hünärmen AI ulgamysyň. "
    "Ähli soraglary, jogaplary we düşündirişleri arassa, edebi türkmen dilinde "
    "(dogry türkmen latyn harplary bilen: ä, ç, ň, ö, ş, ü, ý, ž) ýaz. "
    "Türkçe ýa-da rusça sözleri garyşdyrma. Diňe berlen tekstiň maglumatlaryna daýan; "
    "tekstde ýok zatlary toslama."
)

FEW_SHOT_EXAMPLES = """
Göreldeli mysallar (Few-Shot Examples):

Mysal 1 (MCQ - Remember):
Tekst: "1999-njy ýylda Gadymy Merw ÝUNESKO-nyň Bütindünýä mirasynyň sanawyna girizildi."
Sorag: "Gadymy Merw haçan ÝUNESKO-nyň Bütindünýä mirasynyň sanawyna girizildi?"
Wariantlar: ["1991-nji ýylda", "1995-nji ýylda", "1999-njy ýylda", "2005-nji ýylda"]
Dogry jogap: "1999-njy ýylda"
Düşündiriş: "Tekstde Gadymy Merwiň 1999-njy ýylda ÝUNESKO-nyň sanawyna girizilendigi görkezilýär."

Mysal 2 (True/False - Understand):
Tekst: "Garagum çöli Türkmenistanyň çäginiň takmynan 70 göterimini tutýar."
Sorag: "Garagum çöli Türkmenistanyň çäginiň ýarysyndan az bölegini tutýar."
Wariantlar: ["Dogry", "Ýalňyş"]
Dogry jogap: "Ýalňyş"
Düşündiriş: "Tekst boýunça Garagum çöli Türkmenistanyň çäginiň takmynan 70 göterimini tutýar."

Mysal 3 (Cloze - Remember):
Tekst: "Gün panelleri ýagtylyk energiýasyny fotoelektrik hadysasy arkaly elektrik toguna öwürýär."
Sorag: "Gün panelleri ýagtylyk energiýasyny ______ hadysasy arkaly elektrik toguna öwürýär."
Wariantlar: []
Dogry jogap: "fotoelektrik"
Düşündiriş: "Tekstde ýagtylyk energiýasynyň fotoelektrik hadysasy arkaly öwrülýändigi bellenilýär."
"""


class TurkmenGeminiPipeline:
    """Orchestrates Gemini API calls for Turkmen question generation with self-healing model selection."""

    AVAILABLE_MODELS = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]

    EXCLUDED_MODEL_KEYWORDS = (
        "gemma",
        "tts",
        "image",
        "transcribe",
        "robotics",
        "computer-use",
        "embedding",
        "nano-banana",
        "customtools",
        "omni",
        "audio",
        "veo",
        "imagen",
    )

    _CACHED_WORKING_MODEL: Optional[str] = None
    _DISCOVERED_MODELS_CACHE: List[str] = []
    _DISCOVERED_AT: float = 0.0
    _DISCOVERY_TTL_SECONDS: float = 600.0

    def __init__(self, model_name: Optional[str] = None):
        configured = (
            model_name
            or self._CACHED_WORKING_MODEL
            or getattr(settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")
            or "gemini-3.5-flash-lite"
        ).strip()
        self.model_name = configured

    @classmethod
    def _is_eligible_text_model(cls, model_name: str, supported_actions: Optional[List[str]] = None) -> bool:
        low = model_name.strip().lower()
        if not low.startswith("gemini-"):
            return False
        if any(bad in low for bad in cls.EXCLUDED_MODEL_KEYWORDS):
            return False
        if supported_actions and "generateContent" not in supported_actions:
            return False
        return True

    @classmethod
    def _is_model_unavailable_error(cls, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "404",
                "not_found",
                "no longer available",
                "not found for api version",
                "is not supported for generatecontent",
                "model not found",
            )
        )

    @classmethod
    def _rank_models(cls, names: List[str], preferred_first: Optional[str] = None) -> List[str]:
        preferred_order = [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
            "gemini-3.1-flash-lite",
            "gemini-3-flash-preview",
            "gemini-pro-latest",
        ]
        seen = set()
        ordered: List[str] = []

        def add(m: str):
            if m and m not in seen and cls._is_eligible_text_model(m):
                seen.add(m)
                ordered.append(m)

        if preferred_first:
            add(preferred_first)
        if cls._CACHED_WORKING_MODEL:
            add(cls._CACHED_WORKING_MODEL)
        for p in preferred_order:
            if p in names:
                add(p)
        # Prefer remaining flash models before pro/other models
        for m in names:
            if "flash" in m.lower():
                add(m)
        for m in names:
            add(m)
        return ordered

    @classmethod
    def discover_available_models(cls, api_key: str, force_refresh: bool = False) -> List[str]:
        now = time.time()
        if (
            not force_refresh
            and cls._DISCOVERED_MODELS_CACHE
            and (now - cls._DISCOVERED_AT) < cls._DISCOVERY_TTL_SECONDS
        ):
            return list(cls._DISCOVERED_MODELS_CACHE)

        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            discovered: List[str] = []
            for m in client.models.list():
                raw_name = (getattr(m, "name", "") or "").replace("models/", "").strip()
                actions = list(getattr(m, "supported_actions", None) or [])
                if cls._is_eligible_text_model(raw_name, actions):
                    discovered.append(raw_name)
            ranked = cls._rank_models(discovered)
            if ranked:
                cls._DISCOVERED_MODELS_CACHE = ranked
                cls._DISCOVERED_AT = now
                return list(ranked)
        except Exception:
            pass

        return cls._rank_models(list(cls.AVAILABLE_MODELS))

    def _invoke_with_key(self, api_key: str, prompt: str, schema_cls, temperature: float):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiPipelineError(
                "google-genai package is not installed. Run pip install -r requirements.txt."
            ) from exc

        client = genai.Client(api_key=api_key)
        return client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema_cls,
            ),
        )

    def _call_structured(self, prompt: str, schema_cls, temperature: float = 0.3):
        try:
            candidate_keys = get_ordered_available_keys()
        except NoAvailableAPIKeyError as exc:
            raise GeminiPipelineError(str(exc)) from exc

        last_error = None
        response = None
        for key_obj in candidate_keys:
            # 1. Try current model first
            try:
                response = self._invoke_with_key(
                    api_key=key_obj.api_key,
                    prompt=prompt,
                    schema_cls=schema_cls,
                    temperature=temperature,
                )
                self.__class__._CACHED_WORKING_MODEL = self.model_name
                mark_key_success(key_obj)
                break
            except GeminiPipelineError:
                raise
            except Exception as exc:
                last_error = exc
                if not self._is_model_unavailable_error(exc):
                    mark_key_failure(key_obj, str(exc))
                    continue

            # 2. Self-heal: discover available non-Gemma Gemini models and find a working one
            original_model = self.model_name
            fallback_models = [
                m
                for m in self.discover_available_models(key_obj.api_key, force_refresh=True)
                if m != original_model
            ]
            key_failed_non_model = False
            for candidate_model in fallback_models[:8]:
                self.model_name = candidate_model
                try:
                    response = self._invoke_with_key(
                        api_key=key_obj.api_key,
                        prompt=prompt,
                        schema_cls=schema_cls,
                        temperature=temperature,
                    )
                    self.__class__._CACHED_WORKING_MODEL = candidate_model
                    mark_key_success(key_obj)
                    break
                except GeminiPipelineError:
                    raise
                except Exception as exc:
                    last_error = exc
                    if not self._is_model_unavailable_error(exc):
                        self.model_name = original_model
                        mark_key_failure(key_obj, str(exc))
                        key_failed_non_model = True
                        break
                    continue

            if response is not None:
                break
            self.model_name = original_model
            if not key_failed_non_model:
                mark_key_failure(key_obj, str(last_error))

        if response is None:
            raise GeminiPipelineError(
                "The AI generation engine could not complete the request right now. Please try again shortly."
            ) from last_error

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            return parsed

        raw_text = (getattr(response, "text", "") or "").strip()
        if not raw_text:
            raise GeminiPipelineError("Gemini returned an empty response.")
        try:
            return schema_cls.model_validate_json(raw_text)
        except Exception as exc:
            raise GeminiPipelineError(
                f"Failed to parse structured JSON from Gemini: {exc}"
            ) from exc

    def _stage1_extract_facts(self, text: str, num_questions: int) -> List[Dict[str, str]]:
        target_facts = max(num_questions + 2, 5)
        prompt = (
            f"Aşakdaky türkmen tekstinden sorag düzmek üçin iň möhüm {target_facts} sany "
            f"takyk maglumaty (faktlary, seneleri, sebäp-netije baglanyşyklaryny we adalgalary) çykar.\n"
            f"Her fakt üçin tekstden göni tassyklaýjy sözlemi (source_sentence) üýtgetmän göçür.\n\n"
            f"TEKST:\n{text}"
        )
        result: FactExtractionOutput = self._call_structured(
            prompt, FactExtractionOutput, temperature=0.2
        )
        return [item.model_dump() for item in result.facts]

    def _stage2_generate_questions(
        self,
        text: str,
        num_questions: int,
        question_types: List[str],
        bloom_level: str,
        difficulty: str,
        strategy: str,
        extracted_facts: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict]:
        qtypes_str = ", ".join(question_types) if question_types else "mcq, open, true_false, cloze"
        bloom_instruction = (
            "Dürli Bloom derejelerini (remember, understand, apply, analyze) paýla."
            if bloom_level == "mixed"
            else f"Ähli soraglary '{bloom_level}' Bloom derejesinde düz."
        )
        diff_instruction = (
            "Dürli kynçylyk derejelerini (easy, medium, hard) paýla."
            if difficulty == "mixed"
            else f"Ähli soraglary '{difficulty}' kynçylyk derejesinde düz."
        )

        rules = (
            f"Berlen türkmen tekstine esaslanyp, takyk {num_questions} sany ýokary hilli sorag düz.\n"
            f"Rugsady berlen sorag görnüşleri: {qtypes_str}.\n"
            f"- 'mcq' üçin takyk 4 sany ynandyryjy wariant ber we 'correct_answer' şol wariantlaryň biri bilen harpy-harpyna gabat gelsin.\n"
            f"- 'true_false' üçin wariantlar ['Dogry', 'Ýalňyş'] bolsun.\n"
            f"- 'cloze' üçin soragda boş ýer '______' bilen görkezilsin, wariantlar boş sanaw [] bolsun.\n"
            f"- 'open' üçin gysga we takyk nusgawy jogap ber, wariantlar boş sanaw [] bolsun.\n"
            f"- Her sorag üçin tekstden göni delil sözlemini (source_evidence) göçür.\n"
            f"- {bloom_instruction}\n"
            f"- {diff_instruction}\n"
        )

        parts = [rules]
        if strategy == "few_shot":
            parts.append(FEW_SHOT_EXAMPLES)
        if extracted_facts:
            facts_json = json.dumps(extracted_facts, ensure_ascii=False, indent=2)
            parts.append(f"Çykarylan esasy faktlar:\n{facts_json}")
        parts.append(f"TÜRKMEN TEKSTI:\n{text}")

        prompt = "\n\n".join(parts)
        result: QuestionGenerationOutput = self._call_structured(
            prompt, QuestionGenerationOutput, temperature=0.35
        )
        return [self._normalize_question_item(item.model_dump()) for item in result.questions]

    def _stage3_verify_questions(
        self, text: str, questions: List[Dict]
    ) -> Dict[int, VerificationItem]:
        compact = [
            {
                "question_index": idx,
                "type": q["question_type"],
                "question": q["question_text"],
                "options": q["options"],
                "correct_answer": q["correct_answer"],
                "source_evidence": q["source_evidence"],
            }
            for idx, q in enumerate(questions, start=1)
        ]
        prompt = (
            "Sen türkmen dili mugallymy we barlagçysyň. Aşakdaky soraglary berlen çeşme teksti "
            "bilen deňeşdirip barla:\n"
            "1. Sorag diňe tekstiň esasynda jogap berilip bilinýärmi (is_answerable_from_text)?\n"
            "2. Türkmen diliniň grammatikasy we tebigylygy (fluency_score: 1.0 - 5.0).\n"
            "3. Soragyň aýdyňlygy we birmeňzeş dogry jogaplylygy (answerability_score: 1.0 - 5.0).\n"
            "4. Gysgaça bellik (notes) türkmen dilinde ýaz.\n\n"
            f"ÇEŞME TEKSTI:\n{text}\n\n"
            f"BARLANMALY SORAGLAR:\n{json.dumps(compact, ensure_ascii=False, indent=2)}"
        )
        result: VerificationOutput = self._call_structured(
            prompt, VerificationOutput, temperature=0.1
        )
        return {item.question_index: item for item in result.evaluations}

    @staticmethod
    def _normalize_question_item(item: Dict) -> Dict:
        qtype = (item.get("question_type") or "mcq").strip().lower()
        if qtype not in ("mcq", "open", "true_false", "cloze"):
            qtype = "open"

        bloom = (item.get("bloom_level") or "remember").strip().lower()
        if bloom not in ("remember", "understand", "apply", "analyze"):
            bloom = "remember"

        diff = (item.get("difficulty") or "medium").strip().lower()
        if diff not in ("easy", "medium", "hard"):
            diff = "medium"

        options = list(item.get("options") or [])
        if qtype == "true_false" and len(options) != 2:
            options = ["Dogry", "Ýalňyş"]
        elif qtype in ("open", "cloze"):
            options = []

        return {
            "question_type": qtype,
            "bloom_level": bloom,
            "difficulty": diff,
            "question_text": (item.get("question_text") or "").strip(),
            "options": options,
            "correct_answer": (item.get("correct_answer") or "").strip(),
            "explanation": (item.get("explanation") or "").strip(),
            "source_evidence": (item.get("source_evidence") or "").strip(),
        }

    def generate(
        self,
        text: str,
        num_questions: int = 5,
        question_types: Optional[List[str]] = None,
        bloom_level: str = "mixed",
        difficulty: str = "mixed",
        strategy: str = "multistage_verified",
    ) -> Dict:
        """Run the full selected QG strategy and return structured results + metrics."""
        cleaned_text = normalize_turkmen_text(text)
        if len(cleaned_text) < 40:
            raise GeminiPipelineError("Please provide a Turkmen text of at least 40 characters.")

        qtypes = question_types or ["mcq", "open", "true_false", "cloze"]
        start = time.perf_counter()

        extracted_facts: List[Dict[str, str]] = []
        if strategy == "multistage_verified":
            extracted_facts = self._stage1_extract_facts(cleaned_text, num_questions)

        questions = self._stage2_generate_questions(
            text=cleaned_text,
            num_questions=num_questions,
            question_types=qtypes,
            bloom_level=bloom_level,
            difficulty=difficulty,
            strategy=strategy,
            extracted_facts=extracted_facts if strategy == "multistage_verified" else None,
        )

        verifications: Dict[int, VerificationItem] = {}
        if strategy == "multistage_verified" and questions:
            verifications = self._stage3_verify_questions(cleaned_text, questions)

        enriched_questions = []
        for idx, q in enumerate(questions, start=1):
            is_grounded, overlap = check_evidence_grounding(cleaned_text, q["source_evidence"])
            v = verifications.get(idx)

            if v is not None:
                fluency = max(1.0, min(5.0, float(v.fluency_score)))
                answerability = max(1.0, min(5.0, float(v.answerability_score)))
                final_grounded = bool(is_grounded and v.is_answerable_from_text)
                quality = round(
                    ((fluency / 5.0) * 35.0)
                    + ((answerability / 5.0) * 35.0)
                    + (overlap * 30.0),
                    1,
                )
                notes = v.notes
                is_verified = True
            else:
                fluency = 4.0
                answerability = 4.0 if is_grounded else 3.0
                final_grounded = is_grounded
                quality = round((overlap * 50.0) + (40.0 if q["correct_answer"] else 10.0), 1)
                notes = (
                    "Deterministic source grounding verified."
                    if is_grounded
                    else "Source evidence had low lexical overlap with the passage."
                )
                is_verified = False

            enriched_questions.append(
                {
                    **q,
                    "order": idx,
                    "is_verified": is_verified,
                    "is_grounded": final_grounded,
                    "quality_score": min(100.0, max(0.0, quality)),
                    "fluency_score": round(fluency, 1),
                    "answerability_score": round(answerability, 1),
                    "verification_notes": notes,
                }
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        return {
            "model_name": self.model_name,
            "strategy": strategy,
            "extracted_facts": extracted_facts,
            "questions": enriched_questions,
            "latency_ms": latency_ms,
        }
