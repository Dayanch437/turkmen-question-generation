"""Unit and integration tests for Turkmen AI-Powered Question Generation."""
from types import SimpleNamespace
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse

from generator.models import GeminiAPIKey, GeneratedQuestion, QuestionSet, SourceDocument
from generator.services.gemini_pipeline import (
    ExtractedFactItem,
    FactExtractionOutput,
    GeminiPipelineError,
    GeneratedQuestionItem,
    QuestionGenerationOutput,
    TurkmenGeminiPipeline,
    VerificationItem,
    VerificationOutput,
)
from generator.services.metrics import best_match_scores, chrf_score, rouge_l_score, token_f1
from generator.services.samples import SAMPLE_TEXTS
from generator.services.text_processing import (
    analyze_text_stats,
    check_evidence_grounding,
    normalize_turkmen_text,
)


class TextProcessingAndMetricsTests(TestCase):
    def test_turkmen_text_stats_preserves_diacritics(self):
        text = "Magtymguly Pyragy XVIII asyrda ýaşap geçen beýik türkmen şahyrydyr. Ol 1724-nji ýylda dünýä inýär."
        stats = analyze_text_stats(text)
        self.assertEqual(stats["sentence_count"], 2)
        self.assertGreater(stats["word_count"], 10)
        self.assertGreater(stats["turkmen_diacritic_percent"], 5.0)

    def test_evidence_grounding_exact_and_hallucinated(self):
        source = SAMPLE_TEXTS[0]["content"]
        ok, score = check_evidence_grounding(
            source, "Ol 1724-nji ýylda Etrek derýasynyň boýundaky Hajygowşan obasynda dünýä inýär."
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

        bad, low_score = check_evidence_grounding(
            source, "Bu tekstde kosmos gämileri we Mars planetasy barada gürrüň edilýär."
        )
        self.assertFalse(bad)
        self.assertLess(low_score, 0.3)

    def test_chrf_rouge_and_token_f1(self):
        ref = "Magtymguly Pyragy haçan we nirede dünýä inipdir?"
        near = "Magtymguly Pyragy haçan we nirede doglupdyr?"
        self.assertEqual(chrf_score(ref, ref), 100.0)
        self.assertGreater(chrf_score(near, ref), 60.0)
        self.assertGreater(rouge_l_score(near, ref), 70.0)
        self.assertGreater(token_f1("1724-nji ýylda Hajygowşan obasynda", "1724-nji ýylda"), 0.5)

        scores = best_match_scores([near], [ref])
        self.assertGreater(scores["chrf"], 60.0)
        self.assertGreater(scores["rouge_l"], 70.0)


class PipelineAndViewsTests(TestCase):
    def _mock_structured_side_effect(self, prompt, schema_cls, temperature=0.3):
        if schema_cls is FactExtractionOutput:
            return FactExtractionOutput(
                facts=[
                    ExtractedFactItem(
                        fact="Magtymguly 1724-nji ýylda dünýä inýär.",
                        answer_span="1724-nji ýylda",
                        source_sentence="Ol 1724-nji ýylda Etrek derýasynyň boýundaky Hajygowşan obasynda dünýä inýär.",
                    )
                ]
            )
        if schema_cls is QuestionGenerationOutput:
            return QuestionGenerationOutput(
                questions=[
                    GeneratedQuestionItem(
                        question_type="mcq",
                        bloom_level="remember",
                        difficulty="easy",
                        question_text="Magtymguly Pyragy haçan dünýä inipdir?",
                        options=["1724-nji ýylda", "1750-nji ýylda", "1800-nji ýylda", "1690-njy ýylda"],
                        correct_answer="1724-nji ýylda",
                        explanation="Tekstde şahyryň 1724-nji ýylda dünýä inendigi görkezilýär.",
                        source_evidence="Ol 1724-nji ýylda Etrek derýasynyň boýundaky Hajygowşan obasynda dünýä inýär.",
                    ),
                    GeneratedQuestionItem(
                        question_type="true_false",
                        bloom_level="understand",
                        difficulty="easy",
                        question_text="Magtymgulynyň kakasy Döwletmämmet Azady hem tanymal şahyr bolupdyr.",
                        options=["Dogry", "Ýalňyş"],
                        correct_answer="Dogry",
                        explanation="Tekstde kakasynyň tanymal şahyr we alym bolandygy bellenilýär.",
                        source_evidence="Onuň kakasy Döwletmämmet Azady hem tanymal şahyr we alym bolupdyr.",
                    ),
                ]
            )
        if schema_cls is VerificationOutput:
            return VerificationOutput(
                evaluations=[
                    VerificationItem(
                        question_index=1,
                        is_answerable_from_text=True,
                        fluency_score=4.9,
                        answerability_score=5.0,
                        notes="Takyk we arassa türkmen dilinde düzülen.",
                    ),
                    VerificationItem(
                        question_index=2,
                        is_answerable_from_text=True,
                        fluency_score=4.8,
                        answerability_score=4.8,
                        notes="Çeşmä doly laýyk gelýär.",
                    ),
                ]
            )
        raise AssertionError(f"Unexpected schema {schema_cls}")

    @patch.object(TurkmenGeminiPipeline, "_call_structured")
    def test_full_generation_quiz_and_exports(self, mock_call):
        mock_call.side_effect = self._mock_structured_side_effect

        # 1. Home page loads
        resp = self.client.get(reverse("generator:home"))
        self.assertEqual(resp.status_code, 200)

        # 2. Generate questions via POST
        resp = self.client.post(
            reverse("generator:home"),
            {
                "title": SAMPLE_TEXTS[0]["title"],
                "domain": "literature",
                "content": SAMPLE_TEXTS[0]["content"],
                "question_types": ["mcq", "true_false"],
                "num_questions": 2,
                "strategy": "multistage_verified",
                "bloom_level": "mixed",
                "difficulty": "mixed",
                "model_name": "gemini-2.5-flash",
            },
        )
        self.assertEqual(resp.status_code, 302)
        qset = QuestionSet.objects.first()
        self.assertIsNotNone(qset)
        self.assertEqual(qset.questions.count(), 2)
        self.assertEqual(qset.grounded_percent, 100)
        self.assertGreater(qset.avg_quality_score, 90.0)

        # 3. Detail page renders
        detail_resp = self.client.get(reverse("generator:set_detail", args=[qset.pk]))
        self.assertEqual(detail_resp.status_code, 200)
        self.assertContains(detail_resp, "Magtymguly Pyragy haçan dünýä inipdir?")

        # 4. Quiz mode grades answers
        questions = list(qset.questions.all())
        quiz_resp = self.client.post(
            reverse("generator:quiz_mode", args=[qset.pk]),
            {
                "student_name": "Aman",
                f"q_{questions[0].pk}": "1724-nji ýylda",
                f"q_{questions[1].pk}": "Dogry",
            },
        )
        self.assertEqual(quiz_resp.status_code, 200)
        self.assertContains(quiz_resp, "2 / 2")

        # 5. Exports (JSON, CSV, DOCX)
        for fmt, expected_ct in (
            ("json", "application/json"),
            ("csv", "text/csv"),
            ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ):
            exp = self.client.get(reverse("generator:export_set", args=[qset.pk, fmt]))
            self.assertEqual(exp.status_code, 200)
            self.assertIn(expected_ct, exp["Content-Type"])
            self.assertGreater(len(exp.content), 50)

    def test_settings_and_evaluation_pages_load(self):
        self.assertEqual(self.client.get(reverse("generator:settings")).status_code, 200)
        self.assertEqual(self.client.get(reverse("generator:evaluation")).status_code, 200)
        self.assertEqual(self.client.get(reverse("generator:set_list")).status_code, 200)


class RotatableAPIKeyTests(TestCase):
    def test_error_when_no_active_keys_configured(self):
        pipeline = TurkmenGeminiPipeline()
        with self.assertRaises(GeminiPipelineError) as ctx:
            pipeline._call_structured("test", FactExtractionOutput)
        self.assertIn("not configured", str(ctx.exception))

    @patch.object(TurkmenGeminiPipeline, "_invoke_with_key")
    def test_round_robin_rotation_across_multiple_keys(self, mock_invoke):
        k1 = GeminiAPIKey.objects.create(name="Key 1", api_key="AIzaKeyOne111111111", priority=1)
        k2 = GeminiAPIKey.objects.create(name="Key 2", api_key="AIzaKeyTwo222222222", priority=2)

        mock_invoke.return_value = SimpleNamespace(
            parsed=FactExtractionOutput(facts=[]), text=""
        )
        pipeline = TurkmenGeminiPipeline()

        pipeline._call_structured("call 1", FactExtractionOutput)
        pipeline._call_structured("call 2", FactExtractionOutput)
        pipeline._call_structured("call 3", FactExtractionOutput)

        used_keys = [call.kwargs["api_key"] for call in mock_invoke.call_args_list]
        self.assertEqual(used_keys, [k1.api_key, k2.api_key, k1.api_key])

        k1.refresh_from_db()
        k2.refresh_from_db()
        self.assertEqual(k1.usage_count, 2)
        self.assertEqual(k2.usage_count, 1)

    @patch.object(TurkmenGeminiPipeline, "_invoke_with_key")
    def test_automatic_failover_and_cooldown_on_rate_limit(self, mock_invoke):
        k1 = GeminiAPIKey.objects.create(name="Key 1", api_key="AIzaKeyRateLimited1", priority=1)
        k2 = GeminiAPIKey.objects.create(name="Key 2", api_key="AIzaKeyHealthy22222", priority=2)

        def side_effect(api_key, prompt, schema_cls, temperature):
            if api_key == k1.api_key:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            return SimpleNamespace(parsed=FactExtractionOutput(facts=[]), text="")

        mock_invoke.side_effect = side_effect
        pipeline = TurkmenGeminiPipeline()

        result = pipeline._call_structured("call with failover", FactExtractionOutput)
        self.assertIsInstance(result, FactExtractionOutput)

        k1.refresh_from_db()
        k2.refresh_from_db()
        self.assertEqual(k1.error_count, 1)
        self.assertTrue(k1.is_in_cooldown)
        self.assertIn("429", k1.last_error)
        self.assertEqual(k2.usage_count, 1)
        self.assertFalse(k2.is_in_cooldown)

    def test_settings_view_add_toggle_reset_delete_keys(self):
        url = reverse("generator:settings")
        resp = self.client.post(
            url,
            {"action": "add_key", "key_name": "Main", "api_key": "AIzaTestKey9999999", "priority": 5},
        )
        self.assertEqual(resp.status_code, 302)
        key = GeminiAPIKey.objects.get(name="Main")
        self.assertTrue(key.is_active)

        self.client.post(url, {"action": "toggle_key", "key_id": key.pk})
        key.refresh_from_db()
        self.assertFalse(key.is_active)

        self.client.post(url, {"action": "delete_key", "key_id": key.pk})
        self.assertEqual(GeminiAPIKey.objects.count(), 0)
