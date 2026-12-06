"""Django views for Turkmen AI-Powered Question Generation platform."""
from __future__ import annotations

import json
from django.conf import settings
from django.contrib import messages
from django.http import HttpResponse, HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .models import (
    EvaluationRun,
    GeminiAPIKey,
    GeneratedQuestion,
    QuestionSet,
    QuizAttempt,
    SourceDocument,
)
from .services.exporters import export_to_csv, export_to_docx, export_to_json, export_to_pdf
from .services.gemini_pipeline import GeminiPipelineError, TurkmenGeminiPipeline
from .services.key_manager import has_active_api_keys
from .services.metrics import best_match_scores, token_f1
from .services.samples import SAMPLE_TEXTS, get_sample_by_id
from .services.text_processing import (
    analyze_text_stats,
    extract_text_from_upload,
    normalize_turkmen_text,
)


def _resolve_model(request, requested_model: str = "") -> str:
    if requested_model:
        return requested_model.strip()
    session_model = (request.session.get("gemini_model") or "").strip()
    if session_model:
        return session_model
    return (getattr(settings, "GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash").strip()


def _has_valid_api_key(request=None) -> bool:
    return has_active_api_keys()


def home(request):
    """Main workspace: submit Turkmen text or file to generate questions via Gemini."""
    selected_sample_id = request.GET.get("sample", "").strip()
    prefill_title = ""
    prefill_content = ""
    prefill_domain = "general"

    if selected_sample_id:
        sample = get_sample_by_id(selected_sample_id)
        if sample:
            prefill_title = sample["title"]
            prefill_content = sample["content"]
            prefill_domain = sample["domain"]

    if request.method == "POST":
        title = (request.POST.get("title") or "").strip()
        domain = (request.POST.get("domain") or "general").strip()
        pasted_text = (request.POST.get("content") or "").strip()
        uploaded_file = request.FILES.get("source_file")
        strategy = (request.POST.get("strategy") or "multistage_verified").strip()
        bloom_level = (request.POST.get("bloom_level") or "mixed").strip()
        difficulty = (request.POST.get("difficulty") or "mixed").strip()
        model_name = _resolve_model(request, request.POST.get("model_name", ""))
        question_types = request.POST.getlist("question_types") or ["mcq", "open", "true_false"]

        try:
            num_questions = max(1, min(15, int(request.POST.get("num_questions") or 5)))
        except ValueError:
            num_questions = 5

        source_type = "paste"
        content = ""
        try:
            if uploaded_file:
                content, source_type = extract_text_from_upload(uploaded_file)
                if not title:
                    title = uploaded_file.name.rsplit(".", 1)[0]
            else:
                content = normalize_turkmen_text(pasted_text)
                if not title:
                    title = (content[:60] + "...") if len(content) > 60 else (content or "Türkmen teksti")
        except ValueError as exc:
            messages.error(request, str(exc))
            return redirect("generator:home")

        if len(content) < 40:
            messages.error(
                request,
                "Please enter or upload a Turkmen text with at least 40 characters.",
            )
            return redirect("generator:home")

        pipeline = TurkmenGeminiPipeline(model_name=model_name)
        try:
            result = pipeline.generate(
                text=content,
                num_questions=num_questions,
                question_types=question_types,
                bloom_level=bloom_level,
                difficulty=difficulty,
                strategy=strategy,
            )
        except GeminiPipelineError as exc:
            messages.error(request, str(exc))
            return render(
                request,
                "generator/home.html",
                {
                    "samples": SAMPLE_TEXTS,
                    "prefill_title": title,
                    "prefill_content": content,
                    "prefill_domain": domain,
                    "recent_sets": QuestionSet.objects.select_related("document")[:5],
                    "has_api_key": _has_valid_api_key(request),
                    "current_model": model_name,
                    "available_models": TurkmenGeminiPipeline.AVAILABLE_MODELS,
                    "total_sets": QuestionSet.objects.count(),
                    "total_questions": GeneratedQuestion.objects.count(),
                },
            )

        doc = SourceDocument.objects.create(
            title=title,
            source_type=source_type,
            domain=domain,
            content=content,
        )
        qset = QuestionSet.objects.create(
            document=doc,
            title=f"{title} — Soraglar",
            strategy=strategy,
            model_name=result["model_name"],
            bloom_level=bloom_level,
            difficulty=difficulty,
            question_types=question_types,
            requested_count=num_questions,
            extracted_facts=result["extracted_facts"],
            latency_ms=result["latency_ms"],
        )

        for qdata in result["questions"]:
            GeneratedQuestion.objects.create(
                question_set=qset,
                order=qdata["order"],
                question_type=qdata["question_type"],
                bloom_level=qdata["bloom_level"],
                difficulty=qdata["difficulty"],
                question_text=qdata["question_text"],
                options=qdata["options"],
                correct_answer=qdata["correct_answer"],
                explanation=qdata["explanation"],
                source_evidence=qdata["source_evidence"],
                is_verified=qdata["is_verified"],
                is_grounded=qdata["is_grounded"],
                quality_score=qdata["quality_score"],
                fluency_score=qdata["fluency_score"],
                answerability_score=qdata["answerability_score"],
                verification_notes=qdata["verification_notes"],
            )

        qset.recalculate_metrics()
        messages.success(
            request,
            f"Generated {qset.questions.count()} Turkmen questions in {qset.latency_ms} ms "
            f"(Avg quality: {qset.avg_quality_score}/100, Grounded: {qset.grounded_percent}%).",
        )
        return redirect("generator:set_detail", pk=qset.pk)

    return render(
        request,
        "generator/home.html",
        {
            "samples": SAMPLE_TEXTS,
            "prefill_title": prefill_title,
            "prefill_content": prefill_content,
            "prefill_domain": prefill_domain,
            "recent_sets": QuestionSet.objects.select_related("document")[:5],
            "has_api_key": _has_valid_api_key(request),
            "current_model": _resolve_model(request),
            "available_models": TurkmenGeminiPipeline.AVAILABLE_MODELS,
            "total_sets": QuestionSet.objects.count(),
            "total_questions": GeneratedQuestion.objects.count(),
        },
    )


def question_set_list(request):
    """Browse saved Turkmen question sets with search & strategy filter."""
    query = (request.GET.get("q") or "").strip()
    strategy_filter = (request.GET.get("strategy") or "").strip()

    sets = QuestionSet.objects.select_related("document").prefetch_related("questions")
    if query:
        sets = sets.filter(title__icontains=query) | sets.filter(document__content__icontains=query)
    if strategy_filter:
        sets = sets.filter(strategy=strategy_filter)

    return render(
        request,
        "generator/set_list.html",
        {
            "question_sets": sets.distinct(),
            "query": query,
            "strategy_filter": strategy_filter,
            "strategy_choices": QuestionSet.STRATEGY_CHOICES,
            "has_api_key": _has_valid_api_key(request),
        },
    )


def question_set_detail(request, pk: int):
    """View a generated question set, its source text, extracted facts, and metrics."""
    qset = get_object_or_404(
        QuestionSet.objects.select_related("document").prefetch_related("questions", "attempts"),
        pk=pk,
    )
    text_stats = analyze_text_stats(qset.document.content)
    return render(
        request,
        "generator/set_detail.html",
        {
            "qset": qset,
            "questions": qset.questions.all(),
            "text_stats": text_stats,
            "recent_attempts": qset.attempts.all()[:5],
            "has_api_key": _has_valid_api_key(request),
        },
    )


@require_POST
def question_set_delete(request, pk: int):
    qset = get_object_or_404(QuestionSet, pk=pk)
    title = qset.title
    qset.delete()
    messages.success(request, f"Deleted question set '{title}'.")
    return redirect("generator:set_list")


@require_POST
def toggle_question(request, pk: int):
    question = get_object_or_404(GeneratedQuestion, pk=pk)
    question.is_approved = not question.is_approved
    question.save(update_fields=["is_approved"])
    return redirect("generator:set_detail", pk=question.question_set_id)


@require_POST
def edit_question(request, pk: int):
    question = get_object_or_404(GeneratedQuestion, pk=pk)
    question.question_text = (request.POST.get("question_text") or question.question_text).strip()
    question.correct_answer = (request.POST.get("correct_answer") or question.correct_answer).strip()
    question.explanation = (request.POST.get("explanation") or "").strip()

    options_raw = request.POST.get("options_raw")
    if options_raw is not None and question.question_type in ("mcq", "true_false"):
        opts = [line.strip() for line in options_raw.splitlines() if line.strip()]
        if opts:
            question.options = opts

    question.save()
    messages.success(request, f"Updated Question #{question.order}.")
    return redirect("generator:set_detail", pk=question.question_set_id)


def quiz_mode(request, pk: int):
    """Interactive student quiz mode with automatic grading."""
    qset = get_object_or_404(
        QuestionSet.objects.select_related("document").prefetch_related("questions"),
        pk=pk,
    )
    questions = list(qset.questions.filter(is_approved=True))
    result_summary = None

    if request.method == "POST":
        student_name = (request.POST.get("student_name") or "Student").strip()
        graded = []
        correct_count = 0
        answers_map = {}

        for q in questions:
            user_answer = (request.POST.get(f"q_{q.pk}") or "").strip()
            answers_map[str(q.pk)] = user_answer

            if q.question_type in ("mcq", "true_false"):
                is_correct = user_answer.lower() == q.correct_answer.strip().lower()
                sim = 1.0 if is_correct else 0.0
            else:
                sim = token_f1(user_answer, q.correct_answer)
                is_correct = (
                    user_answer.lower() == q.correct_answer.strip().lower()
                    or sim >= 0.65
                )

            if is_correct:
                correct_count += 1

            graded.append(
                {
                    "question": q,
                    "user_answer": user_answer,
                    "is_correct": is_correct,
                    "similarity": int(round(sim * 100)),
                }
            )

        total = len(questions)
        percentage = round((correct_count / total) * 100, 1) if total else 0.0
        attempt = QuizAttempt.objects.create(
            question_set=qset,
            student_name=student_name,
            answers=answers_map,
            score=correct_count,
            total=total,
            percentage=percentage,
        )
        result_summary = {
            "attempt": attempt,
            "graded": graded,
        }

    return render(
        request,
        "generator/quiz_mode.html",
        {
            "qset": qset,
            "questions": questions,
            "result_summary": result_summary,
            "has_api_key": _has_valid_api_key(request),
        },
    )


def export_set(request, pk: int, fmt: str):
    """Export approved questions as DOCX, CSV, or JSON."""
    qset = get_object_or_404(
        QuestionSet.objects.select_related("document").prefetch_related("questions"),
        pk=pk,
    )
    safe_name = f"turkmen_questions_{qset.pk}"

    if fmt == "json":
        content = export_to_json(qset)
        resp = HttpResponse(content, content_type="application/json; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="{safe_name}.json"'
        return resp

    if fmt == "csv":
        content = export_to_csv(qset)
        resp = HttpResponse("\ufeff" + content, content_type="text/csv; charset=utf-8")
        resp["Content-Disposition"] = f'attachment; filename="{safe_name}.csv"'
        return resp

    if fmt == "docx":
        raw = export_to_docx(qset)
        resp = HttpResponse(
            raw,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        resp["Content-Disposition"] = f'attachment; filename="{safe_name}.docx"'
        return resp

    if fmt == "pdf":
        raw = export_to_pdf(qset)
        resp = HttpResponse(raw, content_type="application/pdf")
        resp["Content-Disposition"] = f'attachment; filename="{safe_name}.pdf"'
        return resp

    return HttpResponseBadRequest("Unsupported export format.")


def evaluation_dashboard(request):
    """Thesis Evaluation Lab: benchmark strategies on curated Turkmen passages."""
    if request.method == "POST":
        run_name = (request.POST.get("run_name") or "Turkmen QG Benchmark").strip()
        strategies = request.POST.getlist("strategies") or ["zero_shot", "multistage_verified"]
        sample_ids = request.POST.getlist("sample_ids") or [SAMPLE_TEXTS[0]["id"]]
        model_name = _resolve_model(request, request.POST.get("model_name", ""))

        selected_samples = [s for s in SAMPLE_TEXTS if s["id"] in sample_ids]
        if not selected_samples:
            selected_samples = [SAMPLE_TEXTS[0]]

        pipeline = TurkmenGeminiPipeline(model_name=model_name)

        strategy_results = {}
        try:
            for strat in strategies:
                chrf_list = []
                rouge_list = []
                quality_list = []
                fluency_list = []
                grounded_list = []
                latency_list = []
                sample_outputs = []

                for sample in selected_samples:
                    out = pipeline.generate(
                        text=sample["content"],
                        num_questions=3,
                        question_types=["open", "mcq"],
                        bloom_level="mixed",
                        difficulty="mixed",
                        strategy=strat,
                    )
                    gen_texts = [q["question_text"] for q in out["questions"]]
                    scores = best_match_scores(gen_texts, sample["reference_questions"])

                    chrf_list.append(scores["chrf"])
                    rouge_list.append(scores["rouge_l"])
                    latency_list.append(out["latency_ms"])

                    if out["questions"]:
                        quality_list.append(
                            sum(q["quality_score"] for q in out["questions"]) / len(out["questions"])
                        )
                        fluency_list.append(
                            sum(q["fluency_score"] for q in out["questions"]) / len(out["questions"])
                        )
                        grounded_list.append(
                            sum(1 for q in out["questions"] if q["is_grounded"])
                            / len(out["questions"])
                            * 100
                        )

                    sample_outputs.append(
                        {
                            "sample_title": sample["title"],
                            "generated_questions": gen_texts,
                            "chrf": scores["chrf"],
                            "rouge_l": scores["rouge_l"],
                        }
                    )

                def _avg(vals):
                    return round(sum(vals) / len(vals), 2) if vals else 0.0

                strategy_results[strat] = {
                    "avg_chrf": _avg(chrf_list),
                    "avg_rouge_l": _avg(rouge_list),
                    "avg_quality": _avg(quality_list),
                    "avg_fluency": _avg(fluency_list),
                    "grounded_percent": _avg(grounded_list),
                    "avg_latency_ms": int(_avg(latency_list)),
                    "samples": sample_outputs,
                }
        except GeminiPipelineError as exc:
            messages.error(request, str(exc))
            return redirect("generator:evaluation")

        EvaluationRun.objects.create(
            name=run_name,
            model_name=model_name,
            strategies=strategies,
            sample_count=len(selected_samples),
            results=strategy_results,
        )
        messages.success(request, f"Completed evaluation run '{run_name}'.")
        return redirect("generator:evaluation")

    return render(
        request,
        "generator/evaluation.html",
        {
            "samples": SAMPLE_TEXTS,
            "runs": EvaluationRun.objects.all()[:10],
            "strategy_choices": QuestionSet.STRATEGY_CHOICES,
            "available_models": TurkmenGeminiPipeline.AVAILABLE_MODELS,
            "current_model": _resolve_model(request),
            "has_api_key": _has_valid_api_key(request),
        },
    )


def api_settings(request):
    """Manage rotatable Gemini API key pool (also configurable in Django Admin) and default model."""
    if request.method == "POST":
        action = request.POST.get("action", "save_model")

        if action == "add_key":
            name = (request.POST.get("key_name") or "").strip() or f"Gemini Key #{GeminiAPIKey.objects.count() + 1}"
            api_key = (request.POST.get("api_key") or "").strip()
            try:
                priority = max(1, int(request.POST.get("priority") or 10))
            except ValueError:
                priority = 10

            if not api_key:
                messages.error(request, "Please provide a Gemini API key.")
            elif GeminiAPIKey.objects.filter(api_key=api_key).exists():
                messages.warning(request, "That API key is already in the rotation pool.")
            else:
                GeminiAPIKey.objects.create(
                    name=name,
                    api_key=api_key,
                    priority=priority,
                    is_active=True,
                )
                messages.success(request, f"Added '{name}' to the rotatable Gemini API key pool.")
            return redirect("generator:settings")

        if action == "toggle_key":
            key_obj = get_object_or_404(GeminiAPIKey, pk=request.POST.get("key_id"))
            key_obj.is_active = not key_obj.is_active
            key_obj.save(update_fields=["is_active"])
            messages.info(
                request,
                f"{'Activated' if key_obj.is_active else 'Disabled'} key '{key_obj.name}'.",
            )
            return redirect("generator:settings")

        if action == "reset_key":
            key_obj = get_object_or_404(GeminiAPIKey, pk=request.POST.get("key_id"))
            key_obj.cooldown_until = None
            key_obj.error_count = 0
            key_obj.last_error = ""
            key_obj.save(update_fields=["cooldown_until", "error_count", "last_error"])
            messages.success(request, f"Reset cooldown & errors for '{key_obj.name}'.")
            return redirect("generator:settings")

        if action == "delete_key":
            key_obj = get_object_or_404(GeminiAPIKey, pk=request.POST.get("key_id"))
            name = key_obj.name
            key_obj.delete()
            messages.success(request, f"Deleted key '{name}'.")
            return redirect("generator:settings")

        if action == "save_model":
            model_name = (request.POST.get("gemini_model") or "gemini-2.5-flash").strip()
            request.session["gemini_model"] = model_name
            messages.success(request, f"Default Gemini model set to {model_name}.")
            return redirect("generator:settings")

    keys = GeminiAPIKey.objects.all()
    active_count = keys.filter(is_active=True).count()
    return render(
        request,
        "generator/settings.html",
        {
            "keys": keys,
            "active_count": active_count,
            "current_model": _resolve_model(request),
            "available_models": TurkmenGeminiPipeline.AVAILABLE_MODELS,
            "has_api_key": _has_valid_api_key(request),
        },
    )
