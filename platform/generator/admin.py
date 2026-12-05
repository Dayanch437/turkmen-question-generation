from django.contrib import admin
from .models import (
    EvaluationRun,
    GeminiAPIKey,
    GeneratedQuestion,
    QuestionSet,
    QuizAttempt,
    SourceDocument,
)


@admin.register(GeminiAPIKey)
class GeminiAPIKeyAdmin(admin.ModelAdmin):
    list_display = (
        "name",
        "masked_key_display",
        "is_active",
        "priority",
        "usage_count",
        "error_count",
        "cooldown_status",
        "last_used_at",
    )
    list_editable = ("is_active", "priority")
    list_filter = ("is_active",)
    search_fields = ("name",)
    readonly_fields = ("usage_count", "error_count", "last_used_at", "last_error", "created_at")
    actions = ["reset_cooldown_and_errors", "activate_keys", "deactivate_keys"]

    @admin.display(description="API Key")
    def masked_key_display(self, obj):
        return obj.masked_key

    @admin.display(description="Cooldown", boolean=True)
    def cooldown_status(self, obj):
        return obj.is_in_cooldown

    @admin.action(description="Reset cooldown and error count for selected keys")
    def reset_cooldown_and_errors(self, request, queryset):
        queryset.update(cooldown_until=None, error_count=0, last_error="")

    @admin.action(description="Activate selected API keys")
    def activate_keys(self, request, queryset):
        queryset.update(is_active=True)

    @admin.action(description="Deactivate selected API keys")
    def deactivate_keys(self, request, queryset):
        queryset.update(is_active=False)


class GeneratedQuestionInline(admin.TabularInline):
    model = GeneratedQuestion
    extra = 0
    fields = (
        "order",
        "question_type",
        "bloom_level",
        "difficulty",
        "question_text",
        "is_grounded",
        "quality_score",
        "is_approved",
    )


@admin.register(SourceDocument)
class SourceDocumentAdmin(admin.ModelAdmin):
    list_display = ("title", "domain", "source_type", "word_count", "created_at")
    list_filter = ("domain", "source_type")
    search_fields = ("title", "content")


@admin.register(QuestionSet)
class QuestionSetAdmin(admin.ModelAdmin):
    list_display = (
        "title",
        "strategy",
        "model_name",
        "requested_count",
        "avg_quality_score",
        "grounded_ratio",
        "created_at",
    )
    list_filter = ("strategy", "model_name", "bloom_level")
    inlines = [GeneratedQuestionInline]


@admin.register(QuizAttempt)
class QuizAttemptAdmin(admin.ModelAdmin):
    list_display = ("question_set", "student_name", "score", "total", "percentage", "created_at")


@admin.register(EvaluationRun)
class EvaluationRunAdmin(admin.ModelAdmin):
    list_display = ("name", "model_name", "sample_count", "created_at")
