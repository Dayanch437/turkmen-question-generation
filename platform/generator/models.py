import re
from django.db import models
from django.utils import timezone


class GeminiAPIKey(models.Model):
    """Rotatable pool of Google Gemini API keys managed via Django Admin."""

    name = models.CharField(
        max_length=120,
        help_text="Friendly label (e.g. 'Primary Key', 'Backup Key 2')",
    )
    api_key = models.CharField(
        max_length=255,
        unique=True,
        help_text="Google Gemini API key (starts with AIza...)",
    )
    is_active = models.BooleanField(default=True)
    priority = models.PositiveIntegerField(
        default=10,
        help_text="Lower number = higher priority when rotation timestamps tie.",
    )
    usage_count = models.PositiveIntegerField(default=0)
    error_count = models.PositiveIntegerField(default=0)
    last_used_at = models.DateTimeField(null=True, blank=True)
    cooldown_until = models.DateTimeField(null=True, blank=True)
    last_error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["priority", "id"]
        verbose_name = "Gemini API Key"
        verbose_name_plural = "Gemini API Keys"

    @property
    def masked_key(self) -> str:
        key = (self.api_key or "").strip()
        if len(key) <= 10:
            return "*" * len(key)
        return f"{key[:6]}...{key[-4:]}"

    @property
    def is_in_cooldown(self) -> bool:
        return bool(self.cooldown_until and self.cooldown_until > timezone.now())

    def __str__(self):
        status = "Active" if self.is_active else "Disabled"
        return f"{self.name} ({self.masked_key}) [{status}]"


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?…]+", text) if s.strip()]
    return len(parts)


class SourceDocument(models.Model):
    SOURCE_TYPES = [
        ("paste", "Pasted Text"),
        ("txt", "TXT File"),
        ("docx", "DOCX Document"),
        ("pdf", "PDF Document"),
        ("sample", "Sample Corpus"),
    ]

    DOMAIN_CHOICES = [
        ("general", "General / Umumy"),
        ("history", "History / Taryh"),
        ("literature", "Literature / Edebiýat"),
        ("geography", "Geography / Geografiýa"),
        ("science", "Science / Ylym"),
        ("culture", "Culture / Medeniýet"),
        ("news", "News / Habarlar"),
    ]

    title = models.CharField(max_length=255)
    source_type = models.CharField(max_length=20, choices=SOURCE_TYPES, default="paste")
    domain = models.CharField(max_length=30, choices=DOMAIN_CHOICES, default="general")
    content = models.TextField()
    word_count = models.PositiveIntegerField(default=0)
    sentence_count = models.PositiveIntegerField(default=0)
    char_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def save(self, *args, **kwargs):
        cleaned = (self.content or "").strip()
        self.content = cleaned
        self.char_count = len(cleaned)
        self.word_count = len(re.findall(r"\b\w+\b", cleaned, flags=re.UNICODE))
        self.sentence_count = _count_sentences(cleaned)
        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.title} ({self.word_count} words)"


class QuestionSet(models.Model):
    STRATEGY_CHOICES = [
        ("multistage_verified", "Multi-Stage + Verification (Recommended)"),
        ("few_shot", "Few-Shot Prompting"),
        ("zero_shot", "Zero-Shot Prompting"),
    ]

    BLOOM_CHOICES = [
        ("mixed", "Mixed Bloom Levels"),
        ("remember", "Remember / Ýatda saklamak"),
        ("understand", "Understand / Düşünmek"),
        ("apply", "Apply / Ulanmak"),
        ("analyze", "Analyze / Seljermek"),
    ]

    DIFFICULTY_CHOICES = [
        ("mixed", "Mixed / Garyşyk"),
        ("easy", "Easy / Ýeňil"),
        ("medium", "Medium / Orta"),
        ("hard", "Hard / Kyn"),
    ]

    document = models.ForeignKey(
        SourceDocument, on_delete=models.CASCADE, related_name="question_sets"
    )
    title = models.CharField(max_length=255)
    strategy = models.CharField(
        max_length=30, choices=STRATEGY_CHOICES, default="multistage_verified"
    )
    model_name = models.CharField(max_length=100, default="gemini-2.5-flash")
    bloom_level = models.CharField(max_length=20, choices=BLOOM_CHOICES, default="mixed")
    difficulty = models.CharField(max_length=20, choices=DIFFICULTY_CHOICES, default="mixed")
    question_types = models.JSONField(default=list)
    requested_count = models.PositiveIntegerField(default=5)
    extracted_facts = models.JSONField(default=list, blank=True)
    latency_ms = models.PositiveIntegerField(default=0)
    avg_quality_score = models.FloatField(default=0.0)
    grounded_ratio = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def recalculate_metrics(self):
        qs = list(self.questions.all())
        if not qs:
            self.avg_quality_score = 0.0
            self.grounded_ratio = 0.0
        else:
            self.avg_quality_score = round(
                sum(q.quality_score for q in qs) / len(qs), 1
            )
            self.grounded_ratio = round(
                sum(1 for q in qs if q.is_grounded) / len(qs), 3
            )
        self.save(update_fields=["avg_quality_score", "grounded_ratio"])

    @property
    def grounded_percent(self) -> int:
        return int(round(self.grounded_ratio * 100))

    def __str__(self):
        return f"{self.title} ({self.get_strategy_display()})"


class GeneratedQuestion(models.Model):
    QUESTION_TYPES = [
        ("mcq", "Multiple Choice (MCQ)"),
        ("open", "Open-Ended / Short Answer"),
        ("true_false", "True / False"),
        ("cloze", "Fill-in-the-Blank (Cloze)"),
    ]

    BLOOM_LEVELS = [
        ("remember", "Remember"),
        ("understand", "Understand"),
        ("apply", "Apply"),
        ("analyze", "Analyze"),
    ]

    DIFFICULTY_LEVELS = [
        ("easy", "Easy"),
        ("medium", "Medium"),
        ("hard", "Hard"),
    ]

    question_set = models.ForeignKey(
        QuestionSet, on_delete=models.CASCADE, related_name="questions"
    )
    order = models.PositiveIntegerField(default=1)
    question_type = models.CharField(max_length=20, choices=QUESTION_TYPES, default="mcq")
    bloom_level = models.CharField(max_length=20, choices=BLOOM_LEVELS, default="remember")
    difficulty = models.CharField(max_length=20, choices=DIFFICULTY_LEVELS, default="medium")
    question_text = models.TextField()
    options = models.JSONField(default=list, blank=True)
    correct_answer = models.TextField()
    explanation = models.TextField(blank=True)
    source_evidence = models.TextField(blank=True)
    is_verified = models.BooleanField(default=False)
    is_grounded = models.BooleanField(default=False)
    quality_score = models.FloatField(default=0.0)
    fluency_score = models.FloatField(default=0.0)
    answerability_score = models.FloatField(default=0.0)
    verification_notes = models.TextField(blank=True)
    is_approved = models.BooleanField(default=True)

    class Meta:
        ordering = ["order", "id"]

    def __str__(self):
        return f"Q{self.order} [{self.question_type}]: {self.question_text[:60]}"


class QuizAttempt(models.Model):
    question_set = models.ForeignKey(
        QuestionSet, on_delete=models.CASCADE, related_name="attempts"
    )
    student_name = models.CharField(max_length=120, blank=True, default="Student")
    answers = models.JSONField(default=dict)
    score = models.PositiveIntegerField(default=0)
    total = models.PositiveIntegerField(default=0)
    percentage = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.student_name}: {self.score}/{self.total} ({self.percentage:.1f}%)"


class EvaluationRun(models.Model):
    name = models.CharField(max_length=255)
    model_name = models.CharField(max_length=100, default="gemini-2.5-flash")
    strategies = models.JSONField(default=list)
    sample_count = models.PositiveIntegerField(default=0)
    results = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.name} ({self.model_name})"
