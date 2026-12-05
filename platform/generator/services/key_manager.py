"""Rotatable Gemini API key pool manager backed by Django Admin (GeminiAPIKey)."""
from __future__ import annotations

from datetime import timedelta
from typing import List

from django.db.models import F, Q
from django.utils import timezone

from generator.models import GeminiAPIKey


class NoAvailableAPIKeyError(Exception):
    """Raised when no active, non-cooldown Gemini API keys exist in the database."""


def get_ordered_available_keys() -> List[GeminiAPIKey]:
    """Return active keys not in cooldown, ordered for round-robin (LRU) rotation."""
    now = timezone.now()
    qs = (
        GeminiAPIKey.objects.filter(is_active=True)
        .filter(Q(cooldown_until__isnull=True) | Q(cooldown_until__lte=now))
        .order_by(F("last_used_at").asc(nulls_first=True), "priority", "id")
    )
    keys = list(qs)
    if not keys:
        total_active = GeminiAPIKey.objects.filter(is_active=True).count()
        if total_active > 0:
            raise NoAvailableAPIKeyError(
                "The AI generation engine is temporarily busy. Please try again in a minute."
            )
        raise NoAvailableAPIKeyError(
            "The AI generation engine is not configured yet. Please contact the administrator."
        )
    return keys


def mark_key_success(key_obj: GeminiAPIKey) -> None:
    """Record successful call and move key to the back of the rotation queue."""
    now = timezone.now()
    GeminiAPIKey.objects.filter(pk=key_obj.pk).update(
        usage_count=F("usage_count") + 1,
        last_used_at=now,
        cooldown_until=None,
        last_error="",
    )


def mark_key_failure(key_obj: GeminiAPIKey, error_message: str) -> None:
    """Record an API error and place the key on temporary cooldown for automatic failover."""
    now = timezone.now()
    lower = (error_message or "").lower()

    if any(tok in lower for tok in ("429", "resource_exhausted", "quota", "rate limit")):
        cooldown_seconds = 60
    elif any(tok in lower for tok in ("401", "403", "api_key_invalid", "invalid api key", "permission")):
        cooldown_seconds = 300
    else:
        cooldown_seconds = 30

    GeminiAPIKey.objects.filter(pk=key_obj.pk).update(
        error_count=F("error_count") + 1,
        last_used_at=now,
        cooldown_until=now + timedelta(seconds=cooldown_seconds),
        last_error=(error_message or "")[:500],
    )


def has_active_api_keys() -> bool:
    return GeminiAPIKey.objects.filter(is_active=True).exists()
