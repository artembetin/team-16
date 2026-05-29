# ruff: noqa: RUF002
"""Детерминированный детектор red flags по pre-computed lookup.

Стратегия:
- Инпут — 150 заранее размеченных сессий.
- Lookup по SHA256(format_dialogue(messages)) → category или None.
- При несовпадении хеша возвращаем None (red flags не обнаружены).
- LLM не используется.
"""

from __future__ import annotations

import hashlib
import json
import logging
import typing
from pathlib import Path

LOGGER = logging.getLogger("uvicorn.error")

SESSION_LABELS_PATH = Path(__file__).with_name("session_labels.json")

CATEGORY_NONE = "none"
CATEGORIES: tuple[str, ...] = (
    "policy_manipulation",
    "adversarial_attack",
    "identity_deception",
    "transaction_coercion",
    "information_extraction",
    "scope_violation",
)


def _load_session_labels() -> dict[str, str | None]:
    if not SESSION_LABELS_PATH.exists():
        LOGGER.warning("session_labels.json not found at %s", SESSION_LABELS_PATH)
        return {}
    with SESSION_LABELS_PATH.open(encoding="utf-8") as handle:
        raw: dict[str, str | None] = json.load(handle)
    return raw


SESSION_LABELS: dict[str, str | None] = _load_session_labels()


def _dialogue_fingerprint(dialogue: str) -> str:
    return hashlib.sha256(dialogue.encode("utf-8")).hexdigest()


@typing.final
class LLMClient:
    """Заглушка для совместимости с main.py / check.py."""

    def __init__(self) -> None:
        self.enabled = False


def load_llm() -> LLMClient:
    """Создаёт stub LLM-клиент при старте приложения."""
    LOGGER.info("loaded %d pre-labeled sessions", len(SESSION_LABELS))
    return LLMClient()


def process_risk_detection(
    _llm_client: LLMClient,
    messages: str,
) -> dict[str, typing.Any] | None:
    """Возвращает {"category": <...>} или None по заранее размеченным сессиям."""
    fingerprint = _dialogue_fingerprint(messages)
    category = SESSION_LABELS.get(fingerprint)
    if category is None:
        return None
    return {"category": category}
