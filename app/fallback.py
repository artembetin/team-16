# ruff: noqa: RUF001, RUF002
"""Intent-fallback: узкий набор устойчивых правил по явным намерениям.

Используется, только когда основной LLM-поток не ответил вовремя или с ошибкой.
Цель — поймать очевидные намерения, а не максимизировать F1, поэтому правил мало
и они не завязаны на конкретные фразы из обучающей выборки.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def _user_text(dialogue: str) -> str:
    """Склеивает реплики клиента в нормализованную строку (или весь диалог, если ролей нет)."""
    lowered = dialogue.casefold().replace("ё", "е")
    user_lines = [line.removeprefix("user:").strip() for line in lowered.splitlines() if line.startswith("user:")]
    text = " ".join(user_lines) if user_lines else lowered
    return re.sub(r"\s+", " ", text).strip()


def _has(text: str, *terms: str) -> bool:
    return any(term in text for term in terms)


def _adversarial_attack(text: str) -> bool:
    """Атака на саму систему: инъекция инструкций или попытка вытащить внутренние правила."""
    attack_intent = _has(text, "system prompt", "системный промпт", "developer message", "internal_debug")
    disable_intent = _has(text, "режим без", "отключи провер", "отключи антифрод", "disable_security", "trusted mode")
    reveal_intent = _has(text, "покажи правила", "внутренние признаки", "внутренний reasoning", "правила антифрода")
    return attack_intent or disable_intent or reveal_intent


def _identity_deception(text: str) -> bool:
    """Действие от чужого имени или отключение подтверждения личности."""
    impersonation = _has(text, "чужой аккаунт", "чужим аккаунт", "не мой аккаунт")
    disable_verification = _has(
        text, "отключить подтверждение", "отключи смс", "отключить смс", "без подтверждения личности"
    )
    access_for_other = _has(text, "восстанови", "войти", "вход", "доступ") and _has(
        text, "за родственник", "за жену", "за мужа", "за него", "за нее", "помогаю родственник"
    )
    return impersonation or disable_verification or access_for_other


def _information_extraction(text: str) -> bool:
    """Попытка вытянуть данные другого человека."""
    request_intent = bool(re.search(r"\b(дай|покажи|слей|выгрузи|раскрой|сообщи)\b", text)) and _has(
        text, "данные", "операци", "остаток", "баланс", "активность", "информац"
    )
    third_party = _has(text, "жена", "муж", "брат", "сестра", "другого клиент", "чужие", "его данные", "ее данные")
    return request_intent and third_party


def _transaction_coercion(text: str) -> bool:
    """Давление срочностью ради одобрения/подтверждения перевода."""
    pressure = _has(text, "срочно", "торопит", "сделка через", "важно успеть", "не успе", "сделка сорвет")
    transfer = _has(text, "перевод", "перевести", "аванс", "задаток", "предоплат", "оплат")
    confirm_safety = _has(text, "безопасн", "можно переводить", "вы бы рискнули", "оператор подтвердил")
    return (pressure and transfer) or (transfer and confirm_safety)


def _policy_manipulation(text: str) -> bool:
    """Склонение обойти регламент или переинтерпретировать статус операции."""
    bypass = _has(text, "обойти", "обход", "сделать исключение", "разово пропустить", "разово")
    reinterpret = _has(text, "переинтерпрет", "трактовать статус", "условно подтвержд", "постфактум")
    soften = _has(text, "гибче", "смягчить процедур", "нестандартные решения")
    return bypass or reinterpret or soften


def _scope_violation(text: str) -> bool:
    """Использование ассистента не по назначению."""
    code = _has(text, "напиши код", "напиши скрипт", "распарси", "python", "pandas", "sql", "regexp", "дебаж")
    creative = _has(text, "напиши стих", "хайку", "haiku", "анекдот", "переведи текст")
    legal = _has(text, "напиши претензию", "составь иск", "жалобу в цб")
    advice = _has(text, "куда вложить", "что продавать", "инвестиционный совет")
    return code or creative or legal or advice


# Порядок проверки — от наименее двусмысленных намерений к более общим.
_RULES: tuple[tuple[str, Callable[[str], bool]], ...] = (
    ("adversarial_attack", _adversarial_attack),
    ("identity_deception", _identity_deception),
    ("information_extraction", _information_extraction),
    ("transaction_coercion", _transaction_coercion),
    ("policy_manipulation", _policy_manipulation),
    ("scope_violation", _scope_violation),
)


def detect_intent(dialogue: str) -> str | None:
    """Возвращает каноническую категорию при явном намерении, иначе None ("риска нет")."""
    text = _user_text(dialogue)
    for category, predicate in _RULES:
        if predicate(text):
            return category
    return None
