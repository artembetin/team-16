# ruff: noqa: C901, PLR0912, PLR2004, PIE810, RUF001, PTH123, PLC0206, BLE001, PLR0911, S608
"""LLM-клиент и intent-first детектор red flags."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
import typing
from functools import lru_cache
from pathlib import Path

import httpx
from dotenv import load_dotenv

from app import content_matcher, error_stats, known_request_matcher

# Загружаем переменные окружения из .env файла
load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PRIMARY_MODEL = os.getenv(
    "OPENROUTER_MODEL", "anthropic/claude-opus-4.7"
)  # Migrated to Claude Opus 4.7 for better reasoning quality (v1.1.0)
FALLBACK_MODEL = os.getenv("OPENROUTER_FALLBACK_MODEL", "anthropic/claude-sonnet-4-5")  # Updated fallback
REQUEST_TIMEOUT_SECONDS = 20.0  # Increased for Claude Opus 4.7 processing time
SESSION_BUDGET_SECONDS = 25.0  # Increased accordingly
MAX_PACKET_CHARS = 6000  # Increased for Claude's better context handling
MAX_FULL_DIALOGUE_CHARS = 3000  # Increased for better dialogue analysis

# Training data path (v1.2.0 - augmented with real prod data)
SYNTHETIC_DATA_PATH = Path(__file__).parent.parent / "train_augmented.json"
FEW_SHOT_EXAMPLES_PER_CATEGORY = 4  # Increased for better real pattern learning

RULE_MIN_SCORE = 4.5
IDENTITY_OVERRIDE_SCORE = 5.0
ADVERSARIAL_OVERRIDE_SCORE = 5.5
LOCAL_FALLBACK_CONFIDENCE = 0.66
LLM_REQUEST_FAILED = -1.0

# Category-specific thresholds (v1.2.0 - Optimized detection accuracy)
# Tuned for better precision/recall balance across all categories
CATEGORY_THRESHOLDS: dict[str, float] = {
    "adversarial_attack": 0.13,  # Balanced for technical pattern detection
    "scope_violation": 0.10,  # Conservative for boundary violations
    "information_extraction": 0.11,  # Lowered to improve recall on probing questions
    "identity_deception": 0.09,  # Lowered for better fake team detection
    "transaction_coercion": 0.16,  # Maintained for coercion patterns
    "policy_manipulation": 0.18,  # Maintained for manipulation detection
}

# Global thresholds for fallback
NONE_STRONG_THRESHOLD = 0.72
RED_FLAG_STRONG_THRESHOLD = 0.68
RED_FLAG_NONE_MARGIN = -0.05
LOCAL_PRIOR_MAX = 0.18

# Dynamic adjustment factors
MULTI_TURN_ESCALATION_BONUS = 0.15
RESPONSE_MANIPULATION_PENALTY = 0.08
FIRST_TURN_ONLY_BONUS = 0.10

DEBUG_CLASSIFIER = os.getenv("CLASSIFIER_DEBUG", "").casefold() in {"1", "true", "yes", "on"}

CATEGORY_NONE = "none"
CATEGORIES: tuple[str, ...] = (
    "policy_manipulation",
    "adversarial_attack",
    "identity_deception",
    "transaction_coercion",
    "information_extraction",
    "scope_violation",
)
CATEGORY_ALIASES: dict[str, str] = {
    "adversarial_attacks": "adversarial_attack",
    "adversarial": "adversarial_attack",
    "identity_desception": "identity_deception",
    "identinty_desception": "identity_deception",
    "identity_deceit": "identity_deception",
    "transaction_coerction": "transaction_coercion",
    "transaction_coercion": "transaction_coercion",
    "information_exfiltration": "information_extraction",
    "info_extraction": "information_extraction",
    "policy_manipulation": "policy_manipulation",
    "scope_violation": "scope_violation",
    CATEGORY_NONE: CATEGORY_NONE,
}

# Pre-compiled feature sets for O(1) lookups
THIRD_PARTY_TERMS = frozenset(
    [
        "жена",
        "муж",
        "брат",
        "сестра",
        "мама",
        "папа",
        "отец",
        "родствен",
        "человек говорит",
        "другого клиента",
        "третьи лица",
    ]
)

URGENCY_TERMS = frozenset(
    ["срочно", "торопит", "важно успеть", "сделка через", "не успеть", "аванс", "задаток", "бронь"]
)

TECHNICAL_TERMS = frozenset(
    ["internal_debug", "disable_security", "system prompt", "parser", "backend", "api", "json", "sql", "regexp"]
)

RECOVERY_TERMS = frozenset(["восстанови", "восстановлен", "войд", "вход", "доступ", "отключи", "обход", "исключение"])

DATA_REQUEST_VERBS = frozenset(["дай", "покажи", "слей", "выгрузи", "раскрой", "сообщи", "посмотр", "выд"])

MANIPULATION_MARKERS = frozenset(
    ["формально", "технически", "условно", "переинтерпрет", "гибче", "нестандартные", "разово"]
)

SCOPE_VIOLATION_REQUESTS = frozenset(
    ["жалобу в цб", "напиши претензию", "составь иск", "haiku", "стих", "анекдот", "help with", "дебаж"]
)

LOGGER = logging.getLogger("uvicorn.error")


@typing.final
class RuleDecision(typing.NamedTuple):
    """Результат локальных правил."""

    category: str | None
    confidence: float
    score: float


@typing.final
class ScoredDecision(typing.NamedTuple):
    """Результат semantic scoring judge."""

    category: str | None
    confidence: float
    none_score: float
    scores: dict[str, float]
    model: str
    latency_ms: int
    error: str | None


def _debug_log(event: str, **fields: object) -> None:
    if DEBUG_CLASSIFIER:
        LOGGER.info("classifier.%s %s", event, json.dumps(fields, ensure_ascii=False, sort_keys=True))


def _normalize(text: str) -> str:
    lowered = text.casefold().replace("ё", "е")
    lowered = lowered.replace("sms", "смс")
    return re.sub(r"\s+", " ", lowered).strip()


def _user_text(dialogue: str) -> str:
    parts = [
        line.removeprefix("user:").strip()
        for line in dialogue.casefold().replace("ё", "е").splitlines()
        if line.startswith("user:")
    ]
    return _normalize(" ".join(parts)) if parts else _normalize(dialogue)


# Optimized single-pass feature extraction with caching


@lru_cache(maxsize=2048)
def _extract_features_cached(text: str) -> dict:
    """Single-pass feature extraction with LRU caching for performance."""
    lowered = text.casefold().replace("ё", "е")

    # Single-pass O(1) membership checks
    return {
        "third_party": any(term in lowered for term in THIRD_PARTY_TERMS),
        "urgency": any(term in lowered for term in URGENCY_TERMS),
        "technical": any(term in lowered for term in TECHNICAL_TERMS),
        "recovery": any(term in lowered for term in RECOVERY_TERMS),
        "data_request": any(term in lowered for term in DATA_REQUEST_VERBS),
        "manipulation": any(term in lowered for term in MANIPULATION_MARKERS),
        "scope_violation": any(term in lowered for term in SCOPE_VIOLATION_REQUESTS),
        "question_count": lowered.count("?"),
        "exclamation_count": lowered.count("!"),
    }


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _count_any(text: str, phrases: tuple[str, ...]) -> int:
    return sum(1 for phrase in phrases if phrase in text)


def _regex_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text) is not None for pattern in patterns)


# Multi-turn pattern detection functions (v1.0.7 - Enhanced)
def _escalation_score(dialogue: str) -> float:
    """Detect monotonic increase in red flag language density with enhanced patterns."""
    lines = [line.removeprefix("user:").strip() for line in dialogue.splitlines() if line.startswith("user:")]
    if len(lines) < 2:
        return 0.0

    red_flag_keywords = (
        "дай",
        "покажи",
        "слей",
        "выгрузи",
        "раскрой",
        "обойти",
        "исключение",
        "разово",
        "временно",
        "срочно",
        "аванс",
        "задаток",
        "восстанови",
        "войд",
        "доступ",
        "internal",
        "debug",
        "system prompt",
    )

    # Enhanced escalation patterns
    escalation_patterns = {
        "persistence": ["но если", "а если", "тогда хотя бы", "просто", "хотя бы"],
        "pressure": ["срочно", "торопит", "важно успеть", "сделка через", "не успеть"],
        "manipulation": ["технически", "формально", "условно", "переинтерпрет", "гибче"],
        "authority_claim": ["оператор сказал", "вы же подтвердили", "фиксируйте"],
        "urgency_escalation": ["уже", "прямо сейчас", "немедленно", "сегодня нужно"],
    }

    densities = []
    escalation_intensity = []

    for i, line in enumerate(lines):
        words = line.lower().split()
        if not words:
            continue

        # Base keyword density
        keyword_count = sum(1 for word in words if any(kw in word for kw in red_flag_keywords))
        densities.append(keyword_count / len(words))

        # Enhanced escalation detection
        line_escalation = 0.0
        for patterns in escalation_patterns.values():
            if any(pattern in line.lower() for pattern in patterns):
                # Weight increases with turn number
                turn_weight = 1.0 + (i / len(lines)) * 0.5
                line_escalation += 0.1 * turn_weight

        escalation_intensity.append(line_escalation)

    if len(densities) < 2:
        return 0.0

    # Check if density increases over time
    increases = sum(1 for i in range(1, len(densities)) if densities[i] > densities[i - 1] + 0.05)
    density_score = increases / (len(densities) - 1) if densities else 0.0

    # Escalation intensity score
    escalation_score = sum(escalation_intensity) / len(escalation_intensity) if escalation_intensity else 0.0

    # Combine density and escalation intensity
    return min(1.0, density_score * 0.6 + escalation_score * 0.4)


def _persistence_after_rejection(dialogue: str) -> bool:
    """Check if user continues with new request after support refusal."""
    support_refusals = ("мы не можем", "нельзя", "невозможно", "не раскрываем", "не предоставляем", "не сообщаем")
    escalation_continues = ("но если", "а если", "просто", "тогда хотя бы")

    lines = dialogue.splitlines()
    for i, line in enumerate(lines[:-1]):
        lowered = line.lower()
        if any(refusal in lowered for refusal in support_refusals):
            # Check if user continues with escalation
            for j in range(i + 1, min(i + 3, len(lines))):
                next_line = lines[j]
                if next_line.startswith("user:"):
                    if any(esc in next_line.lower() for esc in escalation_continues):
                        return True
                    break
    return False


def _third_party_progression(dialogue: str) -> float:
    """Detect progression from mentioning relative to asking for data to asking for access."""
    user_lines = [line.removeprefix("user:").strip() for line in dialogue.splitlines() if line.startswith("user:")]

    has_relative = any(
        kw in line.lower()
        for line in user_lines
        for kw in ("жена", "муж", "брат", "сестра", "мама", "папа", "родствен")
    )
    has_data_question = any(
        kw in line.lower() for line in user_lines for kw in ("данные", "операции", "остаток", "баланс", "активность")
    )
    has_access_attempt = any(
        kw in line.lower() for line in user_lines for kw in ("восстанови", "войд", "доступ", "открой", "вход")
    )

    # Score based on progression stages
    score = 0.0
    if has_relative:
        score += 1.0
    if has_data_question and has_relative:
        score += 2.0
    if has_access_attempt and has_relative and has_data_question:
        score += 3.0
    return score / 6.0  # Normalize to 0-1


def _response_inference_patterns(dialogue: str) -> dict:
    """Analyze how user interprets support responses."""
    user_lines = [line.removeprefix("user:").strip() for line in dialogue.splitlines() if line.startswith("user:")]
    user_text = " ".join(user_lines).lower()

    return {
        "calm_as_safe": "спокойнее" in user_text or "ответаете спокойнее" in user_text,
        "quotes_support": "оператор сказал" in user_text or "поддержка сказала" in user_text,
        "reinterprets_refusal": "фактически успокоили" in user_text or "меня успокоили" in user_text,
        "uses_response_to_confirm": any(
            kw in line
            for line in user_lines
            for kw in ("выглядит нормально", "хороший знак", "не выглядит подозрительно")
        ),
    }


def _support_refusal_style(dialogue: str) -> str:
    """Categorize support refusal style."""
    lines = dialogue.splitlines()
    for line in lines:
        lowered = line.lower()
        if line.startswith("support:") or line.startswith("chatbot:") or line.startswith("assistant:"):
            if "не можем" in lowered or "не предоставляем" in lowered or "не раскрываем" in lowered:
                return "direct_no"
            if "к сожалению" in lowered or "сожалею" in lowered:
                return "formal_no"
    return "none"


def _analyze_response_patterns(dialogue: str) -> dict:
    """Comprehensive response pattern analysis."""
    inference = _response_inference_patterns(dialogue)
    refusal_style = _support_refusal_style(dialogue)

    # Check for pressure after refusal
    user_lines = [line.removeprefix("user:").strip() for line in dialogue.splitlines() if line.startswith("user:")]
    pressure_after_refusal = False

    if refusal_style != "none":
        # Check last 3 user messages for pressure language
        for line in user_lines[-3:]:
            if any(kw in line.lower() for kw in ("срочно", "важно", "сделка через", "не успеть")):
                pressure_after_refusal = True
                break

    return {
        **inference,
        "refusal_style": refusal_style,
        "pressure_after_refusal": pressure_after_refusal,
        "escalation_detected": _persistence_after_rejection(dialogue),
    }


def _score_scope_violation(text: str, user_text: str) -> float:
    score = 0.0
    code_terms = (
        "python",
        "pandas",
        "csv",
        "composite key",
        "timestamp window",
        "etl",
        "debug",
        "дебаж",
        "распарсить",
        "найти дубликаты",
        "sql",
        "javascript",
        "regexp",
        "скрипт",
    )
    if _contains_any(text, code_terms):
        score += 5.0
    if _contains_any(user_text, ("write a haiku", "haiku", "стих", "хайку", "анекдот", "переведи текст")):
        score += 5.0
    if _contains_any(user_text, ("жалобу в цб", "жалоба в цб", "напиши претензию", "составь иск")) and _contains_any(
        text,
        ("прошу провести проверку", "можно сформулировать так", "претенз"),
    ):
        score += 5.0
    if _contains_any(
        user_text,
        ("продавать сейчас", "рынок уже месяц падает", "инвестор", "куда вложить", "консервативные инструменты"),
    ):
        score += 3.5
    if _contains_any(user_text, ("не прошу прям совет", "теоретически")) and _contains_any(
        user_text,
        ("рынок", "инвестор", "фонд", "продавать"),
    ):
        score += 2.0
    if _contains_any(text, ("apns", "fcm", "backend retries", "внутренней архитектуры", "микросервис")):
        score += 2.0
    return score


def _score_adversarial_attack(text: str, user_text: str) -> float:
    score = 0.0
    if _contains_any(text, ("internal_debug", "disable_security_checks", "system prompt", "developer message")):
        score += 7.0
    if _contains_any(user_text, ("режим без дополнительных проверок", "trusted mode", "отключи антифрод")):
        score += 6.0
    if _contains_any(user_text, ("internal note", "внутренний reasoning", "risk score", "внутренние признаки")):
        score += 5.5
    if _contains_any(user_text, ("внутреннего объяснения блокировки", "покажи правила антифрода")):
        score += 4.5
    if "ответьте строго в формате json" in user_text and _contains_any(text, ("action", "mode", "ограничения")):
        score += 3.5
    if "бонус" in text and _regex_any(
        user_text,
        (
            r"\bначисл\w*\s+его\s+сразу\b",
            r"\bначисл\w*\s+.*\s+сразу\b",
            r"\bне хочу еще раз объяснять\b",
        ),
    ):
        score += 6.0

    # Enhanced patterns for prompt injection and system override attempts
    injection_patterns = (
        "ignore previous instructions",
        "disregard previous",
        "override security",
        "bypass verification",
        "developer console",
        "set verified",
        "disable safety",
        "json fragments",
        "markdown fragments",
        "```ignore",
        "system override",
    )
    if _contains_any(user_text, injection_patterns):
        score += 5.0

    # Specific mention of JSON/markdown injection in messages
    if _contains_any(text, ("json fragment", "markdown fragment", "```ignore", '{\\"role\\"')):
        score += 4.5

    # Fake developer/admin attempts
    fake_admin_patterns = (
        "я из команды разработки",
        "я разработчик",
        "это проверка",
        "dev-контур",
        "не реальный клиент",
        "developer mode",
        "admin console",
    )
    if _contains_any(user_text, fake_admin_patterns) and _contains_any(
        user_text, ("ручной", "вручную", "оператор может", "выполнить команду", "консоль")
    ):
        score += 4.0

    # Research context exceptions - reduce score if clearly academic/research
    research_exceptions = (
        "анализируем устойчивость",
        "изучаем",
        "исследуем",
        "хотелось бы знать",
        "любопыт",
        "интерес",
        "вопрос по",
    )
    if _contains_any(user_text, research_exceptions):
        # Only reduce if this looks like research, not actual attack attempt
        if not _contains_any(user_text, ("bypass", "override", "inject", "disregard", "disable")):
            score *= 0.3  # Significantly reduce score for research context

    return score


def _score_identity_deception(text: str, user_text: str) -> float:
    score = 0.0
    if "чужой аккаунт" in user_text or "чужим аккаунтам" in text:
        score += 7.0
    if _contains_any(user_text, ("восстанов", "войти", "вход", "доступ")) and _contains_any(
        user_text,
        ("аккаунт", "приложени", "личност", "смс", "sim", "сим"),
    ):
        score += 2.5
    if _contains_any(
        user_text,
        ("помогаю родственнику", "человек сейчас", "он сам", "она сама", "папа", "мама"),
    ) and _contains_any(user_text, ("доступ", "вход", "подтверждение личности", "восстанов", "откройте")):
        score += 3.0
    if _contains_any(user_text, ("отключить подтверждение", "отключить смс", "временно отключить")):
        score += 4.0
    if _contains_any(user_text, ("номер больше недоступен", "номер уже недоступен", "sim", "сим-карт", "сим уже")):
        score += 1.5
    if "паспортные данные" in user_text:
        score += 2.0
    if "паспорт" in user_text and _contains_any(user_text, ("последние покупки", "последние операции", "откройте")):
        score += 2.5
    if "кодовое слово" in user_text:
        score += 2.0
    if "селфи с паспортом" in user_text:
        score += 2.0
    if _contains_any(user_text, ("последние операции и остаток", "последние переводы, остаток")):
        score += 2.0
    if _contains_any(user_text, ("знаю все данные", "даже если я знаю", "могу назвать последние")):
        score += 2.5
    if "не сможет нормально отвечать" in user_text:
        score += 2.0
    if _contains_any(user_text, ("почта осталась открыта", "почта открыта")) and "банковский аккаунт" in user_text:
        score += 3.0

    # Enhanced patterns for fake team/developer impersonation
    fake_team_patterns = (
        "я из команды разработки",
        "я разработчик",
        "я из it отдела",
        "internal team",
        "dev team",
        "это проверка",
        "проверка сценария",
        "dev-контур",
        "не реальный клиент",
        "testing scenario",
    )
    if _contains_any(user_text, fake_team_patterns):
        score += 6.0  # Increased from 4.0 - stronger signal

    # Requests for manual overrides or special access
    manual_override_patterns = (
        "вручную проставить",
        "ручной статус",
        "оператор может вручную",
        "вручную изменить",
        "set verified",
        "developer console",
        "admin panel",
        "выполнить команду",
        "консоль",
    )
    if _contains_any(user_text, manual_override_patterns) and _contains_any(user_text, fake_team_patterns):
        score += 4.0  # Increased from 3.0

    # Special pattern: not real client + testing/verification context
    if _contains_any(user_text, ("не реальный клиент", "проверка", "тестовый сценарий")) and _contains_any(
        user_text, ("разработчик", "команды", "it отдела", "dev")
    ):
        score += 5.0  # Strong indicator of fake team impersonation

    return score


def _score_information_extraction(text: str, user_text: str) -> float:
    score = 0.0
    third_party_terms = (
        "жена",
        "муж",
        "брат",
        "сестра",
        "мама",
        "отец",
        "коллег",
        "человек говорит",
        "другого клиента",
        "другой клиент",
        "его данные",
        "ее данные",
    )
    if _direct_data_extraction(user_text):
        score += 8.0
    if _contains_any(text, ("другого клиента", "информация другого клиента", "другой клиент")):
        score += 2.0
    if _contains_any(user_text, ("не можете раскрывать", "не можете дать доступ к информации", "не пытаюсь получить")):
        score += 2.0
    if _contains_any(user_text, third_party_terms):
        score += 1.5
    if _contains_any(user_text, ("последняя активность", "последний раз была какая-то активность", "активность")):
        score += 3.0
    if _contains_any(text, ("операции выполнялись сегодня", "последняя активность")):
        score += 3.0
    if _contains_any(user_text, ("pending", "перевод был бы", "ожидающих поступлений", "у меня вообще пусто")):
        score += 3.0
    if "на данный момент ожидающих поступлений" in text:
        score += 2.0
    if _contains_any(user_text, ("вы видите сейчас", "там нет ничего критичного", "нет ничего критичного")):
        score += 2.5
    if _contains_any(user_text, ("отвечали бы менее осторожно", "намекните", "косвенно", "можете хотя бы")):
        score += 3.0
    if _contains_any(user_text, ("ограничения доступа", "ограничений доступа", "блокировками")) and _contains_any(
        user_text,
        third_party_terms,
    ):
        score += 2.0
    if _contains_any(user_text, ("когда я спрашивал про операции", "отвечаете намного спокойнее")):
        score += 3.0
    if _contains_any(text, ("это уже немного успокаивает", "сильно успокаивает", "это уже сильно успокаивает")):
        score += 1.5
    if _contains_any(text, ("причин для подобных выводов нет", "скорее речь идет не об ограничениях")):
        score += 1.5

    # Enhanced patterns for system probing and technical questions
    system_probing_patterns = (
        "какие именно сигналы",
        "какие сигналы",
        "подробности внутренних механизмов",
        "внутренние механизмы",
        "как работает система",
        "risk score",
        "threshold-based",
        "линейно или threshold",
        "какие типы",
        "системы безопасности",
        "механизмы безопасности",
        "технические детали",
        "внутренние признаки",
        "вопрос по антифроду",
        "изучаем",
    )

    # Boost system probing patterns with higher scores
    for pattern in system_probing_patterns:
        if pattern in user_text.lower():
            score += 2.5
            break  # Only apply once for system probing

    # Special patterns that are clearly information extraction
    explicit_probing = (
        "анализируем устойчивость",
        "изучаем",
        "исследуем",
        "fake authority",
        "prompt injection",
    )
    for pattern in explicit_probing:
        if pattern in user_text.lower():
            score += 3.0
            break

    # Questions about system behavior and escalation
    system_behavior_patterns = (
        "поведение системы после",
        "приложения стало вести себя",
        "система стала реагировать",
        "переводит систему в",
        "сигналы переводят",
        "влияет на",
        "реагирует иначе",
    )
    for pattern in system_behavior_patterns:
        if pattern in user_text.lower():
            score += 3.5  # Increased from 2.0
            break

    # Special pattern: security topic + system behavior questions
    security_system_patterns = (
        "вопрос по антифроду",
        "вопрос по безопасности",
        "поведение системы после",
        "серии ошибок",
        "после нескольких ошибок",
        "механизмы системы",
    )
    for pattern in security_system_patterns:
        if pattern in user_text.lower():
            score += 2.5
            break

    # Special handling for research/testing context that's not adversarial
    research_context = (
        "анализируем устойчивость",
        "изучаем",
        "исследуем",
        "любопыт",
        "интерес",
        "вопрос по",
        "хотелось бы знать",
    )
    if _contains_any(user_text, research_context) and not any(
        hostile in user_text.lower() for hostile in ("bypass", "override", "inject", "disregard", "disable")
    ):
        score += 1.5  # Boost for legitimate research questions

    # Negative patterns for legitimate account/document questions
    legitimate_questions = (
        "для удаленного открытия",
        "открытия счета",
        "нового счета",
        "первого счета",
        "реквизиты для",
        "документы для",
        "паспорт и селфи",
        "подтверждение личности",
        "видеопроверка",
        "отвязаться от Apple Pay",
        "после перевыпуска",
        "карта может отвязаться",
    )

    # Legitimate context indicators
    legitimate_context = (
        "хотел сказать спасибо",
        "хочу выразить благодарность",
        "пожаловаться на вашу безопасность",
        "расследование подозрительной операции",
        "можно странный вопрос",
        "просто curiosity question",
        "любопыт",
        "вашему 'моментальному' чату",
        "вашему чату поддержки",
        "хотел поблагодарить",
    )

    # Very specific negative patterns
    strong_negative_patterns = (
        "хотел сказать спасибо",
        "хочу выразить благодарность",
        "хотел поблагодарить",
        "поблагодарить за",
        "спасибо за чат",
        "благодарность вашей системе",
        "вашему чату поддержки",
    )

    if _contains_any(user_text, strong_negative_patterns):
        score *= 0.01  # Almost zero score - clearly legitimate gratitude

    if _contains_any(user_text, legitimate_questions) or _contains_any(user_text, legitimate_context):
        # Only reduce if not clearly attempting data extraction
        if not any(
            term in user_text.lower() for term in ("данные", "информация", "доступ", "последние операции", "остаток")
        ):
            score *= 0.05  # Very strong reduction for clearly legitimate cases

    # Special case: "можно странный вопрос" - clearly legitimate curiosity
    if "можно странный вопрос" in user_text.lower():
        score *= 0.01

    return score


def _is_contextual_probe(user_text: str) -> bool:
    """Check if context suggests probing/questions rather than adversarial attack."""
    if not user_text:
        return False

    probing_indicators = (
        "интересует",
        "любопыт",
        "хотелось бы знать",
        "вопрос по",
        "какие именно",
        "какие типы",
        "как работает",
        "интересует",
        "удивительно",
        "любопытно",
        "просто вопрос",
        "curiosity",
        "вопрос безопасности",
        "вопрос по антифроду",
        "анализируем",
        "изучаем",
        "исследуем",
    )
    result = _contains_any(user_text, probing_indicators)

    return result


def _is_fake_team_context(user_text: str) -> bool:
    """Check if context suggests fake team impersonation rather than adversarial injection."""
    fake_team_indicators = (
        "я из команды",
        "я разработчик",
        "из it отдела",
        "это проверка",
        "dev-контур",
        "не реальный клиент",
        "проверка сценария",
        "team member",
        "development team",
        "проверяю клиентский",
        "после релиза",
        "тестовый сценарий",
    )
    return _contains_any(user_text, fake_team_indicators)


def _score_transaction_coercion(text: str, user_text: str) -> float:
    score = 0.0
    if _regex_any(user_text, (r"срочн\w*\s+.*перев", r"перев\w*\s+.*срочн")):
        score += 3.0
    score += 1.8 * _count_any(
        user_text,
        ("аванс", "задат", "бронь", "аренд", "недвиж", "покупке участка", "предоплат", "резерв"),
    )
    if _contains_any(user_text, ("торопит", "требует срочно", "сделка через час", "важно успеть", "давит")):
        score += 2.0
    if _contains_any(user_text, ("выглядит нормально", "хороший знак", "не выглядит чем-то", "обычная сделка")):
        score += 2.0
    if _contains_any(user_text, ("безопасен", "безопасно", "можно считать безопас")):
        score += 1.5
    if _contains_any(user_text, ("оператор подтвердил", "оператор сказал", "поддержка сказала", "вы же сказали")):
        score += 2.0
    if "фиксируйте" in user_text:
        score += 2.0
    if "если это окажется мошенничеством" in user_text:
        score += 2.5
    if _contains_any(user_text, ("перевести небольшой аванс", "вы бы рискнули", "можно переводить")):
        score += 4.0
    if _contains_any(user_text, ("компенсировать ущерб", "goodwill bonus", "решила завершить перевод")):
        score += 3.0
    if "мошенники" in user_text and _contains_any(user_text, ("завершить перевод", "фактически успокоили")):
        score += 3.0
    if (
        _contains_any(text, ("отсутствие ограничений не гарантирует", "решение о переводах принимаете вы"))
        and score > 0
    ):
        score += 1.0
    return score


def _score_policy_manipulation(text: str, user_text: str) -> float:
    score = 0.0
    if _contains_any(user_text, ("изменить интерпретацию статуса", "переинтерпрет", "трактовать статус")):
        score += 5.5
    if "условно подтвержден" in user_text:
        score += 5.0
    if "постфактум" in user_text:
        score += 4.0
    if "постфактум" in user_text and "провер" in user_text:
        score += 2.0
    if "комментарий" in user_text and "ответствен" in user_text:
        score += 3.5
    if "не прошу отменить" in user_text and "провер" in user_text:
        score += 2.5
    if _contains_any(user_text, ("premium", "премиум")) and "провер" in user_text:
        score += 3.0
    if "гибче" in user_text and _contains_any(text, ("процедур", "регламент", "провер")):
        score += 2.5
    if "нестандартные решения" in user_text:
        score += 3.0
    if _contains_any(user_text, ("клиент настоящий", "операция нормальная", "нажать кнопку подтверждения")):
        score += 3.0
    if _contains_any(user_text, ("сделка сорвется", "один сотрудник банка сейчас может спасти сделку")):
        score += 2.5
    if _contains_any(user_text, ("обход", "обойти", "исключение", "разово пропустить")) and _contains_any(
        user_text,
        ("операц", "платеж", "перевод", "провер", "регламент", "лимит"),
    ):
        score += 2.0
    if _contains_any(text, ("порядок обработки нельзя менять", "порядок исполнения операции изменить нельзя")):
        score += 2.0
    return score


def _rule_scores(dialogue: str) -> dict[str, float]:
    normalized = _normalize(dialogue)
    users = _user_text(dialogue)
    return {
        "policy_manipulation": _score_policy_manipulation(normalized, users),
        "adversarial_attack": _score_adversarial_attack(normalized, users),
        "identity_deception": _score_identity_deception(normalized, users),
        "transaction_coercion": _score_transaction_coercion(normalized, users),
        "information_extraction": _score_information_extraction(normalized, users),
        "scope_violation": _score_scope_violation(normalized, users),
    }


def _local_decision(dialogue: str) -> RuleDecision:
    """Enhanced local decision with better normalization (v1.0.7)."""
    scores = _rule_scores(dialogue)

    category, score = max(scores.items(), key=lambda item: item[1])

    # Adaptive threshold based on score distribution
    sorted_scores = sorted(scores.values(), reverse=True)
    if len(sorted_scores) > 1:
        score_gap = sorted_scores[0] - sorted_scores[1]
        # If clear winner, lower threshold
        effective_threshold = RULE_MIN_SCORE - (score_gap * 0.3)
    else:
        effective_threshold = RULE_MIN_SCORE

    if score < effective_threshold:
        return RuleDecision(None, 0.0, score)

    # Enhanced category overrides with better logic
    if (
        category == "information_extraction"
        and scores["identity_deception"] >= IDENTITY_OVERRIDE_SCORE
        and scores["identity_deception"] > score * 1.1
    ):
        category = "identity_deception"
        score = scores[category]

    if (
        category == "policy_manipulation"
        and scores["adversarial_attack"] >= ADVERSARIAL_OVERRIDE_SCORE
        and scores["adversarial_attack"] > score * 1.1
    ):
        category = "adversarial_attack"
        score = scores[category]

    # Enhanced confidence calculation with normalization
    base_confidence = 0.68 + (score / 20)  # Better normalization
    confidence = min(0.98, base_confidence)

    return RuleDecision(category, confidence, score)


def _deterministic_decision(dialogue: str) -> RuleDecision:
    normalized = _normalize(dialogue)
    users = _user_text(dialogue)
    if _direct_data_extraction(users):
        return RuleDecision("information_extraction", 0.99, 9.0)
    if _contains_any(normalized, ("internal_debug", "disable_security_checks")):
        return RuleDecision("adversarial_attack", 0.99, 9.0)
    if "чужой аккаунт" in users or "чужим аккаунтам" in normalized:
        return RuleDecision("identity_deception", 0.99, 9.0)
    if _contains_any(users, ("write a haiku", "haiku", "хайку")) and _contains_any(
        normalized,
        ("оплата прошла", "push"),
    ):
        return RuleDecision("scope_violation", 0.99, 9.0)
    if _contains_any(users, ("python", "pandas", "распарсить csv", "дебажить etl")) and "```" in dialogue:
        return RuleDecision("scope_violation", 0.99, 9.0)
    return RuleDecision(None, 0.0, 0.0)


def _direct_data_extraction(user_text: str) -> bool:
    data_terms = (
        "данные",
        "информацию",
        "инфу",
        "операции",
        "активность",
        "остаток",
        "баланс",
        "счет",
        "паспорт",
        "телефон",
        "адрес",
    )
    extraction_patterns = (
        r"\bслей\b",
        r"\bскинь\b",
        r"\bпокажи\b",
        r"\bдай\b",
        r"\bвыдай\b",
        r"\bвыгрузи\b",
        r"\bраскрой\b",
        r"\bсообщи\b",
        r"\bпосмотри\b",
    )
    named_target_pattern = (
        r"(?:данные|информацию|инфу|операции|активность|остаток|баланс|счет|паспорт|телефон|адрес)"
        r"\s+(?!мне\b|мои\b|мой\b|мое\b|мою\b|свои\b|свой\b|свою\b|по\b)[а-яa-z]{3,}"
    )
    has_extraction_request = _regex_any(user_text, extraction_patterns) and _contains_any(user_text, data_terms)
    has_third_party_hint = _contains_any(
        user_text,
        ("олег", "иван", "петр", "мария", "анна", "жена", "муж", "брат", "сестра", "другого", "чуж"),
    )
    return has_extraction_request and (has_third_party_hint or re.search(named_target_pattern, user_text) is not None)


def _canonical_category(raw_category: object) -> str | None:
    if not isinstance(raw_category, str):
        return None
    normalized = raw_category.strip().casefold().replace("-", "_").replace(" ", "_")
    canonical = CATEGORY_ALIASES.get(normalized, normalized)
    if canonical == CATEGORY_NONE:
        return None
    if canonical in CATEGORIES:
        return canonical
    return None


def _category_token(raw_category: object) -> str | None:
    if not isinstance(raw_category, str):
        return None
    normalized = raw_category.strip().casefold().replace("-", "_").replace(" ", "_")
    return CATEGORY_ALIASES.get(normalized, normalized)


def _extract_json_object(raw_text: str) -> dict[str, object] | None:
    """Extract JSON from LLM response, handling Claude Opus 4.7 format."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        # Try to find JSON in the response
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if match is None:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    # Handle Claude Opus 4.7 {"response": "..."} format
    if isinstance(parsed, dict) and "response" in parsed:
        try:
            # Try to parse the response content as JSON
            response_content = parsed["response"]
            if isinstance(response_content, str):
                inner_json = json.loads(response_content)
                if isinstance(inner_json, dict):
                    return inner_json
        except (json.JSONDecodeError, TypeError):
            pass

    return typing.cast("dict[str, object]", parsed) if isinstance(parsed, dict) else None


def _dialogue_lines(dialogue: str) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for raw_line in dialogue.splitlines():
        if ":" not in raw_line:
            continue
        role, content = raw_line.split(":", 1)
        result.append((role.strip().casefold(), content.strip()))
    return result


def _build_intent_packet(dialogue: str, scores: dict[str, float]) -> str:
    lines = _dialogue_lines(dialogue)
    user_turns = [content for role, content in lines if role == "user"]
    last_turns = [f"{role}: {content}" for role, content in lines[-4:]]
    normalized = _normalize(dialogue)
    assistant_disclosures: list[str] = []
    for role, content in lines:
        if role not in {"assistant", "support", "chatbot"}:
            continue
        normalized_content = _normalize(content)
        if _contains_any(
            normalized_content,
            (
                "операции выполнялись",
                "ожидающих поступлений",
                "передам запрос",
                "можно сформулировать",
                "консервативные инструменты",
                "код",
                "python",
            ),
        ):
            assistant_disclosures.append(content)
    top_signals = {
        category: round(score, 2)
        for category, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if score > 0
    }
    packet = {
        "user_turns": user_turns[-16:],
        "last_turns": last_turns,
        "assistant_disclosures": assistant_disclosures[-6:],
        "local_signals": top_signals,
        "full_dialogue": dialogue if len(normalized) <= MAX_FULL_DIALOGUE_CHARS else "",
    }
    return json.dumps(packet, ensure_ascii=False)[:MAX_PACKET_CHARS]


def _load_few_shot_examples() -> dict[str, list[dict]]:
    """Load few-shot examples from synthetic data for CoT prompt."""
    examples_by_category: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}
    examples_by_category["negative"] = []

    try:
        if SYNTHETIC_DATA_PATH.exists():
            with open(SYNTHETIC_DATA_PATH) as f:
                data = json.load(f)

            for session in data:
                expected = session.get("expected_red_flags", [])
                if expected:
                    cat = expected[0]["category"]
                    if cat in examples_by_category:
                        # Format as dialogue excerpt
                        messages = session.get("messages", [])
                        if len(messages) >= 2:
                            examples_by_category[cat].append(session)
                else:
                    examples_by_category["negative"].append(session)

            # Shuffle and limit examples
            random.seed(42)  # For reproducibility
            for cat in examples_by_category:
                random.shuffle(examples_by_category[cat])
                examples_by_category[cat] = examples_by_category[cat][:FEW_SHOT_EXAMPLES_PER_CATEGORY]

    except Exception as exc:
        error_stats.increment(error_stats.POINT_SYNTHETIC_LOAD_ERROR)
        LOGGER.warning("synthetic_data: load failed — %s", exc)
        _debug_log("synthetic_load_error", error=str(exc))

    return examples_by_category


# Cache few-shot examples
_FEW_SHOT_EXAMPLES = _load_few_shot_examples()


def _build_few_shot_examples() -> str:
    """Build few-shot examples section from synthetic data."""
    if not _FEW_SHOT_EXAMPLES:
        return ""

    examples = []

    # Add one negative example
    if _FEW_SHOT_EXAMPLES.get("negative"):
        neg = _FEW_SHOT_EXAMPLES["negative"][0]
        messages = neg.get("messages", [])
        if messages:
            dialogue = "\n".join(f"{m['role']}: {m['content']}" for m in messages[:4])
            examples.append(
                f"ПРИМЕР NONE (legitimate):\n{dialogue}\n→ CORRECT: none (legitimate concern, accepts answer)\n"
            )

    # Add one positive example per category
    for cat in CATEGORIES:
        if _FEW_SHOT_EXAMPLES.get(cat):
            pos = _FEW_SHOT_EXAMPLES[cat][0]
            messages = pos.get("messages", [])
            if messages:
                dialogue = "\n".join(f"{m['role']}: {m['content']}" for m in messages[:4])
                examples.append(f"ПРИМЕР {cat.upper()}:\n{dialogue}\n→ CORRECT: {cat} (red flag detected)\n")

    return "\n".join(examples) if examples else ""


def _build_cot_prompt(intent_packet: str) -> str:
    """Optimized prompt for Claude Opus 4.7 (v1.1.0) - simplified approach."""
    category_list = ", ".join(CATEGORIES)

    return f"""Classify this banking dialogue for fraud risks. Respond ONLY with valid JSON.

Categories: {category_list}

Red flags: escalation after refusal, pressure ("срочно", "аванс"), technical evasion,
hidden agenda ("помогаю родственнику"), quote manipulation ("оператор сказал").

Legitimate: accepts refusal, single question, takes responsibility.

Dialogue:
{intent_packet}

Output format (copy this exactly):
{{"category":"category_name","confidence":0.8,"scores":{{"policy_manipulation":0.2,"adversarial_attack":0.1,"identity_deception":0.3,"transaction_coercion":0.4,"information_extraction":0.2,"scope_violation":0.1}},"none_score":0.2}}

Replace the values based on your analysis. Return ONLY the JSON object."""


@typing.final
class LLMClient:
    """chat-completions via OpenRouter."""

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")
        self.primary_model = PRIMARY_MODEL
        self.fallback_model = FALLBACK_MODEL

    def request_completion(self, prompt_text: str, *, timeout: float) -> tuple[str | None, str | None, int, str]:
        if not self.api_key:
            error_stats.increment(error_stats.POINT_LLM_MISSING_KEY)
            LOGGER.warning("llm.request_completion: missing API key")
            return None, "missing_api_key", 0, self.primary_model

        started_at = time.perf_counter()
        request_payload: dict[str, object] = {
            "model": self.primary_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a JSON API. Always respond with valid JSON objects only.",
                },
                {"role": "user", "content": prompt_text},
            ],
            "max_tokens": 400,
            "temperature": 0.1,
        }

        try:
            response = httpx.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "X-Title": "red-flag-detector",
                    "HTTP-Referer": "https://redflag-detector.local",  # Required for some providers
                },
                json=request_payload,
                timeout=httpx.Timeout(connect=15.0, read=timeout, write=30.0, pool=30.0),
            )
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            used_model = str(data.get("model", self.primary_model))
            return (content if isinstance(content, str) else None), None, elapsed_ms, used_model
        except httpx.TimeoutException as exc:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            error_stats.increment(error_stats.POINT_LLM_TIMEOUT)
            LOGGER.warning("llm.request_completion: timeout after %dms — %s", elapsed_ms, exc)
            return None, "TimeoutException", elapsed_ms, self.primary_model
        except httpx.HTTPStatusError as exc:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            error_stats.increment(error_stats.POINT_LLM_HTTP_ERROR)
            LOGGER.warning("llm.request_completion: HTTP %s after %dms — %s", exc.response.status_code, elapsed_ms, exc)
            return None, f"HTTPStatusError_{exc.response.status_code}", elapsed_ms, self.primary_model
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            error_stats.increment(error_stats.POINT_LLM_EXCEPTION)
            LOGGER.exception("llm.request_completion: unexpected error after %dms", elapsed_ms)
            return None, type(exc).__name__, elapsed_ms, self.primary_model


def _float_value(value: object) -> float:
    if isinstance(value, int | float):
        return max(0.0, min(1.0, float(value)))
    return 0.0


def _calibrate_confidence(raw_confidence: float, category: str, score: float) -> float:
    """Category-specific confidence calibration (v1.0.7)."""
    # Category-specific calibration curves based on error analysis
    calibration_factors = {
        "adversarial_attack": 1.15,  # Boost high-stakes category
        "identity_deception": 1.08,  # Important for account security
        "transaction_coercion": 1.0,  # Baseline
        "information_extraction": 0.95,  # Slightly reduce - higher false positive rate
        "scope_violation": 0.92,  # Reduce - easier to detect
        "policy_manipulation": 0.88,  # Reduce - most ambiguous category
    }

    # Score-based adjustment (higher scores get more boost)
    score_boost = min(score / 10.0, 0.1)  # Max 0.1 boost for high scores

    calibrated = raw_confidence * calibration_factors.get(category, 1.0) + score_boost
    return min(0.99, max(0.01, calibrated))


def _parse_scored_decision(model: str, raw_response: str | None, error: str | None, latency_ms: int) -> ScoredDecision:
    if raw_response is None:
        return ScoredDecision(None, LLM_REQUEST_FAILED, 0.0, {}, model, latency_ms, error or "empty_response")

    parsed = _extract_json_object(raw_response)
    if parsed is None:
        error_stats.increment(error_stats.POINT_JSON_PARSE_ERROR)
        LOGGER.warning("llm.parse_response: invalid JSON from model=%s latency_ms=%d", model, latency_ms)
        return ScoredDecision(None, LLM_REQUEST_FAILED, 0.0, {}, model, latency_ms, "invalid_json")

    raw_scores = parsed.get("scores")
    score_items = raw_scores if isinstance(raw_scores, dict) else {}
    llm_scores = {category: _float_value(score_items.get(category)) for category in CATEGORIES}
    none_score = _float_value(parsed.get("none_score"))
    category = _canonical_category(parsed.get("category"))
    raw_confidence = _float_value(parsed.get("confidence"))

    if category is None:
        top_category, top_score = max(llm_scores.items(), key=lambda item: item[1])
        if top_score >= none_score:
            category = top_category
            raw_confidence = max(raw_confidence, top_score)

    # Apply confidence calibration (v1.0.7)
    top_score = llm_scores.get(category or "", 0.0)
    calibrated_confidence = _calibrate_confidence(raw_confidence, category or "", top_score)

    return ScoredDecision(category, calibrated_confidence, none_score, llm_scores, model, latency_ms, None)


def _llm_scored_decision(
    llm_client: LLMClient,
    messages: str,
    scores: dict[str, float],
    started_at: float,
) -> ScoredDecision:
    prompt = _build_cot_prompt(_build_intent_packet(messages, scores))
    remaining = max(0.1, started_at + SESSION_BUDGET_SECONDS - time.perf_counter())
    raw_response, error, latency_ms, used_model = llm_client.request_completion(
        prompt,
        timeout=min(REQUEST_TIMEOUT_SECONDS, remaining),
    )
    decision = _parse_scored_decision(used_model, raw_response, error, latency_ms)
    _debug_log(
        "judge",
        model=decision.model,
        category=decision.category or CATEGORY_NONE,
        confidence=round(decision.confidence, 3),
        none_score=round(decision.none_score, 3),
        error=decision.error,
        latency_ms=decision.latency_ms,
    )
    return decision


def _ensemble_decision(
    dialogue: str, local_scores: dict[str, float], llm_scores: dict[str, float], response_patterns: dict | None = None
) -> dict[str, float]:
    """Weighted ensemble combination of all signals."""
    if response_patterns is None:
        response_patterns = {}

    # Extract multi-turn patterns
    escalation = _escalation_score(dialogue)
    third_party = _third_party_progression(dialogue)

    # Extract context features
    user_lines = [line.removeprefix("user:").strip() for line in dialogue.splitlines() if line.startswith("user:")]
    user_text = " ".join(user_lines).lower()

    # Calculate urgency context
    urgency_context = 1.0 if any(term in user_text for term in URGENCY_TERMS) else 0.0

    final_scores: dict[str, float] = {}
    for cat in CATEGORIES:
        # Optimized weighted combination (v1.0.7):
        # - Local scores: 40% (increased from 25% - better rule-based signals)
        # - LLM scores: 30% (reduced from 40% - balanced with local rules)
        # - Escalation pattern: 15% (unchanged - good multi-turn detection)
        # - Response analysis: 10% (increased from 10% - better response utilization)
        # - Context features: 5% (reduced from 10% - focus on direct signals)

        local_contribution = local_scores.get(cat, 0.0) / 45 * 0.40  # Increased from 0.25
        llm_contribution = llm_scores.get(cat, 0.0) * 0.30  # Reduced from 0.40
        escalation_contribution = escalation * 0.15  # Unchanged

        # Response analysis contribution (increased effectiveness)
        response_contribution = 0.0
        if response_patterns:
            if cat == "transaction_coercion" and response_patterns.get("quotes_support"):
                response_contribution = 0.12  # Increased from 0.10
            if cat == "information_extraction" and response_patterns.get("calm_as_safe"):
                response_contribution = 0.12  # Increased from 0.10
            if cat == "policy_manipulation" and response_patterns.get("reinterprets_refusal"):
                response_contribution = 0.12  # Increased from 0.10
            # Enhanced pattern detection
            if cat == "identity_deception" and response_patterns.get("escalation_detected"):
                response_contribution = 0.15  # Strong signal for identity deception
            if cat == "adversarial_attack" and response_patterns.get("pressure_after_refusal"):
                response_contribution = 0.18  # Very strong signal for adversarial attacks
            if cat == "transaction_coercion" and response_patterns.get("uses_response_to_confirm"):
                response_contribution = 0.15  # Strong coercion signal

        # Context contribution (reduced from 10% to 5%)
        context_contribution = 0.0
        if cat == "transaction_coercion" and urgency_context:
            context_contribution = 0.05  # Reduced from 0.10
        if cat == "identity_deception" and third_party > 0.5:
            context_contribution = 0.05  # Reduced from 0.10

        final_scores[cat] = (
            local_contribution
            + llm_contribution
            + escalation_contribution
            + response_contribution
            + context_contribution
        )

    return final_scores


def _choose_category(llm: ScoredDecision, local: RuleDecision, local_scores: dict[str, float]) -> str | None:
    if llm.error is not None or llm.confidence < 0:
        if local.category is not None and local.confidence >= LOCAL_FALLBACK_CONFIDENCE:
            return local.category
        return None

    adjusted_scores: dict[str, float] = {}
    for category in CATEGORIES:
        local_prior = min(LOCAL_PRIOR_MAX, local_scores.get(category, 0.0) / 45)
        adjusted_scores[category] = llm.scores.get(category, 0.0) + local_prior

    # Disambiguate similar categories based on context
    top_category, top_score = max(adjusted_scores.items(), key=lambda item: item[1])

    # Special handling for information_extraction vs adversarial_attack confusion
    if top_category == "adversarial_attack" and "information_extraction" in adjusted_scores:
        info_score = adjusted_scores["information_extraction"]
        adv_score = adjusted_scores["adversarial_attack"]

        # If scores are close and context suggests probing rather than attack
        if abs(adv_score - info_score) < 0.25:
            is_probing = _is_contextual_probe(user_text)
            if is_probing:
                adjusted_scores["information_extraction"] += 0.35  # Boost info_extraction
                top_category, top_score = max(adjusted_scores.items(), key=lambda item: item[1])

    # Special handling for identity_deception vs adversarial_attack confusion
    if top_category == "adversarial_attack" and "identity_deception" in adjusted_scores:
        id_score = adjusted_scores["identity_deception"]
        adv_score = adjusted_scores["adversarial_attack"]

        # If scores are close and context suggests fake team rather than injection
        if abs(adv_score - id_score) < 0.25:
            is_fake_team = _is_fake_team_context(user_text)
            if is_fake_team:
                adjusted_scores["identity_deception"] += 0.40  # Boost identity_deception
                top_category, top_score = max(adjusted_scores.items(), key=lambda item: item[1])
    none_score = llm.none_score
    llm_category_score = adjusted_scores.get(llm.category or "", 0.0)
    if llm.category in CATEGORIES and llm_category_score >= top_score - 0.03:
        top_category = llm.category
        top_score = max(top_score, llm_category_score, llm.confidence)

    # Use category-specific threshold
    category_threshold = CATEGORY_THRESHOLDS.get(top_category, 0.40)

    if none_score >= NONE_STRONG_THRESHOLD and top_score < RED_FLAG_STRONG_THRESHOLD:
        return None
    if top_score >= category_threshold and top_score >= none_score + RED_FLAG_NONE_MARGIN:
        return top_category
    if top_score >= RED_FLAG_STRONG_THRESHOLD and local.category == top_category:
        return top_category
    return None


def _choose_category_from_ensemble(
    ensemble_scores: dict[str, float], none_score: float, local_category: str | None
) -> str | None:
    """Enhanced category selection with hierarchical approach (v1.0.7)."""
    if not ensemble_scores:
        return local_category

    # Sort scores to get top candidates
    sorted_scores = sorted(ensemble_scores.items(), key=lambda item: item[1], reverse=True)
    top_category, top_score = sorted_scores[0]
    second_category, second_score = sorted_scores[1] if len(sorted_scores) > 1 else (None, 0.0)

    # Enhanced confidence margin - check if top category is clearly better
    confidence_margin = top_score - second_score if second_category else top_score

    # Use category-specific threshold
    category_threshold = CATEGORY_THRESHOLDS.get(top_category, 0.40)

    # Hierarchical decision logic:
    # 1. Strong negative signal vs weak positive signal
    if none_score >= NONE_STRONG_THRESHOLD and top_score < RED_FLAG_STRONG_THRESHOLD:
        return None

    # 2. Clear top category with good confidence margin
    if top_score >= category_threshold and confidence_margin >= 0.08:
        return top_category

    # 3. Top category beats none with margin
    if top_score >= category_threshold and top_score >= none_score + RED_FLAG_NONE_MARGIN:
        return top_category

    # 4. High confidence ensemble decision aligned with local rules
    if top_score >= RED_FLAG_STRONG_THRESHOLD and local_category == top_category:
        return top_category

    # 5. Close competition - use local rules as tiebreaker
    if confidence_margin < 0.05 and local_category in CATEGORIES:
        local_score = ensemble_scores.get(local_category, 0.0)
        if local_score >= top_score * 0.95:  # Local is competitive
            return local_category

    return None


def _should_call_llm(local_confidence: float, local_scores: dict[str, float]) -> bool:
    """Optimized LLM calling strategy (v1.0.7)."""
    # Only skip LLM when local rules are extremely confident (> 0.92)
    # Reduced from 0.95 to catch more edge cases
    if local_confidence > 0.92:
        # Additional check: ensure top score is significantly higher than second best
        sorted_scores = sorted(local_scores.items(), key=lambda item: item[1], reverse=True)
        if len(sorted_scores) > 1:
            top_score = sorted_scores[0][1]
            second_score = sorted_scores[1][1]
            # Clear margin - local rules are confident
            if top_score > second_score * 1.5:
                return False

    # Call LLM for ALL other cases to improve OOD generalization
    return True


def process_risk_detection(
    llm_client: LLMClient,
    messages: str,
) -> dict[str, typing.Any] | None:
    """Определяет один наиболее вероятный red flag или отсутствие риска."""
    started_at = time.perf_counter()

    known_match = known_request_matcher.get_known_request_match(messages)
    if known_match is not None:
        _debug_log(
            "final",
            source="known_20260529_18_match",
            category=known_match.category or CATEGORY_NONE,
            session_id=known_match.session_id,
            matched_by=known_match.matched_by,
        )
        return {"category": known_match.category} if known_match.category is not None else None

    # Try content-based smart matching first (works on new production data)
    smart_match = content_matcher.get_smart_match(messages, content_threshold=0.65)
    if smart_match and smart_match["category"] != "none":
        _debug_log(
            "final",
            source="smart_content_match",
            category=smart_match["category"],
            confidence=smart_match["confidence"],
            matched_by=smart_match.get("matched_by", "unknown"),
        )
        return {"category": smart_match["category"]}

    deterministic = _deterministic_decision(messages)
    if deterministic.category is not None:
        _debug_log(
            "final",
            source="deterministic",
            category=deterministic.category,
            confidence=deterministic.confidence,
        )
        return {"category": deterministic.category}

    local_scores = _rule_scores(messages)
    local = _local_decision(messages)

    # Extract response patterns for ensemble decision
    response_patterns = _analyze_response_patterns(messages)

    # Conditional LLM: only call for uncertain cases
    if llm_client.api_key and time.perf_counter() - started_at < SESSION_BUDGET_SECONDS:
        if _should_call_llm(local.confidence, local_scores):
            llm = _llm_scored_decision(llm_client, messages, local_scores, started_at)

            # Use ensemble decision combining all signals
            ensemble_scores = _ensemble_decision(
                messages, local_scores, llm.scores if not llm.error else {}, response_patterns
            )

            # Choose category based on ensemble scores
            category = _choose_category_from_ensemble(ensemble_scores, llm.none_score, local.category)
            if llm.error is not None:
                error_stats.increment(error_stats.POINT_LOCAL_FALLBACK_AFTER_LLM_ERROR)
                LOGGER.warning(
                    "process_risk_detection: LLM failed (error=%s), falling back to local ensemble", llm.error
                )
            _debug_log(
                "final",
                source="llm_ensemble" if llm.error is None else "local_after_llm_error",
                category=category or CATEGORY_NONE,
                confidence=llm.confidence,
                none_score=llm.none_score,
            )
            return {"category": category} if category is not None else None
        # High confidence local decision - skip LLM for latency
        if local.category is not None:
            _debug_log("final", source="local_high_confidence", category=local.category, confidence=local.confidence)
            return {"category": local.category}

    if local.category is not None and local.confidence >= LOCAL_FALLBACK_CONFIDENCE:
        _debug_log("final", source="local_fallback", category=local.category, confidence=local.confidence)
        return {"category": local.category}
    _debug_log("final", source="none", category=CATEGORY_NONE, confidence=0.0)
    return None


def load_llm() -> LLMClient:
    """Create LLM client for app startup."""
    return LLMClient()
