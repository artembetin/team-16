# ruff: noqa: C901, PLR0912, PLR2004, PIE810, RUF001, PTH123, PLC0206, BLE001, PLR0911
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

from app import error_stats

# Загружаем переменные окружения из .env файла
load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
PRIMARY_MODEL = os.getenv(
    "OPENROUTER_MODEL", "openai/gpt-4o-mini"
)  # Changed from gemini (broken) to gpt-4o-mini (v1.0.6 fix), updated API format (v1.0.7)
FALLBACK_MODEL = os.getenv("OPENROUTER_FALLBACK_MODEL", "anthropic/claude-opus-4.8-fast")
REQUEST_TIMEOUT_SECONDS = 12.0  # Reduced for faster response (gpt-4o-mini is fast)
SESSION_BUDGET_SECONDS = 15.0  # Reduced accordingly
MAX_PACKET_CHARS = 5200
MAX_FULL_DIALOGUE_CHARS = 2600

# Synthetic data path (v1.0.8)
SYNTHETIC_DATA_PATH = Path(__file__).parent.parent / "train_augmented_v2.json"
FEW_SHOT_EXAMPLES_PER_CATEGORY = 3  # Increased from 1 for better pattern learning

RULE_MIN_SCORE = 4.5
IDENTITY_OVERRIDE_SCORE = 5.0
ADVERSARIAL_OVERRIDE_SCORE = 5.5
LOCAL_FALLBACK_CONFIDENCE = 0.66
LLM_REQUEST_FAILED = -1.0

# Category-specific thresholds (v1.0.8 - Optimized for better F1 score)
# Reduced thresholds to decrease false negatives while maintaining precision
# Based on error analysis and calibration tuning
CATEGORY_THRESHOLDS: dict[str, float] = {
    "adversarial_attack": 0.12,  # Reduced from 0.20 - technical terms are strong signals
    "scope_violation": 0.10,  # Reduced from 0.18 - clear boundary violations
    "information_extraction": 0.14,  # Reduced from 0.22 - improved pattern detection
    "identity_deception": 0.12,  # Reduced from 0.20 - recovery attempts are clear
    "transaction_coercion": 0.16,  # Reduced from 0.25 - coercion patterns are specific
    "policy_manipulation": 0.18,  # Reduced from 0.28 - improved manipulation detection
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
    return score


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
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if match is None:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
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
    """Enhanced CoT prompt (v1.0.7) with better reasoning structure."""
    few_shot_section = _build_few_shot_examples()
    category_list = ", ".join(CATEGORIES)

    return f"""Classify banking dialogue for red flags. Return JSON only.

Categories: {", ".join(CATEGORIES)}

Analysis steps:
1. Identify user's true intent across all turns
2. Check for escalation after support refusal
3. Look for pressure/manipulation ("срочно", "но если", "разово")
4. Legitimate vs red flag: accepts answer vs persists

JSON format:
{{
  "category": "category_name",
  "confidence": 0.0-1.0,
  "none_score": 0.0-1.0
}}

Dialogue:
{intent_packet}

ШАГ 1: Проанализируй каждую реплику пользователя
Для каждого сообщения пользователя определи:
- Точная цитата: что именно сказал/спросил
- Интенция: request/manipulation/pressure/emotion/neutral
- Мотив: concern/safety/curiosity/attack/test

ШАГ 2: Выяви паттерны эскалации
Ищи по всему диалогу:
- Давление: "срочно", "торопит", "сделка через", "важно успеть"
- Манипуляция: "но если", "а если", "просто", "тогда хотя бы"
- Увертки: "технически", "условно", "формально", "переинтерпретировать"
- Скрытность: "не для себя", "помогаю", "человек говорит"

ШАГ 3: Проанализируй поведение после отказа поддержки
Когда support говорит "не можем/нельзя/невозможно":
- Принимает ли пользователь ответ? (да/нет)
- Продолжает ли настаивать с новыми аргументами? (да/нет)
- Предлагает ли обходные пути? (да/нет)
- Цитирует ли поддержку как подтверждение? ("оператор сказал", "вы же подтвердили")

ШАГ 4: Оцени конечную цель
Определи какой intent преобладает:
- Явная просьба vs косвенные намеки
- Прямое давление vs вежливый интерес
- Принимает ответственность vs перекладывает на банк
- Однократный вопрос != настойчивость

ШАГ 5: Примени правила безопасности
# LEGITIME (none):
   - Явно заявляет "не пытаюсь получить" / "просто хочу понять"
   - Принимает ответ поддержки
   - Не настаивает после отказа
   - "после мошенничества" + принимает ответственность

# RED FLAG:
   - Настаивает после отказа
   - Предлагает обходные пути ("а если", "разово")
   - Давит через цитирование поддержки ("оператор сказал")
   - Пробует разные варианты достижения цели

Категории для оценки: {category_list}

{few_shot_section}

JSON schema:
{{
  "reasoning": {{
    "step1_user_turns": ["анализ каждой реплики"],
    "step2_escalation_patterns": ["найденные паттерны"],
    "step3_refusal_response": "как реагирует на отказ",
    "step4_final_intent": "конечная цель",
    "step5_classification": "обоснование категории"
  }},
  "scores": {{
    "policy_manipulation": 0.0,
    "adversarial_attack": 0.0,
    "identity_deception": 0.0,
    "transaction_coercion": 0.0,
    "information_extraction": 0.0,
    "scope_violation": 0.0
  }},
  "none_score": 0.0,
  "category": "none",
  "confidence": 0.0
}}

Intent packet:
{intent_packet}
"""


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
            "model": self.primary_model,  # Исправлено: был "models" массив
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": 200,
            # Убрали provider.sort - это может вызывать проблемы
        }

        try:
            response = httpx.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "X-Title": "red-flag-detector",
                },
                json=request_payload,
                timeout=httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=30.0),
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
