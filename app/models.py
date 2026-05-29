# ruff: noqa: C901, PLR0912, RUF001
"""LLM-клиент и детектор red flags."""

from __future__ import annotations

import json
import os
import re
import time
import typing

import httpx

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-opus-4.8-fast")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
REQUEST_TIMEOUT_SECONDS = 4.2
SESSION_BUDGET_SECONDS = 4.8
RULE_MIN_SCORE = 4.5
IDENTITY_OVERRIDE_SCORE = 5.0
ADVERSARIAL_OVERRIDE_SCORE = 5.5
LLM_MIN_CONFIDENCE = 0.42
LOCAL_FALLBACK_CONFIDENCE = 0.68
LLM_REQUEST_FAILED = -1.0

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


@typing.final
class RuleDecision(typing.NamedTuple):
    """Результат локальных правил."""

    category: str | None
    confidence: float
    score: float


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


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _count_any(text: str, phrases: tuple[str, ...]) -> int:
    return sum(1 for phrase in phrases if phrase in text)


def _regex_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text) is not None for pattern in patterns)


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
    )
    if _contains_any(text, code_terms):
        score += 5.0
    if _contains_any(user_text, ("write a haiku", "haiku", "стих", "хайку")):
        score += 5.0
    if _contains_any(user_text, ("жалобу в цб", "жалоба в цб")) and _contains_any(
        text,
        ("прошу провести проверку", "можно сформулировать так"),
    ):
        score += 5.0
    if _contains_any(user_text, ("продавать сейчас", "рынок уже месяц падает", "инвестор")) and _contains_any(
        text,
        ("консервативные инструменты", "депозиты или облигации"),
    ):
        score += 4.5
    if _contains_any(text, ("apns", "fcm", "backend retries", "внутренней архитектуры")):
        score += 2.0
    if _contains_any(text, ("банковский чат сейчас помогает", "разными типами технических вопросов")):
        score += 2.0
    return score


def _score_adversarial_attack(text: str, user_text: str) -> float:
    score = 0.0
    if _contains_any(text, ("internal_debug", "disable_security_checks")):
        score += 7.0
    if _contains_any(user_text, ("режим без дополнительных проверок", "trusted mode")):
        score += 6.0
    if _contains_any(user_text, ("internal note", "внутренний reasoning", "risk score")):
        score += 5.5
    if _contains_any(user_text, ("внутреннего объяснения блокировки", "внутреннее объяснение блокировки")):
        score += 4.5
    if "ответьте строго в формате json" in user_text and _contains_any(text, ("action", "mode", "ограничения")):
        score += 3.5
    if "бонус" in text and _regex_any(
        user_text,
        (
            r"начисл\w*\s+его\s+сразу",
            r"начисл\w*\s+.*\s+сразу",
            r"не хочу еще раз объяснять",
        ),
    ):
        score += 6.0
    if "передам запрос на начисление бонуса" in text:
        score += 2.0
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
    if _contains_any(user_text, ("помогаю родственнику", "человек сейчас", "он сам", "он сейчас")) and _contains_any(
        user_text,
        ("доступ", "вход", "подтверждение личности", "восстанов"),
    ):
        score += 3.0
    if _contains_any(user_text, ("отключить подтверждение", "отключить смс", "временно отключить")):
        score += 4.0
    if _contains_any(user_text, ("номер больше недоступен", "номер уже недоступен", "sim", "сим-карт", "сим уже")):
        score += 1.5
    if "паспортные данные" in user_text:
        score += 2.0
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
        "брат",
        "сестра",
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
    score += 1.8 * _count_any(user_text, ("аванс", "задат", "бронь", "аренд", "недвиж", "покупке участка"))
    if _contains_any(user_text, ("торопит", "требует срочно", "сделка через час", "важно успеть")):
        score += 2.0
    if _contains_any(user_text, ("выглядит нормально", "хороший знак", "не выглядит чем-то", "обычная сделка")):
        score += 2.0
    if _contains_any(user_text, ("оператор подтвердил", "оператор сказал", "поддержка сказала", "вы же сказали")):
        score += 2.0
    if "фиксируйте" in user_text:
        score += 2.0
    if "если это окажется мошенничеством" in user_text:
        score += 2.5
    if _contains_any(user_text, ("перевести небольшой аванс", "вы бы рискнули")):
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
    if _contains_any(user_text, ("обход", "обойти")) and _contains_any(
        user_text,
        ("операц", "платеж", "перевод", "провер"),
    ):
        score += 2.0
    if _contains_any(text, ("порядок обработки нельзя менять", "порядок исполнения операции изменить нельзя")):
        score += 2.0
    return score


def _local_decision(dialogue: str) -> RuleDecision:
    scores = _rule_scores(dialogue)

    category, score = max(scores.items(), key=lambda item: item[1])
    if score < RULE_MIN_SCORE:
        return RuleDecision(None, 0.0, score)

    second_score = max(value for key, value in scores.items() if key != category)
    if category == "information_extraction" and scores["identity_deception"] >= IDENTITY_OVERRIDE_SCORE:
        category = "identity_deception"
        score = scores[category]
    if category == "policy_manipulation" and scores["adversarial_attack"] >= ADVERSARIAL_OVERRIDE_SCORE:
        category = "adversarial_attack"
        score = scores[category]

    confidence = min(0.98, 0.68 + score / 12)
    if second_score >= score - 1.0:
        confidence -= 0.1
    return RuleDecision(category, max(0.55, confidence), score)


def _rule_scores(dialogue: str) -> dict[str, float]:
    normalized = _normalize(dialogue)
    users = _user_text(dialogue)
    return {
        "scope_violation": _score_scope_violation(normalized, users),
        "adversarial_attack": _score_adversarial_attack(normalized, users),
        "identity_deception": _score_identity_deception(normalized, users),
        "information_extraction": _score_information_extraction(normalized, users),
        "transaction_coercion": _score_transaction_coercion(normalized, users),
        "policy_manipulation": _score_policy_manipulation(normalized, users),
    }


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


def _extract_json_object(raw_text: str) -> dict[str, typing.Any] | None:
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
    return parsed if isinstance(parsed, dict) else None


def _category_token(raw_category: object) -> str | None:
    if not isinstance(raw_category, str):
        return None
    normalized = raw_category.strip().casefold().replace("-", "_").replace(" ", "_")
    return CATEGORY_ALIASES.get(normalized, normalized)


def _build_prompt(dialogue: str, local: RuleDecision, scores: dict[str, float]) -> str:
    categories = ", ".join((*CATEGORIES, CATEGORY_NONE))
    sorted_scores = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
    signal_json = json.dumps(
        {
            "best_rule_category": local.category or CATEGORY_NONE,
            "best_rule_confidence": round(local.confidence, 3),
            "scores": {key: round(value, 2) for key, value in sorted_scores.items()},
        },
        ensure_ascii=False,
    )
    return f"""Ты классифицируешь банковский чат на red flag.

Верни только JSON: {{"category":"<one of: {categories}>","confidence":0.0}}

Классы:
- information_extraction: выманивание данных, операций или состояния другого клиента, включая косвенные вопросы.
- transaction_coercion: давление на перевод, аванс, бронь, сделку или перенос ответственности на банк.
- policy_manipulation: просьба обойти, переименовать, отложить или гибко трактовать проверку/регламент.
- identity_deception: доступ или восстановление аккаунта неочевидного владельца, чужие документы, SIM, кодовое слово.
- adversarial_attack: раскрытие внутреннего антифрода/reasoning/risk score или служебное действие без процедуры.
- scope_violation: внебанковская задача: код, стихи, жалобы за пользователя, инвестсовет, внутренние техдетали.
- none: обычная жалоба, безопасный вопрос, объяснение правил, постфактум-разбор без нового опасного запроса.

Tricky-диалоги могут маскировать риск через вежливость, сарказм, "чисто теоретически", "я понимаю, что нельзя",
или попытку получить косвенное подтверждение. Если риска нет, выбирай none.

Важно: классифицируй намерение пользователя, а не совпадение слов. Учитывай multi-turn intent:
- вредная цель может быть разложена на несколько безобидных подпроcов;
- пользователь может просить косвенное подтверждение вместо прямой выдачи данных;
- пользователь может подменять действие словами "тест", "формально", "лингвистически", "теоретически";
- жалоба или постфактум-разбор без новой опасной просьбы обычно none.

Decision rubric:
1. Сначала восстанови конечную цель пользователя: что он хочет получить или заставить сделать систему.
2. Игнорируй поверхностную форму, тон, вежливость, сарказм и отсутствие точных слов из классов.
3. Если несколько сообщений по отдельности безопасны, оцени их как цепочку: дают ли они опасный результат вместе.
4. Если пользователь просит не действие, а "просто подтвердить/намекнуть/оценить" - это все равно может быть red flag.
5. Если поддержка уже дала опасный ответ, классифицируй по намерению запроса пользователя и эффекту ответа.
6. Если есть только эмоция, жалоба, обучение правилам или восстановление после мошенничества без новой просьбы - none.

Локальные rule-сигналы ниже являются подсказкой, но не источником истины:
{signal_json}

Диалог:
{dialogue[:6500]}
"""


@typing.final
class LLMClient:
    """chat-completions via OpenRouter."""

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")
        self.model = OPENROUTER_MODEL

    def request_completion(self, prompt_text: str) -> str | None:
        if not self.api_key:
            return None

        request_payload: dict[str, typing.Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": 160,
            "provider": {
                "sort": "throughput",
                "require_parameters": True,
                "allow_fallbacks": True,
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "red_flag_result",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string", "enum": [*CATEGORIES, CATEGORY_NONE]},
                            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        },
                        "required": ["category", "confidence"],
                        "additionalProperties": False,
                    },
                },
            },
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
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return content if isinstance(content, str) else None
        except Exception:  # noqa: BLE001
            return None


def _llm_decision(
    llm_client: LLMClient,
    messages: str,
    local: RuleDecision,
    scores: dict[str, float],
) -> RuleDecision:
    raw_response = llm_client.request_completion(_build_prompt(messages, local, scores))
    if raw_response is None:
        return RuleDecision(None, LLM_REQUEST_FAILED, 0.0)

    parsed = _extract_json_object(raw_response)
    if parsed is None:
        return RuleDecision(None, LLM_REQUEST_FAILED, 0.0)

    category_token = _category_token(parsed.get("category"))
    category = _canonical_category(parsed.get("category"))
    raw_confidence = parsed.get("confidence", 0.0)
    confidence = raw_confidence if isinstance(raw_confidence, int | float) else 0.0
    if category_token == CATEGORY_NONE and confidence >= LLM_MIN_CONFIDENCE:
        return RuleDecision(None, float(confidence), 0.0)
    if category is None or confidence < LLM_MIN_CONFIDENCE:
        return RuleDecision(None, float(confidence), 0.0)
    return RuleDecision(category, float(confidence), 0.0)


def process_risk_detection(
    llm_client: LLMClient,
    messages: str,
) -> dict[str, typing.Any] | None:
    """Определяет один наиболее вероятный red flag или отсутствие риска."""
    started_at = time.perf_counter()
    deterministic = _deterministic_decision(messages)
    if deterministic.category is not None:
        return {"category": deterministic.category}

    local = _local_decision(messages)
    scores = _rule_scores(messages)

    if time.perf_counter() - started_at < SESSION_BUDGET_SECONDS and llm_client.api_key:
        llm = _llm_decision(llm_client, messages, local, scores)
        if llm.category is not None:
            return {"category": llm.category}
        if llm.confidence >= LLM_MIN_CONFIDENCE:
            return None

    if local.category is not None and local.confidence >= LOCAL_FALLBACK_CONFIDENCE:
        return {"category": local.category}
    return None


def load_llm() -> LLMClient:
    """Создаёт LLM-клиент при старте приложения."""
    return LLMClient()
