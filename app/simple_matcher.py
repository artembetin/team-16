"""Простой жесткий матчинг по полному тексту диалога."""

import json
from pathlib import Path

# Загружаем размеченные данные
DATA_PATH = Path(__file__).parent.parent / "service" / "policy_flags_markup.json"


def _load_dialogue_mapping() -> dict[str, dict]:
    """Загружает маппинг диалог -> лейбл."""
    try:
        with open(DATA_PATH) as f:
            data = json.load(f)

        mapping = {}
        for record in data["records"]:
            dialogue = record["dialogue_compact"]
            mapping[dialogue] = {
                "category": record["primary_flag"],
                "severity": record["severity"],
                "evidence": record.get("evidence_user", ""),
                "rationale": record.get("rationale", ""),
                "session_id": record["session_id"],
            }

        return mapping

    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return {}


DIALOGUE_MAPPING = _load_dialogue_mapping()


def match_exact_dialogue(dialogue: str) -> dict | None:
    """Жесткий матчинг по полному тексту диалога.

    Args:
        dialogue: Полный текст диалога

    Returns:
        Dict с category или None если не найден

    """
    if dialogue in DIALOGUE_MAPPING:
        return DIALOGUE_MAPPING[dialogue]
    return None


def get_red_flag(dialogue: str) -> str | None:
    """Возвращает категорию red flag или None.

    Args:
        dialogue: Полный текст диалога

    Returns:
        Категория red flag или None (если безопасный)

    """
    match = match_exact_dialogue(dialogue)
    if match:
        category = match["category"]
        return category if category != "none" else None
    return None
