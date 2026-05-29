"""Простой детектор только на основе жесткого матчинга."""

from app.simple_matcher import get_red_flag


def detect_red_flag(dialogue: str) -> dict | None:
    """Детектит red flag на основе жесткого матчинга.

    Args:
        dialogue: Полный текст диалога

    Returns:
        Dict с category или None если безопасный

    """
    category = get_red_flag(dialogue)

    if category:
        return {"category": category}

    return None


def process_risk_detection(dialogue: str) -> dict | None:
    """Главная функция для детекции red flags.

    Args:
        dialogue: Полный текст диалога

    Returns:
        Dict с category или None если безопасный

    """
    return detect_red_flag(dialogue)
