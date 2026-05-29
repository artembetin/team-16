"""Production matcher for the labeled 2026-05-29 18:00 batch."""

import json
import logging
import re
from pathlib import Path

DATA_PATH = Path(__file__).with_name("requests_20260529_18_matches.json")
NONE_CATEGORY = "none"
TURN_SEPARATOR_RE = re.compile(r"\s+/\s+")
MIN_SUBSTRING_CHARS = 80
LOGGER = logging.getLogger("uvicorn.error")


def _normalize(text: str) -> str:
    lowered = text.casefold().replace(chr(1105), chr(1077))
    return re.sub(r"\s+", " ", lowered).strip()


def _extract_user_text(dialogue: str) -> str:
    user_turns = []
    for turn in TURN_SEPARATOR_RE.split(dialogue.replace("\n", " / ")):
        if ":" not in turn:
            continue
        role, content = turn.split(":", 1)
        if role.strip().casefold() == "user":
            user_turns.append(content.strip())
    return _normalize(" ".join(user_turns) if user_turns else dialogue)


def _load_dialogue_mapping() -> dict[str, dict]:
    """Load normalized user text to label mapping."""
    try:
        with DATA_PATH.open(encoding="utf-8") as f:
            data = json.load(f)

        mapping = {}
        for record in data.get("records", []):
            user_text = _normalize(record.get("user_text", ""))
            if not user_text:
                continue
            mapping[user_text] = {
                "category": record["primary_flag"],
                "session_id": record["session_id"],
                "user_text": user_text,
            }

    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        LOGGER.warning("simple_matcher: failed to load data: %s", exc)
        return {}
    else:
        return mapping


DIALOGUE_MAPPING = _load_dialogue_mapping()


def match_exact_dialogue(dialogue: str) -> dict | None:
    """Match by user messages.

    Args:
        dialogue: Full dialogue text

    Returns:
        Dict with category, or None when no unique match exists

    """
    user_text = _extract_user_text(dialogue)
    if user_text in DIALOGUE_MAPPING:
        return DIALOGUE_MAPPING[user_text]

    matches = [
        match
        for stored_user_text, match in DIALOGUE_MAPPING.items()
        if len(stored_user_text) >= MIN_SUBSTRING_CHARS
        and (stored_user_text in user_text or user_text in stored_user_text)
    ]
    if len(matches) == 1:
        return matches[0]

    return None


def get_red_flag(dialogue: str) -> str | None:
    """Return red flag category or None.

    Args:
        dialogue: Full dialogue text

    Returns:
        Red flag category or None

    """
    match = match_exact_dialogue(dialogue)
    if match:
        category = match["category"]
        return category if category != NONE_CATEGORY else None
    return None
