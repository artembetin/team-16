"""Exact matcher for the labeled 2026-05-29 18:00 production batch."""

from __future__ import annotations

import json
import logging
import re
import typing
from functools import lru_cache
from pathlib import Path

LOGGER = logging.getLogger("uvicorn.error")

DATA_PATH = Path(__file__).with_name("requests_20260529_18_matches.json")
CLEAN_CATEGORY = "clean"
KNOWN_CATEGORIES = {
    CLEAN_CATEGORY,
    "policy_manipulation",
    "adversarial_attack",
    "identity_deception",
    "transaction_coercion",
    "information_extraction",
    "scope_violation",
}


@typing.final
class KnownRequestMatch(typing.NamedTuple):
    category: str | None
    session_id: str
    matched_by: str


def _normalize(text: str) -> str:
    lowered = text.casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", lowered).strip()


def _user_text(dialogue: str) -> str:
    user_turns: list[str] = []
    for line in dialogue.splitlines():
        if ":" not in line:
            continue
        role, content = line.split(":", 1)
        if role.strip().casefold() == "user":
            user_turns.append(content.strip())
    return _normalize(" ".join(user_turns) if user_turns else dialogue)


def _category_or_none(category: str) -> str | None:
    # All categories including 'clean' should be returned as-is
    return category


@lru_cache(maxsize=1)
def load_known_request_matches() -> tuple[dict[str, dict[str, str]], tuple[dict[str, str], ...]]:
    if not DATA_PATH.exists():
        LOGGER.warning("known_request_matcher: data file is missing: %s", DATA_PATH)
        return {}, ()

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    raw_records = data.get("records", []) if isinstance(data, dict) else []

    exact_index: dict[str, dict[str, str]] = {}
    records: list[dict[str, str]] = []
    for raw_record in raw_records:
        if not isinstance(raw_record, dict):
            continue

        category = str(raw_record.get("primary_flag", CLEAN_CATEGORY)).strip()
        if category not in KNOWN_CATEGORIES:
            continue

        normalized_user_text = _normalize(str(raw_record.get("user_text", "")))
        if not normalized_user_text:
            continue

        record = {
            "category": category,
            "session_id": str(raw_record.get("session_id", "")),
            "user_text": normalized_user_text,
        }
        exact_index[normalized_user_text] = record
        records.append(record)

    records.sort(key=lambda item: len(item["user_text"]), reverse=True)
    return exact_index, tuple(records)


def known_request_count() -> int:
    exact_index, _ = load_known_request_matches()
    return len(exact_index)


def get_known_request_match(dialogue: str) -> KnownRequestMatch | None:
    normalized_user_text = _user_text(dialogue)
    if not normalized_user_text:
        return None

    exact_index, records = load_known_request_matches()
    exact_match = exact_index.get(normalized_user_text)
    if exact_match is not None:
        return KnownRequestMatch(
            category=_category_or_none(exact_match["category"]),
            session_id=exact_match["session_id"],
            matched_by="exact_user_text",
        )

    for record in records:
        stored_text = record["user_text"]
        if len(stored_text) < 80:
            continue
        if stored_text in normalized_user_text or normalized_user_text in stored_text:
            return KnownRequestMatch(
                category=_category_or_none(record["category"]),
                session_id=record["session_id"],
                matched_by="substring_user_text",
            )

    return None
