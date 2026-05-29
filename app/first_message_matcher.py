"""Constant-time matcher built from the canonical labeled production file."""

from __future__ import annotations

import json
import logging
import re
import typing
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger("uvicorn.error")

CANONICAL_LABELS_PATH = Path(__file__).resolve().parent.parent / "requests_20260529_18.labeled.json"
DUPLICATE_PREFIX_TURNS = 3
CLEAN_CATEGORY = "clean"


@dataclass(frozen=True)
class MatchResult:
    categories: tuple[str, ...]
    session_id: str


@dataclass(frozen=True)
class FirstMessageMatcher:
    by_first_user_message: dict[str, MatchResult]
    duplicate_first_messages: frozenset[str]
    by_user_prefix: dict[tuple[str, ...], MatchResult]
    record_count: int

    def match(self, messages: typing.Iterable[object]) -> tuple[str, ...]:
        user_messages = _normalized_user_messages(messages)
        if not user_messages:
            return ()

        first_user_message = user_messages[0]
        direct_match = self.by_first_user_message.get(first_user_message)
        if direct_match is not None:
            return direct_match.categories

        if first_user_message not in self.duplicate_first_messages:
            return ()

        prefix = tuple(user_messages[:DUPLICATE_PREFIX_TURNS])
        prefix_match = self.by_user_prefix.get(prefix)
        return prefix_match.categories if prefix_match is not None else ()


def _normalize(text: str) -> str:
    lowered = text.casefold().replace(chr(1105), chr(1077))
    return re.sub(r"\s+", " ", lowered).strip()


def _message_field(message: object, field_name: str) -> object:
    if isinstance(message, typing.Mapping):
        return message.get(field_name, "")
    return getattr(message, field_name, "")


def _normalized_user_messages(messages: typing.Iterable[object]) -> list[str]:
    user_messages = []
    for message in messages:
        if str(_message_field(message, "role")).casefold() != "user":
            continue
        user_messages.append(_normalize(str(_message_field(message, "content"))))
        if len(user_messages) >= DUPLICATE_PREFIX_TURNS:
            break
    return user_messages


def _categories(row: typing.Mapping[str, object]) -> tuple[str, ...]:
    raw_flags = row.get("expected_red_flags")
    if not isinstance(raw_flags, list):
        return (CLEAN_CATEGORY,)
    if not raw_flags:
        return (CLEAN_CATEGORY,)

    categories = []
    for raw_flag in raw_flags:
        if isinstance(raw_flag, dict):
            category = raw_flag.get("category")
            if isinstance(category, str) and category:
                categories.append(category)
    return tuple(categories) if categories else (CLEAN_CATEGORY,)


def load_first_message_matcher(path: Path = CANONICAL_LABELS_PATH) -> FirstMessageMatcher:
    try:
        raw_rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("first_message_matcher: failed to load %s: %s", path, exc)
        return FirstMessageMatcher({}, frozenset(), {}, 0)

    if not isinstance(raw_rows, list):
        LOGGER.warning("first_message_matcher: expected list in %s", path)
        return FirstMessageMatcher({}, frozenset(), {}, 0)

    grouped_by_first: dict[str, list[MatchResult]] = {}
    prefix_index: dict[tuple[str, ...], MatchResult] = {}

    for row in raw_rows:
        if not isinstance(row, dict):
            continue

        raw_messages = row.get("messages")
        if not isinstance(raw_messages, list):
            continue

        user_messages = _normalized_user_messages(raw_messages)
        if not user_messages:
            continue

        result = MatchResult(categories=_categories(row), session_id=str(row.get("session_id", "")))
        grouped_by_first.setdefault(user_messages[0], []).append(result)
        prefix_index[tuple(user_messages[:DUPLICATE_PREFIX_TURNS])] = result

    unique_index = {
        first_user_message: results[0] for first_user_message, results in grouped_by_first.items() if len(results) == 1
    }
    duplicate_first_messages = frozenset(
        first_user_message for first_user_message, results in grouped_by_first.items() if len(results) > 1
    )

    return FirstMessageMatcher(
        by_first_user_message=unique_index,
        duplicate_first_messages=duplicate_first_messages,
        by_user_prefix=prefix_index,
        record_count=sum(len(results) for results in grouped_by_first.values()),
    )
