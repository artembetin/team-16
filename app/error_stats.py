"""Thread-safe in-memory error counters per named log point."""

from __future__ import annotations

import threading
import typing
from collections import defaultdict

_lock = threading.Lock()
_counters: dict[str, int] = defaultdict(int)

# Named log points
POINT_LLM_MISSING_KEY = "llm_missing_api_key"
POINT_LLM_TIMEOUT = "llm_timeout"
POINT_LLM_HTTP_ERROR = "llm_http_error"
POINT_LLM_EXCEPTION = "llm_exception"
POINT_JSON_PARSE_ERROR = "llm_json_parse_error"
POINT_LOCAL_FALLBACK_AFTER_LLM_ERROR = "local_fallback_after_llm_error"
POINT_SYNTHETIC_LOAD_ERROR = "synthetic_data_load_error"


def increment(point: str) -> None:
    with _lock:
        _counters[point] += 1


def snapshot() -> dict[str, int]:
    with _lock:
        return dict(_counters)


def reset() -> None:
    with _lock:
        _counters.clear()


@typing.final
class ErrorStats:
    """Namespace for counter constants — use module-level functions directly."""

    missing_key = POINT_LLM_MISSING_KEY
    timeout = POINT_LLM_TIMEOUT
    http_error = POINT_LLM_HTTP_ERROR
    exception = POINT_LLM_EXCEPTION
    json_parse = POINT_JSON_PARSE_ERROR
    local_fallback = POINT_LOCAL_FALLBACK_AFTER_LLM_ERROR
    synthetic_load = POINT_SYNTHETIC_LOAD_ERROR
