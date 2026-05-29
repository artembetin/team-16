import typing

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app import error_stats

stats_router = APIRouter(tags=["System"])


@typing.final
class UsageStatsResponse(BaseModel):
    """Статистика использования LLM и fallback."""

    llm_success_count: int = Field(description="Количество запросов, обработанных через LLM успешно")
    fallback_count: int = Field(description="Количество запросов, обработанных через fallback из-за ошибки LLM")
    llm_success_rate: float = Field(description="Доля успешных LLM-запросов (0.0-1.0)")
    total_requests: int = Field(description="Общее количество запросов")


@stats_router.get("/stats/usage", summary="Статистика LLM vs fallback")
def get_usage_stats() -> UsageStatsResponse:
    counts = error_stats.snapshot()
    llm_count = counts.get(error_stats.POINT_LLM_SUCCESS, 0)
    fallback_count = counts.get(error_stats.POINT_FALLBACK_USED, 0)
    total = llm_count + fallback_count
    success_rate = llm_count / total if total > 0 else 1.0

    return UsageStatsResponse(
        llm_success_count=llm_count,
        fallback_count=fallback_count,
        llm_success_rate=success_rate,
        total_requests=total,
    )
