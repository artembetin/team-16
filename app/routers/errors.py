import typing

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app import error_stats

errors_router = APIRouter(tags=["System"])


@typing.final
class ErrorStatsResponse(BaseModel):
    """Количество ошибок по точкам логгирования."""

    counts: dict[str, int] = Field(description="Счётчики ошибок: имя точки → количество")
    total: int = Field(description="Суммарное количество ошибок по всем точкам")


@errors_router.get("/errors/stats", summary="Статистика ошибок по точкам логгирования")
def get_error_stats() -> ErrorStatsResponse:
    counts = error_stats.snapshot()
    return ErrorStatsResponse(counts=counts, total=sum(counts.values()))
