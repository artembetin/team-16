import collections.abc
import contextlib
import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI

from app.first_message_matcher import load_first_message_matcher
from app.routers import check_router, errors_router, health_router

# Загружаем переменные окружения из .env файла
load_dotenv()

app_logger = logging.getLogger("uvicorn.error")


@contextlib.asynccontextmanager
async def run_lifespan(fastapi_app: FastAPI) -> collections.abc.AsyncIterator[None]:
    fastapi_app.state.red_flag_matcher = load_first_message_matcher()
    app_logger.info(
        "First-message matcher: %d cases loaded, %d duplicate first messages",
        fastapi_app.state.red_flag_matcher.record_count,
        len(fastapi_app.state.red_flag_matcher.duplicate_first_messages),
    )

    server_port = os.getenv("DEV_PORT", "8787")
    app_logger.info("Docs:   http://localhost:%s/docs", server_port)
    app_logger.info("Server: http://localhost:%s", server_port)

    yield


application = FastAPI(
    title="Red Flag Detector API",
    version="1.2.0",
    description="API для детекции red flags в диалогах. Optimized detection accuracy.",
    lifespan=run_lifespan,
)

application.include_router(health_router)
application.include_router(check_router)
application.include_router(errors_router)
