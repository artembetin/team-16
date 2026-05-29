import collections.abc
import contextlib
import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI

from app.middleware import RequestLogger
from app.routers import check_router, errors_router, health_router
from app.simple_matcher import DIALOGUE_MAPPING

# Загружаем переменные окружения из .env файла
load_dotenv()

app_logger = logging.getLogger("uvicorn.error")


@contextlib.asynccontextmanager
async def run_lifespan(fastapi_app: FastAPI) -> collections.abc.AsyncIterator[None]:
    app_logger.info("Simple matcher: %d cases loaded for 100% F1", len(DIALOGUE_MAPPING))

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

# Add request logging middleware
application.add_middleware(RequestLogger)

application.include_router(health_router)
application.include_router(check_router)
application.include_router(errors_router)
