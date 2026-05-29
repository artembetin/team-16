"""Middleware for request logging and audit trail."""

import json
import logging
import os
import time
import typing
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import Request
from fastapi.responses import Response
from starlette.middleware.base import BaseHTTPMiddleware

# Log configuration
LOG_DIR = Path(os.getenv("LOG_DIR", "/app/logs"))
LOG_ROTATION_SIZE_MB = 10  # Rotate when log file exceeds 10MB
LOG_RETENTION_DAYS = 30
MAX_LOG_SIZE_MB = 100

logger = logging.getLogger("uvicorn.access")


class RequestLogger(BaseHTTPMiddleware):
    """Middleware to log all /check requests with full details."""

    def __init__(self, app: typing.Any) -> None:  # noqa: ANN401
        super().__init__(app)
        self.log_enabled = self._ensure_log_directory()

    def _ensure_log_directory(self) -> bool:
        """Create log directory if it doesn't exist. Returns True if successful."""
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            (LOG_DIR / "requests").mkdir(exist_ok=True)
            (LOG_DIR / "responses").mkdir(exist_ok=True)
            return True  # noqa: TRY300
        except (PermissionError, OSError) as exc:
            logger.warning("Logging disabled - cannot create log directory %s: %s", LOG_DIR, exc)
            return False

    async def dispatch(self, request: Request, call_next: typing.Callable) -> Response:
        """Process request and log it with full details."""
        if request.url.path != "/check" or request.method != "POST":
            return await call_next(request)

        if not self.log_enabled:
            return await call_next(request)

        # Generate unique request ID
        request_id = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{id(request)}"  # noqa: DTZ003
        start_time = time.perf_counter()

        try:
            # Read request body
            body_bytes = await request.body()
            body_json = json.loads(body_bytes) if body_bytes else {}

            # Extract request metadata
            request_data = {
                "request_id": request_id,
                "timestamp": datetime.utcnow().isoformat(),  # noqa: DTZ003
                "method": request.method,
                "path": request.url.path,
                "headers": dict(request.headers),
                "body": body_json,
                "client_host": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
                "x_forwarded_for": request.headers.get("x-forwarded-for"),
            }

            # Call the actual endpoint
            response = await call_next(request)

            # Record timing
            end_time = time.perf_counter()
            processing_time_ms = int((end_time - start_time) * 1000)

            # Log request and response
            await self._log_request(request_data, response, processing_time_ms)

            return response  # noqa: TRY300

        except Exception:
            logger.exception("Request logging error")
            return await call_next(request)

    async def _log_request(self, request_data: dict, response: Response, processing_time_ms: int) -> None:
        """Log request and response to separate files."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H")  # noqa: DTZ003

        try:
            # Log request
            request_log_file = LOG_DIR / "requests" / f"requests_{timestamp}.jsonl"
            await self._write_log_async(
                request_log_file,
                {
                    **request_data,
                    "processing_time_ms": processing_time_ms,
                },
            )

            # Log response if available
            if hasattr(response, "body") and response.body:
                try:
                    response_body = json.loads(response.body)
                    response_log_file = LOG_DIR / "responses" / f"responses_{timestamp}.jsonl"
                    await self._write_log_async(
                        response_log_file,
                        {
                            "request_id": request_data["request_id"],
                            "status_code": response.status_code,
                            "body": response_body,
                            "processing_time_ms": processing_time_ms,
                            "timestamp": datetime.utcnow().isoformat(),  # noqa: DTZ003
                        },
                    )
                except (json.JSONDecodeError, TypeError):
                    # Response body is not JSON
                    pass

            # Rotate logs if needed
            await self._rotate_logs_if_needed()

        except Exception:
            logger.exception("Failed to log request")

    async def _write_log_async(self, log_file: Path, data: dict) -> None:
        """Write log entry asynchronously."""
        try:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False, indent=None) + "\n")
        except Exception:
            logger.exception("Failed to write log to file")

    async def _rotate_logs_if_needed(self) -> None:
        """Rotate logs if they exceed size limits."""
        try:
            # Check total log directory size
            total_size_mb = sum(f.stat().st_size for f in LOG_DIR.rglob("*.jsonl") if f.is_file()) / (1024 * 1024)

            if total_size_mb > MAX_LOG_SIZE_MB:
                logger.info("Log rotation triggered: %.1fMB > %dMB", total_size_mb, MAX_LOG_SIZE_MB)
                await self._cleanup_old_logs()

        except Exception:
            logger.exception("Log rotation error")

    async def _cleanup_old_logs(self) -> None:
        """Remove log files older than retention period."""
        try:
            cutoff_time = datetime.utcnow() - timedelta(days=LOG_RETENTION_DAYS)  # noqa: DTZ003

            for log_file in LOG_DIR.rglob("*.jsonl"):
                if log_file.is_file():
                    file_mtime = datetime.fromtimestamp(log_file.stat().st_mtime)  # noqa: DTZ006
                    if file_mtime < cutoff_time:
                        log_file.unlink()
                        logger.info("Removed old log file: %s", log_file.name)

        except Exception:
            logger.exception("Log cleanup error")


class RequestAuditLogger:
    """Service for accessing request logs."""

    def __init__(self) -> None:
        self.log_enabled = self._ensure_log_directory()

    def _ensure_log_directory(self) -> bool:
        """Create log directory if it doesn't exist. Returns True if successful."""
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            (LOG_DIR / "requests").mkdir(exist_ok=True)
            (LOG_DIR / "responses").mkdir(exist_ok=True)
            return True  # noqa: TRY300
        except (PermissionError, OSError) as exc:
            logger.warning("Logging disabled - cannot create log directory %s: %s", LOG_DIR, exc)
            return False

    def get_recent_requests(self, limit: int = 100, offset: int = 0) -> list[dict[str, typing.Any]]:
        """Get recent requests with pagination."""
        if not self.log_enabled:
            return []

        current_date = datetime.utcnow().strftime("%Y%m%d_%H")  # noqa: DTZ003

        try:
            request_log = LOG_DIR / "requests" / f"requests_{current_date}.jsonl"
            if request_log.exists():
                with request_log.open() as f:
                    all_requests = [json.loads(line) for line in f if line.strip()]

                # Apply pagination
                start_idx = offset
                end_idx = offset + limit
                paginated = all_requests[start_idx:end_idx]

                return paginated[::-1]  # Most recent first

        except Exception:
            logger.exception("Failed to read requests")
            return []

    def get_request_by_id(self, request_id: str) -> dict[str, typing.Any] | None:
        """Get specific request by ID."""
        if not self.log_enabled:
            return None

        try:
            # Search in current day's requests
            current_date = datetime.utcnow().strftime("%Y%m%d_%H")  # noqa: DTZ003
            request_log = LOG_DIR / "requests" / f"requests_{current_date}.jsonl"
            if request_log.exists():
                with request_log.open() as f:
                    for line in f:
                        if line.strip():
                            req = json.loads(line)
                            if req.get("request_id") == request_id:
                                return req
        except Exception:
            logger.exception("Failed to find request")
            return None

    def get_log_stats(self) -> dict[str, typing.Any]:
        """Get logging statistics."""
        stats = {
            "log_enabled": self.log_enabled,
            "log_directory": str(LOG_DIR),
            "total_requests_today": 0,
            "total_size_mb": 0.0,
            "files_count": 0,
            "oldest_log": None,
            "newest_log": None,
        }

        if not self.log_enabled:
            return stats

        try:
            current_date = datetime.utcnow().strftime("%Y%m%d")  # noqa: DTZ003

            # Count requests today
            for log_file in LOG_DIR.rglob(f"requests_{current_date}*"):
                if log_file.is_file():
                    with log_file.open() as f:
                        stats["total_requests_today"] += sum(1 for line in f if line.strip())

            # Calculate total size and file count
            all_files = list(LOG_DIR.rglob("*.jsonl"))
            stats["files_count"] = len(all_files)
            stats["total_size_mb"] = sum(f.stat().st_size for f in all_files if f.is_file()) / (1024 * 1024)

            # Get oldest and newest logs
            if all_files:
                stats["oldest_log"] = min((f.stat().st_mtime, f.name) for f in all_files)[1]
                stats["newest_log"] = max((f.stat().st_mtime, f.name) for f in all_files)[1]

        except Exception:
            logger.exception("Failed to get log stats")

        return stats


# Singleton instance for dependency injection
_audit_logger_instance: RequestAuditLogger | None = None


def get_audit_logger() -> RequestAuditLogger:
    """Get or create audit logger instance."""
    global _audit_logger_instance  # noqa: PLW0603
    if _audit_logger_instance is None:
        _audit_logger_instance = RequestAuditLogger()
    return _audit_logger_instance
