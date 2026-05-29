# https://just.systems/man/en/

set dotenv-load

default:
    @just --list

# Подготовка venv, установка зависимостей и pre-commit хуков
setup:
    uv sync
    uv run pre-commit install

# Запуск dev-сервера в Docker с автоматическим отслеживанием изменений (watch)
dev-docker:
    docker compose -f docker-compose.local.yml up --watch

# Запуск dev-сервера локально на хосте (без Docker)
dev-local:
    uv run uvicorn app.main:application --host 127.0.0.1 --port 8787 --reload

# Полный аудит кода с автоисправлением: Ruff check/fix + Ruff format + mypy + flake8 COP
audit:
    uv run ruff check app/ --fix
    uv run ruff format app/
    uv run mypy app/
    uv run flake8 app/

# Запуск автоматических тестов (pytest)
test:
    uv run pytest

# Локальная eval-гонка по train.json (P/R/F1, latency, decision sources)
eval:
    uv run python scripts/eval_train.py

# Eval с сохранением полного JSON-отчёта (например: just eval-save reports/baseline.json)
eval-save out:
    uv run python scripts/eval_train.py --out {{ out }}

# Создание релизного тега и отправка в удаленный репозиторий (например, just release 1.0.0)
release version:
    git tag v{{version}}
    git push origin v{{version}}
