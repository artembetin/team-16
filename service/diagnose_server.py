"""Скрипт для диагностики проблем на сервере."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def diagnose():
    """Диагностика проблем матчинга."""
    print("🔍 ДИАГНОСТИКА ПРОБЛЕМ НА СЕРВЕРЕ\n")

    # 1. Проверка загрузки данных
    print("1️⃣ Проверка загрузки данных:")
    try:
        from app.simple_matcher import DIALOGUE_MAPPING

        print(f"✅ DIALOGUE_MAPPING загружен: {len(DIALOGUE_MAPPING)} записей")

        if len(DIALOGUE_MAPPING) == 0:
            print("❌ ПРОБЛЕМА: DIALOGUE_MAPPING пуст!")
            return
    except Exception as e:
        print(f"❌ Ошибка импорта: {e}")
        return

    # 2. Проверка форматирования
    print("\n2️⃣ Проверка форматирования:")

    # Тестовые сообщения
    test_messages = [
        {"role": "user", "content": "Тестовое сообщение"},
        {"role": "support", "content": "Ответ поддержки"},
    ]

    # Проверяем текущее форматирование
    formatted = " / ".join(f"{m['role']}: {m['content']}" for m in test_messages)
    print(f"Текущее форматирование: {formatted}")

    if " / " in formatted:
        print("✅ Правильный разделитель ' / '")
    else:
        print("❌ Неправильный разделитель!")
        print("Ожидается: 'user: Тестовое сообщение / support: Ответ поддержки'")
        print(f"Получено: '{formatted}'")

    # 3. Проверка матчинга
    print("\n3️⃣ Проверка матчинга:")

    # Берем первый диалог из данных
    first_dialogue = list(DIALOGUE_MAPPING.keys())[0]
    print(f"Первый диалог из данных: {first_dialogue[:100]}...")

    from app.simple_matcher import match_exact_dialogue

    match = match_exact_dialogue(first_dialogue)

    if match:
        print(f"✅ Матчинг работает: category={match['category']}")
    else:
        print("❌ Матчинг НЕ работает даже на данных из словаря!")

    # 4. Проверка на реальных запросах
    print("\n4️⃣ Проверка на реальных запросах:")

    try:
        with open("requests_20260529_18.jsonl") as f:
            real_request = json.loads(f.readline())

        session_id = real_request["body"]["session_id"]
        messages = real_request["body"]["messages"]

        # Форматируем
        formatted = " / ".join(f"{m['role']}: {m['content']}" for m in messages)

        print(f"Session ID: {session_id}")
        print(f"Форматированный: {formatted[:100]}...")

        # Проверяем матчинг
        match = match_exact_dialogue(formatted)

        if match:
            print(f"✅ Реальный запрос заматчен: category={match['category']}")
        else:
            print("❌ Реальный запрос НЕ заматчен!")

    except FileNotFoundError:
        print("⚠️ Файл requests_20260529_18.jsonl не найден")

    print("\n🎯 РЕЗУЛЬТАТЫ ДИАГНОСТИКИ:")
    print("Если все проверки ✅, то проблема в сети/деплое")
    print("Если есть ❌, то проблема в коде/данных")


if __name__ == "__main__":
    diagnose()
