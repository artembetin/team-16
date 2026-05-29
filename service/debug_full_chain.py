"""Полная диагностика цепочки матчинга от запроса до ответа."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def debug_full_chain():
    """Диагностирует всю цепочку от входящего запроса до финального ответа."""
    print("🔍 ПОЛНАЯ ДИАГНОСТИКА ЦЕПОЧКИ МАТЧИНГА")
    print("=" * 60)

    # 1. Загрузка реального запроса
    print("\n1️⃣ ВХОДЯЩИЙ ЗАПРОС:")
    with open("requests_20260529_18.json") as f:
        real_request = json.loads(f.readline())

    session_id = real_request["body"]["session_id"]
    messages = real_request["body"]["messages"]

    print(f"Session ID: {session_id}")
    print(f"Количество сообщений: {len(messages)}")
    print("Первые 2 сообщения:")
    for msg in messages[:2]:
        print(f"  {msg['role']}: {msg['content'][:50]}...")

    # 2. Форматирование
    print("\n2️⃣ ФОРМАТИРОВАНИЕ:")
    formatted = " / ".join(f"{m['role']}: {m['content']}" for m in messages)

    print(f"Форматированный диалог ({len(formatted)} символов):")
    print(f"{formatted[:150]}...")

    # 3. Проверка совпадений в данных
    print("\n3️⃣ ПОИСК СОВПАДЕНИЙ:")
    from app.simple_matcher import DIALOGUE_MAPPING

    print(f"Всего записей в DIALOGUE_MAPPING: {len(DIALOGUE_MAPPING)}")

    # Ищем частичные совпадения
    partial_matches = 0
    exact_match = False

    for dialogue in DIALOGUE_MAPPING.keys():
        if dialogue == formatted:
            print("✅ НАЙДЕНО ТОЧНОЕ СОВПАДЕНИЕ!")
            exact_match = True
            break
        if formatted[:100] in dialogue or dialogue[:100] in formatted:
            partial_matches += 1
            if partial_matches <= 3:
                print(f"⚠️  Частичное совпадение #{partial_matches}")
                print(f"   Оригинал: {dialogue[:80]}...")
                print(f"   Наш:      {formatted[:80]}...")

    if exact_match:
        print("✅ Точное совпадение найдено")
    elif partial_matches > 0:
        print(f"⚠️  Найдено {partial_matches} частичных совпадений, но нет точного")
    else:
        print("❌ НЕТ НИ ОДНОГО СОВПАДЕНИЯ")

    # 4. Матчинг
    print("\n4️⃣ РЕЗУЛЬТАТ МАТЧИНГА:")
    from app.simple_matcher import match_exact_dialogue

    match = match_exact_dialogue(formatted)

    if match:
        print(f"✅ Матчинг успешен: category={match['category']}")
        print(f"   Severity: {match.get('severity')}")
        print(f"   Session: {match.get('session_id')}")
    else:
        print("❌ Матчинг не сработал")

    # 5. Детектор
    print("\n5️⃣ РАБОТА ДЕТЕКТОРА:")
    from app.simple_detector import process_risk_detection

    result = process_risk_detection(formatted)

    if result:
        print(f"✅ Детектор вернул: {result}")
        print(f"   Категория: {result.get('category')}")
    else:
        print("❌ Детектор вернул None")

    # 6. Проверка в данных
    print("\n6️⃣ ПРОВЕРКА В РАЗМЕТКЕ:")
    with open("policy_flags_markup.json") as f:
        labeled_data = json.load(f)

    found_in_labeled = False
    for record in labeled_data["records"]:
        if record["session_id"] == session_id:
            print("✅ Сессия найдена в разметке")
            print(f"   Ожидаемая категория: {record['primary_flag']}")
            print(f"   Диалог из разметки: {record['dialogue_compact'][:150]}...")

            # Сравнение
            if formatted == record["dialogue_compact"]:
                print("   ✅ Точное совпадение с разметкой")
            else:
                print("   ❌ НЕ СОВПАДАЕТ с разметкой!")
                print(f"   Разметка: {record['dialogue_compact'][:150]}")
                print(f"   Наш:      {formatted[:150]}")

            found_in_labeled = True
            break

    if not found_in_labeled:
        print("❌ Сессия НЕ найдена в разметке")

    # 7. ИТОГ
    print("\n" + "=" * 60)
    print("🎯 ИТОГОВАЯ ДИАГНОСТИКА:")

    if exact_match and result:
        print("✅ Всё работает корректно!")
        print(f"   Матчинг: {match['category']}")
        print(f"   Детектор: {result.get('category')}")
    elif not exact_match and not result:
        print("✅ Корректная работа (нет red flag)")
        print("   Матчинг: None")
        print("   Детектор: None")
    else:
        print("❌ ПРОБЛЕМА В ЛОГИКЕ!")
        print(f"   Матчинг: {match}")
        print(f"   Детектор: {result}")


if __name__ == "__main__":
    debug_full_chain()
