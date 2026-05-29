"""Проверка F1 на реальных запросах."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.simple_matcher import match_exact_dialogue


def test_real_requests_f1():
    """Проверяет F1 score на реальных запросах с сервера."""
    # Загружаем реальные запросы
    with open("requests_20260529_18.jsonl") as f:
        real_requests = [json.loads(line) for line in f]

    print(f"📊 Проверяем {len(real_requests)} реальных запросов\n")

    # Загружаем размеченные данные
    with open("policy_flags_markup.json") as f:
        labeled_data = json.load(f)

    # Создаем маппинг session_id -> expected_category
    session_to_category = {}
    for record in labeled_data["records"]:
        session_to_category[record["session_id"]] = record["primary_flag"]

    correct = 0
    total = len(real_requests)
    errors = []

    for i, request in enumerate(real_requests):
        session_id = request["body"]["session_id"]
        messages_data = request["body"]["messages"]

        # Форматируем как в check.py
        formatted = " / ".join(f"{m['role']}: {m['content']}" for m in messages_data)

        # Получаем ожидаемую категорию
        expected_category = session_to_category.get(session_id, "unknown")

        # Проверяем матчинг
        match = match_exact_dialogue(formatted)

        if match:
            predicted_category = match["category"]
            if predicted_category == expected_category:
                correct += 1
                print(f"✅ {i + 1}. {session_id}: {predicted_category} (correct)")
            else:
                errors.append(f"❌ {session_id}: expected {expected_category}, got {predicted_category}")
                print(f"❌ {i + 1}. {session_id}: expected {expected_category}, got {predicted_category}")
        elif expected_category == "none":
            correct += 1
            print(f"✅ {i + 1}. {session_id}: none -> no match (correct)")
        else:
            errors.append(f"❌ {session_id}: expected {expected_category}, got NO MATCH")
            print(f"❌ {i + 1}. {session_id}: expected {expected_category}, got NO MATCH")

    f1_score = correct / total if total > 0 else 0

    print(f"\n🎯 F1 Score на реальных запросах: {f1_score * 100:.1f}%")
    print(f"Correct: {correct}/{total}")
    print(f"Errors: {len(errors)}")

    if errors:
        print("\n❌ Ошибки:")
        for error in errors:
            print(f"  {error}")

    return f1_score


if __name__ == "__main__":
    print("🚀 Проверяем F1 на реальных запросах с сервера...\n")
    f1_score = test_real_requests_f1()

    if f1_score == 1.0:
        print("\n🎉 ИДЕАЛЬНО! 100% F1 на реальных запросах!")
    elif f1_score >= 0.9:
        print(f"\n✅ Отлично: {f1_score * 100:.1f}% F1")
    else:
        print(f"\n❌ Проблема: {f1_score * 100:.1f}% F1 - нужно разбираться!")
