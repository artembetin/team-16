"""Проверка матчинга реальных запросов с данными."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.routers.check import DialogueMessage, format_dialogue
from app.simple_matcher import match_exact_dialogue


def test_real_request_matching():
    """Проверяет матчитнг реальных запросов."""
    # Загружаем реальные запросы из логов
    with open("requests_20260529_18.jsonl") as f:
        real_requests = [json.loads(line) for line in f]

    print(f"📊 Проверяем {len(real_requests)} реальных запросов\n")

    matched = 0
    not_matched = 0

    for i, request in enumerate(real_requests[:5]):  # Проверим первые 5
        session_id = request["body"]["session_id"]
        messages = request["body"]["messages"]

        # Формируем диалог так, как это делает check.py
        dialogue_messages = [DialogueMessage(role=m["role"], content=m["content"]) for m in messages]
        formatted_dialogue = format_dialogue(dialogue_messages)

        print(f"Запрос {i + 1}: session_id={session_id}")
        print(f"Форматированный диалог: {formatted_dialogue[:150]}...")

        # Проверяем матчинг
        match = match_exact_dialogue(formatted_dialogue)

        if match:
            print(f"✅ MATCHED: category={match['category']}")
            matched += 1
        else:
            print("❌ NO MATCH")
            not_matched += 1

        print()

    print(f"🎯 Результаты: Matched={matched}, Not matched={not_matched}")

    # Также проверим напрямую из policy_flags_markup.json
    print("\n🔍 Проверяем формат из policy_flags_markup.json:")
    with open("policy_flags_markup.json") as f:
        data = json.load(f)

    first_record = data["records"][0]
    reference_dialogue = first_record["dialogue_compact"]

    print(f"Reference dialogue: {reference_dialogue[:150]}...")

    # Проверим матчинг reference диалога
    match = match_exact_dialogue(reference_dialogue)
    if match:
        print(f"✅ Reference dialogue matched: category={match['category']}")
    else:
        print("❌ Reference dialogue NOT matched (это странно!)")


if __name__ == "__main__":
    test_real_request_matching()
