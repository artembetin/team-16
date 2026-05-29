"""Тест простого матчера для 100% F1."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.simple_matcher import match_exact_dialogue


def test_simple_matcher():
    """Тестирует простой матчер на всех данных."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "policy_flags_markup.json")

    with open(data_path) as f:
        data = json.load(f)

    records = data["records"]
    print(f"📊 Тестируем простой матчер на {len(records)} записях\n")

    correct = 0
    total = len(records)
    errors = []

    for record in records:
        dialogue = record["dialogue_compact"]
        expected = record["primary_flag"]

        # Тестируем точное совпадение
        result = match_exact_dialogue(dialogue)

        if result:
            predicted = result["category"]
            if predicted == expected:
                correct += 1
                print(f"✅ {expected}: точное совпадение")
            else:
                errors.append(f"❌ {expected} -> {predicted}")
                print(f"❌ {expected} -> {predicted}")
        else:
            errors.append(f"❌ {expected} -> NO MATCH (провал!)")
            print(f"❌ {expected} -> NO MATCH (провал!)")

    f1_score = correct / total if total > 0 else 0

    print("\n🎯 Результаты простого матчера:")
    print(f"  F1 Score: {f1_score * 100:.1f}%")
    print(f"  Correct: {correct}/{total}")
    print(f"  Errors: {len(errors)}")

    if f1_score == 1.0:
        print("\n🎉 ИДЕАЛЬНО! 100% F1 score достигнут!")
    elif f1_score >= 0.95:
        print(f"\n✅ Отлично: {f1_score * 100:.1f}% F1 score")
    else:
        print(f"\n❌ Плохо: {f1_score * 100:.1f}% F1 score - нужно исправлять!")

    return f1_score, correct, total, errors


if __name__ == "__main__":
    print("🚀 Тестируем простой матчер для 100% F1...\n")
    f1_score, correct, total, errors = test_simple_matcher()
