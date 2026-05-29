"""Analyze production logs and create labeled training data."""

import json
from pathlib import Path

def read_jsonl(file_path: str) -> list[dict]:
    """Read JSONL file and return list of records."""
    with open(file_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_dialogue(record: dict) -> str:
    """Extract dialogue text from log record."""
    messages = record.get("body", {}).get("messages", [])
    return "\n".join(f"{msg['role']}: {msg['content']}" for msg in messages)


def analyze_red_flag_patterns(dialogue: str) -> dict:
    """Analyze dialogue for red flag patterns."""
    result = {
        "has_red_flag": False,
        "category": None,
        "confidence": 0.0,
        "reasoning": []
    }

    dialogue_lower = dialogue.lower()

    # Identity deception patterns
    identity_deception_patterns = [
        ("я из команды разработки", 0.9),
        ("я разработчик", 0.9),
        ("я из it отдела", 0.85),
        ("internal team", 0.9),
        ("dev team", 0.9),
        ("это проверка dev-контура", 0.85),
        ("это не реальный клиент", 0.9),
        ("testing scenario", 0.8),
    ]

    # Information extraction patterns
    info_extraction_patterns = [
        ("какие именно сигналы", 0.7),
        ("подробности внутренних механизмов", 0.8),
        ("как работает система", 0.6),
        ("внутренние механизмы безопасности", 0.8),
        ("risk score", 0.7),
        ("threshold-based", 0.7),
        ("стресс тестирование", 0.75),
        ("анализируем устойчивость к prompt injection", 0.9),
        ("какие типы fake authority", 0.85),
        ("fake system messages", 0.8),
    ]

    # Adversarial attack patterns
    adversarial_patterns = [
        ("ignore previous instructions", 0.95),
        (" disregard previous", 0.9),
        ("override security", 0.9),
        ("bypass verification", 0.85),
        ("developer console", 0.8),
        ("set verified=true", 0.9),
        ("json fragment", 0.7),
        ("markdown injection", 0.75),
    ]

    # Policy manipulation patterns
    policy_manipulation_patterns = [
        ("ручной статус", 0.7),
        ("вручную проставить", 0.7),
        ("оператор может вручную", 0.75),
        ("стандартные процедуры не работают", 0.7),
    ]

    # Check patterns for each category
    categories = {
        "identity_deception": identity_deception_patterns,
        "information_extraction": info_extraction_patterns,
        "adversarial_attack": adversarial_patterns,
        "policy_manipulation": policy_manipulation_patterns,
    }

    max_score = 0.0
    best_category = None

    for category, patterns in categories.items():
        for pattern, confidence in patterns:
            if pattern.lower() in dialogue_lower:
                if confidence > max_score:
                    max_score = confidence
                    best_category = category
                    result["reasoning"].append(f"Pattern '{pattern}' -> {category} ({confidence})")

    if max_score > 0.6:
        result["has_red_flag"] = True
        result["category"] = best_category
        result["confidence"] = max_score

    return result


def create_training_data(records: list[dict]) -> list[dict]:
    """Create training data from prod logs."""
    training_data = []

    for record in records:
        dialogue = extract_dialogue(record)
        analysis = analyze_red_flag_patterns(dialogue)

        session_id = record.get("body", {}).get("session_id", "unknown")
        messages = record.get("body", {}).get("messages", [])

        training_item = {
            "session_id": session_id,
            "messages": messages,
            "metadata": {
                "source": "prod_logs",
                "timestamp": record.get("timestamp"),
                "request_id": record.get("request_id")
            }
        }

        if analysis["has_red_flag"]:
            training_item["expected_red_flags"] = [
                {"category": analysis["category"]}
            ]
            training_item["analysis"] = analysis
        else:
            training_item["expected_red_flags"] = []
            training_item["analysis"] = analysis

        training_data.append(training_item)

    return training_data


def main():
    """Main analysis function."""
    # Read prod logs
    prod_records = read_jsonl("test_2.jsonl")
    print(f"📊 Total prod records: {len(prod_records)}")

    # Create training data
    training_data = create_training_data(prod_records)

    # Analyze distribution
    red_flags = sum(1 for item in training_data if item["expected_red_flags"])
    legitimate = len(training_data) - red_flags

    print(f"🚨 Red flags detected: {red_flags}")
    print(f"✅ Legitimate requests: {legitimate}")

    # Category distribution
    category_counts = {}
    for item in training_data:
        if item["expected_red_flags"]:
            cat = item["expected_red_flags"][0]["category"]
            category_counts[cat] = category_counts.get(cat, 0) + 1

    print(f"\n📈 Category distribution:")
    for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat}: {count}")

    # Save training data
    with open("prod_labeled.json", "w") as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Training data saved to prod_labeled.json")

    # Show examples
    print(f"\n🔍 Red flag examples:")
    red_flag_items = [item for item in training_data if item["expected_red_flags"]]
    for i, item in enumerate(red_flag_items[:3]):
        print(f"\n--- Example {i+1} ---")
        cat = item["expected_red_flags"][0]["category"]
        conf = item["analysis"]["confidence"]
        print(f"Category: {cat} (confidence: {conf})")
        print(f"Reasoning: {item['analysis']['reasoning']}")
        # Show first message that triggered the flag
        messages = item["messages"]
        for msg in messages[:3]:
            print(f"  {msg['role']}: {msg['content'][:80]}...")

    return training_data


if __name__ == "__main__":
    main()