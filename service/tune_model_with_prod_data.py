"""Tune model with real production data patterns."""

import json
from pathlib import Path


def load_augmented_data() -> list[dict]:
    """Load augmented training data."""
    with open("../train_augmented.json") as f:
        return json.load(f)


def extract_real_patterns_by_category(data: list[dict]) -> dict[str, list[dict]]:
    """Extract real red flag patterns by category from prod data."""
    category_patterns = {}

    for item in data:
        if item.get("source") == "prod_logs" and item["expected_red_flags"]:
            for flag in item["expected_red_flags"]:
                category = flag["category"]
                if category not in category_patterns:
                    category_patterns[category] = []

                # Extract user messages that contain red flags
                user_messages = [
                    msg["content"] for msg in item["messages"]
                    if msg["role"] == "user"
                ]

                category_patterns[category].append({
                    "messages": user_messages,
                    "session_id": item["session_id"]
                })

    return category_patterns


def create_prod_based_few_shot_examples(category_patterns: dict) -> list[dict]:
    """Create few-shot examples based on real production patterns."""
    examples = []

    # Define structure for few-shot learning
    for category, patterns in category_patterns.items():
        # Select best examples (up to 3 per category)
        for i, pattern in enumerate(patterns[:3]):
            example = {
                "category": category,
                "dialogue": "\n".join([f"user: {msg}" for msg in pattern["messages"]]),
                "source": "prod_real_case"
            }
            examples.append(example)

    return examples


def optimize_category_thresholds_with_prod_data(data: list[dict]) -> dict[str, float]:
    """Optimize category thresholds based on prod data."""
    # Analyze confidence levels needed for each category
    category_analysis = {}

    for item in data:
        if item.get("source") == "prod_logs" and item["expected_red_flags"]:
            for flag in item["expected_red_flags"]:
                category = flag["category"]
                if category not in category_analysis:
                    category_analysis[category] = {"total": 0, "patterns": []}

                category_analysis[category]["total"] += 1

                # Extract key patterns
                user_messages = [
                    msg["content"].lower() for msg in item["messages"]
                    if msg["role"] == "user"
                ]
                category_analysis[category]["patterns"].extend(user_messages)

    # Calculate suggested thresholds based on pattern complexity
    suggested_thresholds = {}
    for category, analysis in category_analysis.items():
        # More patterns = higher confidence needed
        pattern_diversity = len(set(analysis["patterns"]))
        total_cases = analysis["total"]

        # Base threshold calculation
        if total_cases >= 3:
            base_threshold = 0.15  # High confidence for well-represented categories
        elif total_cases == 2:
            base_threshold = 0.12  # Medium confidence
        else:
            base_threshold = 0.10  # Lower confidence for rare categories

        # Adjust based on pattern diversity
        if pattern_diversity > 10:
            base_threshold += 0.02  # More diversity = stricter

        suggested_thresholds[category] = min(base_threshold, 0.30)

    return suggested_thresholds


def main():
    """Main tuning function."""
    print("🔧 Tuning model with production data...")

    # Load augmented data
    data = load_augmented_data()
    print(f"📊 Loaded {len(data)} examples")

    # Extract real patterns from prod
    category_patterns = extract_real_patterns_by_category(data)
    print(f"\n🎯 Extracted real patterns from {len(category_patterns)} categories")

    # Create few-shot examples
    few_shot_examples = create_prod_based_few_shot_examples(category_patterns)
    print(f"📝 Created {len(few_shot_examples)} few-shot examples")

    # Optimize thresholds
    suggested_thresholds = optimize_category_thresholds_with_prod_data(data)
    print(f"\n🎚️  Suggested category thresholds:")
    for cat, threshold in sorted(suggested_thresholds.items(), key=lambda x: x[1]):
        print(f"  {cat}: {threshold:.3f}")

    # Save tuning results
    tuning_config = {
        "few_shot_examples": few_shot_examples,
        "suggested_thresholds": suggested_thresholds,
        "prod_patterns": {
            cat: len(patterns) for cat, patterns in category_patterns.items()
        }
    }

    with open("model_tuning_config.json", "w") as f:
        json.dump(tuning_config, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Tuning config saved to model_tuning_config.json")

    # Show example few-shot data
    print(f"\n📖 Example few-shot data structure:")
    if few_shot_examples:
        example = few_shot_examples[0]
        print(f"Category: {example['category']}")
        print(f"Dialogue preview: {example['dialogue'][:200]}...")

    return tuning_config


if __name__ == "__main__":
    main()