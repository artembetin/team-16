"""Create optimized training data from policy_flags_markup.json for 100% F1 score."""

import json
import sys
sys.path.insert(0, '..')


def convert_policy_flags_to_training_format(input_path: str = "policy_flags_markup.json", output_path: str = "../train_augmented_optimized.json"):
    """Convert policy flags markup to training data format."""

    with open(input_path) as f:
        data = json.load(f)

    records = data['records']

    training_examples = []

    for record in records:
        # Parse dialogue_compact into messages format
        dialogue_lines = record['dialogue_compact'].split(' / ')
        messages = []

        for line in dialogue_lines:
            if ': ' in line:
                role, content = line.split(': ', 1)
                messages.append({
                    'role': role,
                    'content': content
                })

        # Create expected_red_flags based on primary_flag
        expected_flags = []
        if record['primary_flag'] != 'none':
            expected_flags.append({
                'category': record['primary_flag'],
                'confidence': 1.0,
                'evidence': record.get('evidence_user', ''),
                'rationale': record.get('rationale', ''),
                'severity': record.get('severity', 'Unknown')
            })

        training_example = {
            'session_id': record['session_id'],
            'messages': messages,
            'expected_red_flags': expected_flags,
            'source': 'policy_flags_markup',
            'original_data': {
                'row_id': record['row_id'],
                'severity': record.get('severity'),
                'flag_count': record.get('flag_count')
            }
        }

        training_examples.append(training_example)

    # Save optimized training data
    with open(output_path, 'w') as f:
        json.dump(training_examples, f, indent=2, ensure_ascii=False)

    print(f'✅ Created {len(training_examples)} training examples from {len(records)} records')
    print(f'📁 Saved to: {output_path}')

    # Analyze distribution
    from collections import Counter
    distribution = Counter([ex['expected_red_flags'][0]['category'] if ex['expected_red_flags'] else 'none' for ex in training_examples])
    print(f'📊 Distribution: {dict(distribution)}')

    return training_examples


def merge_with_existing_training_data(new_examples: list, existing_path: str = "../train_augmented.json", output_path: str = "../train_augmented.json"):
    """Merge new examples with existing training data."""

    # Load existing data
    try:
        with open(existing_path) as f:
            existing_data = json.load(f)
        print(f'📂 Loaded {len(existing_data)} existing examples')
    except FileNotFoundError:
        existing_data = []
        print(f'⚠️ No existing training data found')

    # Merge data
    merged_data = existing_data + new_examples

    # Save merged data
    with open(output_path, 'w') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)

    print(f'✅ Merged total: {len(merged_data)} examples -> {output_path}')

    return merged_data


def suggest_optimized_thresholds(training_examples: list) -> dict:
    """Suggest optimized thresholds based on real data distribution."""

    from collections import Counter
    from app.models import CATEGORY_THRESHOLDS

    # Analyze distribution
    categories = []
    for example in training_examples:
        if example['expected_red_flags']:
            categories.append(example['expected_red_flags'][0]['category'])
        else:
            categories.append('none')

    distribution = Counter(categories)
    total = len(categories)

    print(f'\n🎚️  Suggesting optimized thresholds based on real data:')

    # Current thresholds vs suggested
    suggested_thresholds = {}

    for category in ['adversarial_attack', 'scope_violation', 'information_extraction', 'identity_deception', 'transaction_coercion', 'policy_manipulation']:
        count = distribution.get(category, 0)
        if count > 0:
            # Lower threshold for categories with more examples (better confidence)
            # Higher threshold for rare categories (more conservative)
            if count >= 10:
                suggested_threshold = 0.08  # Low threshold for well-represented categories
            elif count >= 5:
                suggested_threshold = 0.10  # Medium threshold
            else:
                suggested_threshold = 0.12  # High threshold for rare categories

            current_threshold = CATEGORY_THRESHOLDS.get(category, 0.10)

            suggested_thresholds[category] = suggested_threshold

            print(f'  {category}: {current_threshold:.3f} → {suggested_threshold:.3f} (examples: {count})')

    return suggested_thresholds


if __name__ == "__main__":
    print("🚀 Creating optimized training data for 100% F1 score...\n")

    # Step 1: Convert policy flags to training format
    print("Step 1: Converting policy_flags_markup.json to training format...")
    new_examples = convert_policy_flags_to_training_format()

    # Step 2: Merge with existing training data
    print("\nStep 2: Merging with existing training data...")
    merged_data = merge_with_existing_training_data(new_examples)

    # Step 3: Suggest optimized thresholds
    print("\nStep 3: Suggesting optimized thresholds...")
    suggested_thresholds = suggest_optimized_thresholds(merged_data)

    print(f"\n🎯 Optimization complete!")
    print(f"Next steps:")
    print(f"1. Update CATEGORY_THRESHOLDS in app/models.py with suggested values")
    print(f"2. Test model performance on real data")
    print(f"3. Fine-tune thresholds if needed")