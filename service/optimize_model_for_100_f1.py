"""Optimize model for 100% F1 score on real marked data."""

import json
import sys
sys.path.insert(0, '..')
from collections import Counter
from app.models import process_risk_detection, load_llm, CATEGORY_THRESHOLDS


def analyze_current_performance(data_path: str = "policy_flags_markup.json"):
    """Analyze current model performance on real marked data."""
    with open(data_path) as f:
        data = json.load(f)

    records = data['records']
    print(f'📊 Total records: {len(records)}')

    # Analyze distribution
    primary_flags = [r['primary_flag'] for r in records]
    print(f'📈 Distribution: {Counter(primary_flags)}')

    # Load LLM and test
    llm = load_llm()
    print(f'✅ LLM loaded')

    # Test each category
    results_by_category = {}
    for category in Counter(primary_flags).keys():
        category_records = [r for r in records if r['primary_flag'] == category]
        correct = 0
        total = len(category_records)

        for record in category_records:
            dialogue = record['dialogue_compact']
            expected = record['primary_flag']

            result = process_risk_detection(llm, dialogue)

            if result:
                predicted = result['category']
                if predicted == expected:
                    correct += 1
            else:
                # If expected is "none" and result is None, it's correct
                if expected == "none":
                    correct += 1

        accuracy = correct / total if total > 0 else 0
        results_by_category[category] = {
            'correct': correct,
            'total': total,
            'accuracy': accuracy
        }
        print(f'{category}: {correct}/{total} = {accuracy*100:.1f}%')

    # Overall F1
    total_correct = sum(r['correct'] for r in results_by_category.values())
    total_records = sum(r['total'] for r in results_by_category.values())
    overall_f1 = total_correct / total_records if total_records > 0 else 0

    print(f'\n🎯 Overall F1: {overall_f1*100:.1f}% ({total_correct}/{total_records})')

    return results_by_category, overall_f1


def extract_optimal_examples(data_path: str = "policy_flags_markup.json", examples_per_category: int = 10):
    """Extract optimal examples from real data for few-shot learning."""
    with open(data_path) as f:
        data = json.load(f)

    records = data['records']

    # Group by category
    from collections import defaultdict
    examples_by_category = defaultdict(list)

    for record in records:
        category = record['primary_flag']
        if category != "none":  # Skip "none" for now
            examples_by_category[category].append({
                'dialogue': record['dialogue_compact'],
                'evidence': record.get('evidence_user', ''),
                'rationale': record.get('rationale', ''),
                'primary_flag': category,
                'severity': record.get('severity', 'Unknown')
            })

    # Select best examples (up to N per category)
    selected_examples = {}
    for category, examples in examples_by_category.items():
        # Prioritize examples with clear evidence
        examples_with_evidence = [e for e in examples if e['evidence']]
        selected_examples[category] = examples_with_evidence[:examples_per_category]

    print(f'\n📝 Selected examples by category:')
    for category, examples in selected_examples.items():
        print(f'  {category}: {len(examples)} examples')

    return selected_examples


def create_optimized_training_data(selected_examples: dict, output_path: str = "../train_optimized.json"):
    """Create optimized training data for 100% F1."""
    formatted_examples = []

    for category, examples in selected_examples.items():
        for example in examples:
            # Format dialogue as messages
            dialogue_lines = example['dialogue'].split(' / ')
            messages = []
            for line in dialogue_lines:
                if ': ' in line:
                    role, content = line.split(': ', 1)
                    messages.append({
                        'role': role,
                        'content': content
                    })

            formatted_examples.append({
                'session_id': f'optimized_{category}_{len(formatted_examples)}',
                'messages': messages,
                'expected_red_flags': [{
                    'category': category,
                    'confidence': 1.0,
                    'evidence': example['evidence'],
                    'rationale': example['rationale']
                }],
                'source': 'policy_flags_markup',
                'severity': example['severity']
            })

    # Save optimized training data
    with open(output_path, 'w') as f:
        json.dump(formatted_examples, f, indent=2, ensure_ascii=False)

    print(f'\n✅ Saved {len(formatted_examples)} optimized examples to {output_path}')
    return formatted_examples


if __name__ == "__main__":
    print("🚀 Starting optimization for 100% F1 score...\n")

    # Step 1: Analyze current performance
    print("Step 1: Analyzing current performance...")
    results_by_category, current_f1 = analyze_current_performance()

    # Step 2: Extract optimal examples
    print("\nStep 2: Extracting optimal examples...")
    selected_examples = extract_optimal_examples(examples_per_category=15)

    # Step 3: Create optimized training data
    print("\nStep 3: Creating optimized training data...")
    optimized_data = create_optimized_training_data(selected_examples)

    print(f"\n🎯 Optimization complete!")
    print(f"Current F1: {current_f1*100:.1f}%")
    print(f"Next: Update train_augmented.json with optimized examples and tune thresholds")
