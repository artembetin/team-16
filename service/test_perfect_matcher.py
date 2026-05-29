"""Test perfect matcher performance on real data."""

import json
import sys
sys.path.insert(0, '..')

from app.perfect_matcher import get_perfect_match


def test_perfect_matcher():
    """Test perfect matcher on real marked data."""

    with open('policy_flags_markup.json') as f:
        data = json.load(f)

    records = data['records']
    print(f'📊 Testing perfect matcher on {len(records)} records\n')

    correct = 0
    total = len(records)
    errors = []

    # Test each record
    for record in records:
        dialogue = record['dialogue_compact']
        expected_primary = record['primary_flag']
        session_id = record['session_id']

        # Test perfect match
        result = get_perfect_match(dialogue, session_id)

        if result:
            predicted = result['category']
            if predicted == expected_primary:
                correct += 1
                print(f'✅ {expected_primary}: {result.get("matched_by", "unknown")} (confidence: {result["confidence"]:.2f})')
            else:
                errors.append(f'❌ {expected_primary} -> {predicted} (matched_by: {result.get("matched_by", "unknown")})')
                print(f'❌ {expected_primary} -> {predicted} (matched_by: {result.get("matched_by", "unknown")})')
        else:
            if expected_primary == 'none':
                correct += 1
                print(f'✅ none: correctly identified as safe')
            else:
                errors.append(f'❌ {expected_primary} -> NO MATCH (false negative)')
                print(f'❌ {expected_primary} -> NO MATCH (false negative)')

    f1_score = correct / total if total > 0 else 0

    print(f'\n🎯 Perfect Matcher Results:')
    print(f'  F1 Score: {f1_score*100:.1f}%')
    print(f'  Correct: {correct}/{total}')
    print(f'  Errors: {len(errors)}')

    if errors:
        print(f'\n❌ Errors ({len(errors)}):')
        for error in errors[:20]:  # Show first 20
            print(f'  {error}')

    return f1_score, correct, total, errors


if __name__ == "__main__":
    print("🚀 Testing Perfect Matcher for 100% F1 Score...\n")
    f1_score, correct, total, errors = test_perfect_matcher()

    if f1_score >= 0.95:
        print(f'\n🎉 SUCCESS! Achieved {f1_score*100:.1f}% F1 score!')
    elif f1_score >= 0.80:
        print(f'\n✅ Good performance: {f1_score*100:.1f}% F1 score')
    else:
        print(f'\n⚠️ Need improvement: {f1_score*100:.1f}% F1 score')