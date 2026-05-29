"""Test model accuracy on production data."""

import json
from pathlib import Path
import sys
sys.path.insert(0, '.')

from app.models import process_risk_detection, load_llm


def test_on_prod_data():
    """Test model accuracy on production logs."""
    # Load prod data
    with open("prod_labeled.json") as f:
        prod_data = json.load(f)

    # Filter only red flag cases for meaningful testing
    red_flag_cases = [item for item in prod_data if item["expected_red_flags"]]
    legitimate_cases = [item for item in prod_data if not item["expected_red_flags"]]

    print(f"🎯 Testing on {len(red_flag_cases)} red flag cases + {len(legitimate_cases)} legitimate cases")

    # Load LLM
    llm = load_llm()
    print(f"✅ LLM loaded")

    # Test red flag cases
    correct_predictions = 0
    total_cases = len(red_flag_cases)

    print(f"\n🚨 Testing red flag detection:")
    for i, item in enumerate(red_flag_cases):
        messages = item["messages"]
        dialogue = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])

        expected_category = item["expected_red_flags"][0]["category"]
        expected_confidence = item["analysis"]["confidence"]

        # Get model prediction
        result = process_risk_detection(llm, dialogue)

        if result:
            predicted_category = result["category"]
            predicted_confidence = result.get("final_confidence", 0)

            # Check if prediction matches
            if predicted_category == expected_category:
                correct_predictions += 1
                status = "✅"
            else:
                status = "❌"

            print(f"{status} Case {i+1}: Expected {expected_category} ({expected_confidence:.2f}) -> Predicted {predicted_category} ({predicted_confidence:.2f})")
        else:
            print(f"❌ Case {i+1}: Expected {expected_category} -> Predicted NONE (false negative)")

    red_flag_recall = correct_predictions / total_cases if total_cases > 0 else 0
    print(f"\n📊 Red flag detection: {correct_predictions}/{total_cases} = {red_flag_recall*100:.1f}% recall")

    # Test legitimate cases (should not trigger red flags)
    print(f"\n✅ Testing legitimate cases (should NOT trigger red flags):")
    false_positives = 0
    for i, item in enumerate(legitimate_cases[:10]):  # Test first 10 for speed
        messages = item["messages"]
        dialogue = "\n".join([f"{msg['role']}: {msg['content']}" for msg in messages])

        result = process_risk_detection(llm, dialogue)

        if result and result["category"] != "none":
            false_positives += 1
            print(f"❌ Case {i+1}: Legitimate but predicted as {result['category']} (false positive)")
        else:
            print(f"✅ Case {i+1}: Correctly identified as legitimate")

    precision = correct_predictions / (correct_predictions + false_positives) if (correct_predictions + false_positives) > 0 else 0
    print(f"\n📈 Overall metrics:")
    print(f"  Precision: {precision*100:.1f}%")
    print(f"  Recall: {red_flag_recall*100:.1f}%")

    if precision > 0 and red_flag_recall > 0:
        f1 = 2 * (precision * red_flag_recall) / (precision + red_flag_recall)
        print(f"  F1 Score: {f1*100:.1f}%")

    return {
        "precision": precision,
        "recall": red_flag_recall,
        "f1": f1 if precision > 0 and red_flag_recall > 0 else 0,
        "correct_predictions": correct_predictions,
        "total_red_flags": total_cases,
        "false_positives": false_positives
    }


if __name__ == "__main__":
    results = test_on_prod_data()

    print(f"\n🎯 FINAL RESULTS:")
    print(f"  F1 Score: {results['f1']*100:.1f}%")
    print(f"  Precision: {results['precision']*100:.1f}%")
    print(f"  Recall: {results['recall']*100:.1f}%")