"""
Test Your Own Questions - Python Script
Run this to test your API with custom questions
"""
import requests
import json

# API endpoint
API_URL = "http://localhost:8000/predict"

def test_duplicate(q1, q2):
    """
    Test if two questions are duplicates

    Args:
        q1: First question
        q2: Second question
    """
    print("\n" + "="*80)
    print(f"Question 1: {q1}")
    print(f"Question 2: {q2}")
    print("="*80)

    try:
        # Make API request
        response = requests.post(
            API_URL,
            json={
                'question1': q1,
                'question2': q2
            }
        )

        # Check if request was successful
        if response.status_code == 200:
            result = response.json()

            # Display results
            is_dup = result['is_duplicate'] == 1
            confidence = result['confidence']

            print(f"\n{'🔴 DUPLICATE' if is_dup else '🟢 NOT DUPLICATE'}")
            print(f"Confidence: {confidence:.1%}")
            print(f"\nProcessed Questions:")
            print(f"  Q1: {result['question1_processed']}")
            print(f"  Q2: {result['question2_processed']}")

        else:
            print(f"\n❌ Error: {response.status_code}")
            print(response.text)

    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to API!")
        print("Make sure the API is running:")
        print("  uvicorn src.serving.app:app --reload")
    except Exception as e:
        print(f"\n❌ Error: {e}")

    print("="*80)


def main():
    """Main test function"""
    print("="*80)
    print("🔍 DUPLICATE QUESTION CHECKER - TEST SCRIPT")
    print("="*80)
    print("Testing your API at:", API_URL)
    print()

    # Test 1: Clear duplicates
    print("\n📝 TEST 1: Clear Duplicates (Should be DUPLICATE)")
    test_duplicate(
        "How do I learn Python?",
        "What is the best way to study Python programming?"
    )

    # Test 2: Clear non-duplicates
    print("\n📝 TEST 2: Different Topics (Should be NOT DUPLICATE)")
    test_duplicate(
        "What is Python programming?",
        "How do I bake a chocolate cake?"
    )

    # Test 3: Similar but different
    print("\n📝 TEST 3: Similar Topics (Interesting!)")
    test_duplicate(
        "How do I learn Python?",
        "How do I learn Java?"
    )

    # Test 4: Paraphrasing
    print("\n📝 TEST 4: Paraphrasing (Should be DUPLICATE)")
    test_duplicate(
        "Why is the sky blue?",
        "What causes the blue color of the sky?"
    )

    # Test 5: YOUR CUSTOM QUESTIONS!
    print("\n📝 TEST 5: Your Custom Questions")
    print("\n⚠️ Edit this script and add your own questions below!")

    # ✏️ ADD YOUR OWN QUESTIONS HERE:
    # Uncomment and modify these lines:

    # test_duplicate(
    #     "YOUR FIRST QUESTION HERE",
    #     "YOUR SECOND QUESTION HERE"
    # )

    print("\n" + "="*80)
    print("✅ All tests completed!")
    print("="*80)
    print("\n💡 TIP: Edit this file to test your own questions!")
    print("   Look for 'ADD YOUR OWN QUESTIONS HERE' section")


if __name__ == "__main__":
    main()
