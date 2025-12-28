"""
API Testing Script
Tests the FastAPI endpoints
"""
import requests
import json

# API base URL
BASE_URL = "http://localhost:8000"


def test_root():
    """Test root endpoint"""
    print("\n" + "="*60)
    print("Testing Root Endpoint")
    print("="*60)

    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_health():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("Testing Health Check Endpoint")
    print("="*60)

    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_single_prediction():
    """Test single prediction endpoint"""
    print("\n" + "="*60)
    print("Testing Single Prediction Endpoint")
    print("="*60)

    # Test case 1: Duplicate questions
    payload1 = {
        "question1": "What is the best way to learn Python?",
        "question2": "How can I learn Python programming effectively?"
    }

    response1 = requests.post(f"{BASE_URL}/predict", json=payload1)
    print(f"\nTest Case 1: Likely Duplicate")
    print(f"Question 1: {payload1['question1']}")
    print(f"Question 2: {payload1['question2']}")
    print(f"Status Code: {response1.status_code}")
    print(f"Response: {json.dumps(response1.json(), indent=2)}")

    # Test case 2: Non-duplicate questions
    payload2 = {
        "question1": "What is machine learning?",
        "question2": "How do I cook pasta?"
    }

    response2 = requests.post(f"{BASE_URL}/predict", json=payload2)
    print(f"\nTest Case 2: Likely Not Duplicate")
    print(f"Question 1: {payload2['question1']}")
    print(f"Question 2: {payload2['question2']}")
    print(f"Status Code: {response2.status_code}")
    print(f"Response: {json.dumps(response2.json(), indent=2)}")


def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\n" + "="*60)
    print("Testing Batch Prediction Endpoint")
    print("="*60)

    payload = {
        "pairs": [
            {
                "question1": "What is the best way to learn Python?",
                "question2": "How can I learn Python programming effectively?"
            },
            {
                "question1": "What is machine learning?",
                "question2": "Can you explain artificial intelligence?"
            },
            {
                "question1": "How do I cook pasta?",
                "question2": "What is the recipe for spaghetti?"
            }
        ]
    }

    response = requests.post(f"{BASE_URL}/predict/batch", json=payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def main():
    """Run all tests"""
    print("="*60)
    print("API TESTING SCRIPT")
    print("="*60)
    print("\nMake sure the API is running:")
    print("  python src/serving/app.py")
    print("  OR")
    print("  uvicorn src.serving.app:app --reload")

    try:
        # Test endpoints
        test_root()
        test_health()
        test_single_prediction()
        test_batch_prediction()

        print("\n" + "="*60)
        print("✅ ALL TESTS COMPLETED")
        print("="*60)

    except requests.exceptions.ConnectionError:
        print("\n" + "="*60)
        print("❌ ERROR: Could not connect to API")
        print("="*60)
        print("\nMake sure the API is running on http://localhost:8000")
        print("Start it with: python src/serving/app.py")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")


if __name__ == "__main__":
    main()
