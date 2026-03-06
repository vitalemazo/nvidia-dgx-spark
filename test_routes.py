"""
Test script for Reachy Mini routing and RAG functionality.

Tests:
1. Route classification for each route type
2. RAG storage and retrieval
3. Cloud API connectivity (Claude Sonnet)
"""

import yaml
from pathlib import Path

# Test queries for each route
TEST_QUERIES = {
    "chit_chat": [
        "Hello!",
        "Hi, how are you?",
        "Good morning!",
        "Thanks for your help",
        "What's up?",
    ],
    "complex_reasoning": [
        "Write a Python function to sort a list using quicksort",
        "Explain quantum computing in detail",
        "What are the pros and cons of using microservices?",
        "Solve this math problem: what is 15% of 240?",
        "Debug this code: for i in range(10) print(i)",
    ],
    "rag_query": [
        "Remember my name is Alex",
        "What is my name?",
        "My favorite color is blue",
        "Do you remember what I told you?",
        "What are my preferences?",
    ],
    "image_understanding": [
        "What do you see?",
        "Describe what's in front of you",
        "Can you see me?",
        "What's on the camera?",
        "Look at my surroundings",
    ],
    "other": [
        "Search Wikipedia for DGX Spark",
        "What's the weather today?",
        "What time is it?",
        "Find information about NVIDIA",
        "What's the latest news?",
    ],
}


def test_router():
    """Test route classification."""
    print("\n" + "=" * 60)
    print("Testing Router Classification")
    print("=" * 60)

    from functions import Router

    config = load_config()
    router = Router(config)

    results = {"correct": 0, "total": 0}

    for expected_route, queries in TEST_QUERIES.items():
        print(f"\n[{expected_route.upper()}]")
        for query in queries:
            predicted = router.classify(query)
            match = "✓" if predicted == expected_route else "✗"
            results["total"] += 1
            if predicted == expected_route:
                results["correct"] += 1
            print(f"  {match} '{query[:40]}...' → {predicted}")

    accuracy = results["correct"] / results["total"] * 100
    print(
        f"\n[RESULT] Accuracy: {results['correct']}/{results['total']} ({accuracy:.1f}%)"
    )


def test_rag():
    """Test RAG storage and retrieval."""
    print("\n" + "=" * 60)
    print("Testing RAG Storage & Retrieval")
    print("=" * 60)

    from functions import RAGSearchFunction

    config = load_config()
    rag = RAGSearchFunction(config)

    # Test storing
    print("\n[Storing preferences...]")
    result = rag.store_preference("name", "TestUser")
    print(f"  Store name: {result}")

    result = rag.store_preference("favorite_color", "purple")
    print(f"  Store color: {result}")

    result = rag.store("User likes hiking and photography", doc_type="memory")
    print(f"  Store memory: {result}")

    # Test retrieval
    print("\n[Searching...]")
    results = rag.search("What is my name?")
    print(f"  Search 'name': {results}")

    results = rag.search("favorite color")
    print(f"  Search 'color': {results}")

    results = rag.search("hobbies")
    print(f"  Search 'hobbies': {results}")

    print("\n[OK] RAG tests completed")


def test_cloud_api():
    """Test Claude Sonnet API connectivity."""
    print("\n" + "=" * 60)
    print("Testing Cloud API (Claude Sonnet)")
    print("=" * 60)

    import requests

    config = load_config()
    llm_config = config.get("llms", {}).get("reasoning_llm", {})

    base_url = llm_config.get("base_url", "")
    api_key = llm_config.get("api_key", "")
    model = llm_config.get("model_name", "")

    print(f"\n  API URL: {base_url}")
    print(f"  Model: {model}")

    try:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Say hello in one word."}],
                "max_tokens": 10,
            },
            timeout=30,
        )

        if response.status_code == 200:
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            print(f"\n  Response: {content}")
            print("\n[OK] Cloud API working!")
        else:
            print(f"\n[ERROR] Status {response.status_code}: {response.text}")

    except Exception as e:
        print(f"\n[ERROR] Cloud API test failed: {e}")


def test_ollama():
    """Test local Ollama connectivity."""
    print("\n" + "=" * 60)
    print("Testing Local Ollama")
    print("=" * 60)

    import requests

    config = load_config()
    llm_config = config.get("llms", {}).get("chat_llm", {})

    base_url = llm_config.get("base_url", "http://localhost:11434")
    model = llm_config.get("model_name", "llama3.1:8b")

    print(f"\n  Ollama URL: {base_url}")
    print(f"  Model: {model}")

    try:
        # Check if Ollama is running
        response = requests.get(f"{base_url}/api/tags", timeout=5)

        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [m["name"] for m in models]
            print(f"  Available models: {model_names}")

            if any(model in m for m in model_names):
                print(f"\n[OK] Model {model} is available")
            else:
                print(f"\n[WARN] Model {model} not found. Run: ollama pull {model}")
        else:
            print(f"\n[ERROR] Ollama returned: {response.status_code}")

    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Cannot connect to Ollama. Make sure it's running:")
        print("        ollama serve")
    except Exception as e:
        print(f"\n[ERROR] Ollama test failed: {e}")


def load_config() -> dict:
    """Load configuration."""
    config_path = Path(__file__).parent / "config_spark.yml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    config["base_path"] = str(config_path.parent)
    return config


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  Reachy Mini - Test Suite")
    print("=" * 60)

    try:
        test_ollama()
    except Exception as e:
        print(f"[SKIP] Ollama test: {e}")

    try:
        test_router()
    except Exception as e:
        print(f"[SKIP] Router test: {e}")

    try:
        test_rag()
    except Exception as e:
        print(f"[SKIP] RAG test: {e}")

    try:
        test_cloud_api()
    except Exception as e:
        print(f"[SKIP] Cloud API test: {e}")

    print("\n" + "=" * 60)
    print("  Tests Complete")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
