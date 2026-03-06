"""
Reachy Mini - Enhanced Personal Assistant

Main entry point for the Reachy personal assistant with:
- RAG (Retrieval Augmented Generation) for personal knowledge
- Smart routing to local/cloud models
- Vision understanding via LLaVA
"""

import yaml
from pathlib import Path

from functions import create_router_agent


def load_config(config_path: str = "config_spark.yml") -> dict:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    # Add base path for relative paths in config
    config["base_path"] = str(config_file.parent)

    return config


def main():
    """Main entry point."""
    print("=" * 60)
    print("  Reachy Mini - Enhanced Personal Assistant")
    print("  RAG + Cloud API Integration")
    print("=" * 60)
    print()

    # Load configuration
    try:
        config = load_config()
        print("[OK] Configuration loaded")
    except Exception as e:
        print(f"[ERROR] Failed to load config: {e}")
        return

    # Create router agent
    try:
        agent = create_router_agent(config)
        print("[OK] Router agent initialized")
    except Exception as e:
        print(f"[ERROR] Failed to create agent: {e}")
        return

    print()
    print("Routes available:")
    print("  - chit_chat      → Local Llama 8B (fast)")
    print("  - complex_reason → Claude Sonnet (cloud)")
    print("  - rag_query      → RAG + Local")
    print("  - image_under    → LLaVA 13B (local)")
    print("  - other          → Agent + Tools")
    print()
    print("Type 'quit' or 'exit' to stop.")
    print("-" * 60)
    print()

    # Interactive loop
    while True:
        try:
            query = input("You: ").strip()

            if not query:
                continue

            if query.lower() in ["quit", "exit", "bye", "goodbye"]:
                print("Reachy: Goodbye! It was nice chatting with you!")
                break

            # Process query
            result = agent.process(query)

            # Display response
            print(
                f"Reachy [{result['route']} → {result['model']}]: {result['response']}"
            )
            print()

        except KeyboardInterrupt:
            print("\nReachy: Goodbye!")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
            print()


if __name__ == "__main__":
    main()
