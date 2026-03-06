#!/usr/bin/env python3
"""
Quick test of live data tools - run this to verify real-time data works.
"""

import sys

sys.path.insert(0, "/Users/ghost/reachy-personal-assistant")

from functions.tools import (
    get_current_time,
    set_location,
    get_weather,
    web_search,
    get_news,
    get_stock,
    get_crypto,
    wikipedia,
)


def test_all():
    print("=" * 60)
    print("  LIVE DATA TOOLS TEST")
    print("=" * 60)

    # Test 1: Time
    print("\n[1] CURRENT TIME (default)")
    result = get_current_time()
    print(f"    {result}")

    # Test 2: Set location
    print("\n[2] SET LOCATION: Texas")
    result = set_location("Texas")
    print(f"    {result}")

    # Test 3: Time with timezone
    print("\n[3] CURRENT TIME (after setting Texas)")
    result = get_current_time()
    print(f"    {result}")

    # Test 4: Weather
    print("\n[4] WEATHER: Austin, TX")
    result = get_weather("Austin, Texas")
    print(f"    {result}")

    # Test 5: Stock
    print("\n[5] STOCK: NVDA")
    result = get_stock("NVDA")
    print(f"    {result}")

    # Test 6: Crypto
    print("\n[6] CRYPTO: Bitcoin")
    result = get_crypto("bitcoin")
    print(f"    {result}")

    # Test 7: News
    print("\n[7] NEWS: AI headlines")
    result = get_news("artificial intelligence")
    if result:
        for i, item in enumerate(result[:3], 1):
            if "title" in item:
                print(f"    {i}. {item['title'][:60]}...")
    else:
        print("    No news found")

    # Test 8: Wikipedia
    print("\n[8] WIKIPEDIA: NVIDIA")
    result = wikipedia("NVIDIA")
    if "summary" in result:
        print(f"    {result['summary'][:200]}...")
    else:
        print(f"    {result}")

    # Test 9: Web search
    print("\n[9] WEB SEARCH: DGX Spark specs")
    result = web_search("NVIDIA DGX Spark specifications")
    if result:
        for i, item in enumerate(result[:3], 1):
            if "title" in item:
                print(f"    {i}. {item['title']}")
    else:
        print("    No results")

    print("\n" + "=" * 60)
    print("  ALL TESTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_all()
