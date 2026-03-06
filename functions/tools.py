"""
Real-World Data Tools for Reachy Mini

Provides actual real-time data:
- Current time/date (timezone aware)
- Weather (via free API)
- Web search capabilities
"""

from datetime import datetime
from zoneinfo import ZoneInfo

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


# US State to Timezone mapping
US_STATE_TIMEZONES = {
    # Texas has two timezones
    "texas": "America/Chicago",  # Most of Texas (Central)
    "tx": "America/Chicago",
    "el paso": "America/Denver",  # El Paso area (Mountain)
    # Other states for reference
    "california": "America/Los_Angeles",
    "ca": "America/Los_Angeles",
    "new york": "America/New_York",
    "ny": "America/New_York",
    "florida": "America/New_York",
    "fl": "America/New_York",
    "illinois": "America/Chicago",
    "il": "America/Chicago",
    "arizona": "America/Phoenix",  # No DST
    "az": "America/Phoenix",
    "colorado": "America/Denver",
    "co": "America/Denver",
    "washington": "America/Los_Angeles",
    "wa": "America/Los_Angeles",
    "oregon": "America/Los_Angeles",
    "or": "America/Los_Angeles",
    "nevada": "America/Los_Angeles",
    "nv": "America/Los_Angeles",
    "utah": "America/Denver",
    "ut": "America/Denver",
    "hawaii": "Pacific/Honolulu",
    "hi": "Pacific/Honolulu",
    "alaska": "America/Anchorage",
    "ak": "America/Anchorage",
}

# City to timezone (for more precision)
CITY_TIMEZONES = {
    # Texas cities
    "houston": "America/Chicago",
    "dallas": "America/Chicago",
    "austin": "America/Chicago",
    "san antonio": "America/Chicago",
    "fort worth": "America/Chicago",
    "el paso": "America/Denver",  # Mountain time
    # Other major cities
    "los angeles": "America/Los_Angeles",
    "new york": "America/New_York",
    "chicago": "America/Chicago",
    "phoenix": "America/Phoenix",
    "denver": "America/Denver",
    "seattle": "America/Los_Angeles",
    "miami": "America/New_York",
    "atlanta": "America/New_York",
    "boston": "America/New_York",
    "las vegas": "America/Los_Angeles",
}


class RealWorldTools:
    """Tools for accessing real-world data."""

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.user_timezone = None
        self.user_location = None

    def set_user_location(self, location: str) -> dict:
        """
        Set user's location for timezone-aware responses.

        Args:
            location: City, state, or timezone string

        Returns:
            Confirmation with detected timezone
        """
        location_lower = location.lower().strip()

        # Try to find timezone
        timezone = None

        # Check city first (more specific)
        for city, tz in CITY_TIMEZONES.items():
            if city in location_lower:
                timezone = tz
                self.user_location = city.title()
                break

        # Check state if no city match
        if not timezone:
            for state, tz in US_STATE_TIMEZONES.items():
                if state in location_lower:
                    timezone = tz
                    self.user_location = (
                        state.title() if len(state) > 2 else state.upper()
                    )
                    break

        # Try direct timezone string
        if not timezone:
            try:
                ZoneInfo(location)
                timezone = location
                self.user_location = location
            except Exception:
                pass

        if timezone:
            self.user_timezone = timezone
            return {
                "status": "success",
                "location": self.user_location,
                "timezone": timezone,
                "current_time": self.get_current_time()["formatted"],
            }
        else:
            return {
                "status": "unknown",
                "message": f"Could not determine timezone for '{location}'. Using system default.",
                "location": location,
            }

    def get_current_time(self, timezone: str = None) -> dict:
        """
        Get current time, optionally in a specific timezone.

        Args:
            timezone: Optional timezone string (e.g., 'America/Chicago')

        Returns:
            Current time information
        """
        tz_str = timezone or self.user_timezone

        if tz_str:
            try:
                tz = ZoneInfo(tz_str)
                now = datetime.now(tz)
            except Exception:
                now = datetime.now()
                tz_str = "local"
        else:
            now = datetime.now()
            tz_str = "local"

        return {
            "time": now.strftime("%I:%M %p"),
            "time_24h": now.strftime("%H:%M"),
            "date": now.strftime("%B %d, %Y"),
            "day": now.strftime("%A"),
            "timezone": tz_str,
            "formatted": f"{now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')}",
            "iso": now.isoformat(),
        }

    def get_current_date(self) -> dict:
        """Get current date information."""
        time_info = self.get_current_time()
        return {
            "date": time_info["date"],
            "day": time_info["day"],
            "timezone": time_info["timezone"],
        }

    def validate_clock_time(self, observed_time: str, location: str = None) -> dict:
        """
        Validate if an observed clock time matches the expected time for a location.

        Args:
            observed_time: Time seen on clock (e.g., "3:45 PM", "15:45")
            location: Optional location to check against

        Returns:
            Validation result
        """
        import re

        # Parse observed time
        time_pattern = r"(\d{1,2}):(\d{2})\s*(am|pm|AM|PM)?"
        match = re.search(time_pattern, observed_time)

        if not match:
            return {"status": "error", "message": "Could not parse the observed time"}

        hour = int(match.group(1))
        minute = int(match.group(2))
        period = match.group(3)

        # Convert to 24-hour if needed
        if period and period.lower() == "pm" and hour < 12:
            hour += 12
        elif period and period.lower() == "am" and hour == 12:
            hour = 0

        # Get expected time for location
        if location:
            self.set_user_location(location)

        current = self.get_current_time()
        current_hour = int(
            datetime.now(
                ZoneInfo(self.user_timezone) if self.user_timezone else None
            ).strftime("%H")
        )
        current_minute = int(
            datetime.now(
                ZoneInfo(self.user_timezone) if self.user_timezone else None
            ).strftime("%M")
        )

        # Calculate difference
        diff_minutes = abs((hour * 60 + minute) - (current_hour * 60 + current_minute))

        if diff_minutes <= 5:
            return {
                "status": "correct",
                "message": f"The clock shows the correct time for {self.user_location or 'your location'}",
                "observed": observed_time,
                "expected": current["time"],
                "timezone": current["timezone"],
            }
        elif diff_minutes <= 60:
            return {
                "status": "close",
                "message": f"The clock is about {diff_minutes} minutes off from the current time",
                "observed": observed_time,
                "expected": current["time"],
                "difference_minutes": diff_minutes,
            }
        else:
            # Check if it might be a different timezone
            hours_off = diff_minutes // 60
            return {
                "status": "different_timezone",
                "message": f"The clock appears to be {hours_off} hour(s) off. It might be set to a different timezone.",
                "observed": observed_time,
                "expected": current["time"],
                "hours_difference": hours_off,
            }

    def get_weather(self, location: str = None) -> dict:
        """
        Get current weather for a location.
        Uses Open-Meteo API (free, no key required).

        Args:
            location: City or location name

        Returns:
            Weather information
        """
        if not REQUESTS_AVAILABLE:
            return {"error": "requests library not available"}

        location = location or self.user_location
        if not location:
            return {"error": "No location specified. Tell me where you live first."}

        try:
            # Clean location - remove state abbreviations and extra words
            import re

            clean_location = re.sub(
                r",?\s*(TX|Texas|CA|California|NY|New York).*",
                "",
                location,
                flags=re.IGNORECASE,
            )
            clean_location = clean_location.strip() or location

            # Get coordinates from location name (using Open-Meteo geocoding)
            geo_url = "https://geocoding-api.open-meteo.com/v1/search"
            geo_response = requests.get(
                geo_url,
                params={
                    "name": clean_location,
                    "count": 1,
                    "language": "en",
                    "format": "json",
                },
                timeout=10,
            )

            if geo_response.status_code != 200:
                return {"error": "Could not find location"}

            geo_data = geo_response.json()
            if not geo_data.get("results"):
                # Try with original location
                geo_response = requests.get(
                    geo_url,
                    params={"name": location.split(",")[0].strip(), "count": 1},
                    timeout=10,
                )
                geo_data = geo_response.json()
                if not geo_data.get("results"):
                    return {"error": f"Could not find location: {location}"}

            result = geo_data["results"][0]
            lat, lon = result["latitude"], result["longitude"]
            location_name = f"{result.get('name', location)}"
            if result.get("admin1"):
                location_name += f", {result['admin1']}"

            # Get weather
            weather_url = "https://api.open-meteo.com/v1/forecast"
            weather_response = requests.get(
                weather_url,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                },
                timeout=10,
            )

            if weather_response.status_code != 200:
                return {"error": "Could not fetch weather data"}

            weather_data = weather_response.json()
            current = weather_data.get("current", {})

            # Weather code descriptions
            weather_codes = {
                0: "Clear sky",
                1: "Mainly clear",
                2: "Partly cloudy",
                3: "Overcast",
                45: "Foggy",
                48: "Depositing rime fog",
                51: "Light drizzle",
                53: "Moderate drizzle",
                55: "Dense drizzle",
                61: "Slight rain",
                63: "Moderate rain",
                65: "Heavy rain",
                71: "Slight snow",
                73: "Moderate snow",
                75: "Heavy snow",
                80: "Slight rain showers",
                81: "Moderate rain showers",
                82: "Violent rain showers",
                95: "Thunderstorm",
            }

            code = current.get("weather_code", 0)
            temp = current.get("temperature_2m", "N/A")

            return {
                "location": location_name,
                "temperature": f"{temp}°F",
                "temperature_value": temp,
                "humidity": f"{current.get('relative_humidity_2m', 'N/A')}%",
                "conditions": weather_codes.get(code, "Unknown"),
                "wind_speed": f"{current.get('wind_speed_10m', 'N/A')} mph",
            }

        except Exception as e:
            return {"error": f"Weather lookup failed: {str(e)}"}


# Singleton instance
_tools_instance = None


def get_tools(config: dict = None) -> RealWorldTools:
    """Get or create tools instance."""
    global _tools_instance
    if _tools_instance is None:
        _tools_instance = RealWorldTools(config)
    return _tools_instance


# Convenience functions
def get_current_time(timezone: str = None) -> dict:
    """Get current time."""
    return get_tools().get_current_time(timezone)


def get_current_date() -> dict:
    """Get current date."""
    return get_tools().get_current_date()


def set_location(location: str) -> dict:
    """Set user location for timezone."""
    return get_tools().set_user_location(location)


def get_weather(location: str = None) -> dict:
    """Get weather for location."""
    return get_tools().get_weather(location)


def validate_clock(observed_time: str, location: str = None) -> dict:
    """Validate observed clock time against expected."""
    return get_tools().validate_clock_time(observed_time, location)


class LiveDataTools:
    """
    Tools for fetching LIVE real-time data from the internet.

    Provides:
    - Web search (DuckDuckGo - no API key needed)
    - News headlines
    - Stock prices
    - Sports scores
    - General factual lookups
    """

    def __init__(self):
        self.cache = {}
        self.cache_ttl = 300  # 5 minute cache

    def web_search(self, query: str, num_results: int = 5) -> list[dict]:
        """
        Search the web using DuckDuckGo (no API key required).

        Args:
            query: Search query
            num_results: Number of results to return

        Returns:
            List of search results with title, link, snippet
        """
        if not REQUESTS_AVAILABLE:
            return [{"error": "requests library not available"}]

        try:
            # DuckDuckGo HTML search (no API key needed)
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }

            response = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers=headers,
                timeout=10,
            )

            if response.status_code != 200:
                return [{"error": f"Search failed: {response.status_code}"}]

            # Parse results (basic HTML parsing)
            results = []
            import re

            # Find result blocks
            result_pattern = (
                r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>([^<]+)</a>'
            )
            snippet_pattern = r'<a class="result__snippet"[^>]*>([^<]+)</a>'

            links = re.findall(result_pattern, response.text)
            snippets = re.findall(snippet_pattern, response.text)

            for i, (url, title) in enumerate(links[:num_results]):
                result = {
                    "title": title.strip(),
                    "url": url,
                    "snippet": snippets[i].strip() if i < len(snippets) else "",
                }
                results.append(result)

            return results if results else [{"message": "No results found"}]

        except Exception as e:
            return [{"error": f"Search failed: {str(e)}"}]

    def get_news(self, topic: str = None, country: str = "us") -> list[dict]:
        """
        Get current news headlines.

        Uses NewsData.io free tier or RSS feeds.

        Args:
            topic: Optional topic filter
            country: Country code for local news

        Returns:
            List of news articles
        """
        if not REQUESTS_AVAILABLE:
            return [{"error": "requests library not available"}]

        try:
            # Use Google News RSS (free, no key)
            rss_url = "https://news.google.com/rss"
            if topic:
                rss_url = f"https://news.google.com/rss/search?q={topic}"

            response = requests.get(rss_url, timeout=10)

            if response.status_code != 200:
                return [{"error": "Could not fetch news"}]

            # Parse RSS
            import re

            items = re.findall(
                r"<item>.*?<title>([^<]+)</title>.*?<link>([^<]+)</link>.*?<pubDate>([^<]+)</pubDate>.*?</item>",
                response.text,
                re.DOTALL,
            )

            results = []
            for title, link, pub_date in items[:10]:
                # Clean HTML entities
                title = title.replace("&amp;", "&").replace("&quot;", '"')
                results.append({"title": title, "url": link, "published": pub_date})

            return results if results else [{"message": "No news found"}]

        except Exception as e:
            return [{"error": f"News fetch failed: {str(e)}"}]

    def get_stock_price(self, symbol: str) -> dict:
        """
        Get current stock price.

        Uses Yahoo Finance (no API key).

        Args:
            symbol: Stock ticker symbol (e.g., AAPL, TSLA)

        Returns:
            Stock price information
        """
        if not REQUESTS_AVAILABLE:
            return {"error": "requests library not available"}

        try:
            symbol = symbol.upper().strip()

            # Use Yahoo Finance API endpoint
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            headers = {"User-Agent": "Mozilla/5.0"}

            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code != 200:
                return {"error": f"Could not fetch stock data for {symbol}"}

            data = response.json()
            result = data.get("chart", {}).get("result", [{}])[0]
            meta = result.get("meta", {})

            return {
                "symbol": symbol,
                "price": meta.get("regularMarketPrice", "N/A"),
                "previous_close": meta.get("previousClose", "N/A"),
                "currency": meta.get("currency", "USD"),
                "exchange": meta.get("exchangeName", ""),
                "market_state": meta.get("marketState", ""),
            }

        except Exception as e:
            return {"error": f"Stock lookup failed: {str(e)}"}

    def get_crypto_price(self, coin: str = "bitcoin") -> dict:
        """
        Get current cryptocurrency price.

        Uses CoinGecko API (free, no key).

        Args:
            coin: Cryptocurrency name (bitcoin, ethereum, etc.)

        Returns:
            Crypto price information
        """
        if not REQUESTS_AVAILABLE:
            return {"error": "requests library not available"}

        try:
            coin = coin.lower().strip()

            url = "https://api.coingecko.com/api/v3/simple/price"
            params = {
                "ids": coin,
                "vs_currencies": "usd",
                "include_24hr_change": "true",
            }

            response = requests.get(url, params=params, timeout=10)

            if response.status_code != 200:
                return {"error": f"Could not fetch crypto data for {coin}"}

            data = response.json()

            if coin not in data:
                return {"error": f"Unknown cryptocurrency: {coin}"}

            return {
                "coin": coin.title(),
                "price_usd": f"${data[coin]['usd']:,.2f}",
                "change_24h": f"{data[coin].get('usd_24h_change', 0):.2f}%",
            }

        except Exception as e:
            return {"error": f"Crypto lookup failed: {str(e)}"}

    def wikipedia_summary(self, topic: str) -> dict:
        """
        Get Wikipedia summary for a topic.

        Args:
            topic: Topic to look up

        Returns:
            Wikipedia summary
        """
        if not REQUESTS_AVAILABLE:
            return {"error": "requests library not available"}

        try:
            # Clean up topic
            topic_clean = topic.strip().replace(" ", "_")

            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic_clean}"
            headers = {
                "User-Agent": "ReachyAssistant/1.0",
                "Accept": "application/json",
            }

            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code == 404:
                # Try searching for it
                search_url = "https://en.wikipedia.org/w/api.php"
                search_response = requests.get(
                    search_url,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": topic,
                        "format": "json",
                        "srlimit": 1,
                    },
                    headers=headers,
                    timeout=10,
                )

                if search_response.status_code == 200:
                    search_data = search_response.json()
                    results = search_data.get("query", {}).get("search", [])
                    if results:
                        # Try with the found title
                        found_title = results[0]["title"].replace(" ", "_")
                        response = requests.get(
                            f"https://en.wikipedia.org/api/rest_v1/page/summary/{found_title}",
                            headers=headers,
                            timeout=10,
                        )

            if response.status_code == 404:
                return {"error": f"No Wikipedia article found for '{topic}'"}

            if response.status_code != 200:
                return {"error": f"Wikipedia lookup failed: {response.status_code}"}

            data = response.json()

            return {
                "title": data.get("title", topic),
                "summary": data.get("extract", "No summary available"),
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            }

        except Exception as e:
            return {"error": f"Wikipedia lookup failed: {str(e)}"}


# Singleton
_live_data = None


def get_live_data() -> LiveDataTools:
    """Get or create live data tools instance."""
    global _live_data
    if _live_data is None:
        _live_data = LiveDataTools()
    return _live_data


# Convenience functions
def web_search(query: str, num_results: int = 5) -> list[dict]:
    """Search the web."""
    return get_live_data().web_search(query, num_results)


def get_news(topic: str = None) -> list[dict]:
    """Get current news."""
    return get_live_data().get_news(topic)


def get_stock(symbol: str) -> dict:
    """Get stock price."""
    return get_live_data().get_stock_price(symbol)


def get_crypto(coin: str = "bitcoin") -> dict:
    """Get crypto price."""
    return get_live_data().get_crypto_price(coin)


def wikipedia(topic: str) -> dict:
    """Get Wikipedia summary."""
    return get_live_data().wikipedia_summary(topic)
