"""
Router Agent for Reachy Mini

Handles query routing to appropriate handlers based on classification:
- chit_chat: Simple greetings and small talk (Local Llama 8B)
- complex_reasoning: Complex analysis, coding, math (Claude Sonnet via cloud)
- rag_query: Personal knowledge and memory queries (RAG + Local)
- image_understanding: Vision-based queries (Local LLaVA)
- other: Web search, Wikipedia, tool use (Local Agent)
"""

import re

try:
    from openai import OpenAI

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not installed. Run: pip install openai")

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

from .rag_search import RAGSearchFunction
from .router import Router
from .tools import (
    RealWorldTools,
    web_search,
    get_news,
    get_stock,
    get_crypto,
    wikipedia,
)


class RouterAgent:
    """
    Main agent that routes queries to specialized handlers.

    Architecture:
    1. Router (Local Llama 8B) classifies the query into 5 categories
    2. Based on classification, query is sent to appropriate handler
    3. Handler uses the designated LLM and tools to generate response
    """

    def __init__(self, config: dict):
        """
        Initialize the router agent.

        Args:
            config: Configuration dictionary from config_spark.yml
        """
        self.config = config
        self.llms_config = config.get("llms", {})
        self.router_config = config.get("router", {})

        # Initialize router
        self.router = Router(config)

        # Initialize RAG
        self.rag = RAGSearchFunction(config)

        # Initialize real-world tools
        self.tools = RealWorldTools(config)

        # Sync location from RAG to tools (if previously stored)
        self._sync_location_from_rag()

        # Initialize conversation history
        self.history = []
        self.max_history = (
            config.get("agent", {}).get("memory", {}).get("max_history", 20)
        )

        # Handler mapping
        self.handlers = {
            "chit_chat": self._handle_chit_chat,
            "complex_reasoning": self._handle_complex_reasoning,
            "rag_query": self._handle_rag_query,
            "image_understanding": self._handle_image_understanding,
            "other": self._handle_other,
        }

    def process(self, query: str, image: bytes = None, context: dict = None) -> dict:
        """
        Process a user query through the routing pipeline.

        Args:
            query: User's text query
            image: Optional image data for vision queries
            context: Additional context (conversation history, etc.)

        Returns:
            Response dictionary with 'response', 'route', 'model' keys
        """
        # Classify the query
        route = self.router.classify(query, image_present=image is not None)

        # Get the appropriate handler
        handler = self.handlers.get(route, self._handle_other)

        # Execute handler
        result = handler(query, image=image, context=context)

        # Add to history
        self._add_to_history(query, result.get("response", ""), route)

        return {
            "response": result.get("response", "I'm not sure how to respond."),
            "route": route,
            "model": result.get("model", "unknown"),
            "metadata": result.get("metadata", {}),
        }

    def _sync_location_from_rag(self):
        """Sync stored location from RAG to real-world tools."""
        # Check for stored location
        location = self.rag.get_user_preference("location")
        if location:
            self.tools.set_user_location(location)

        # Also check for city
        city = self.rag.get_user_preference("city")
        if city:
            self.tools.set_user_location(city)

        # Also check for state
        state = self.rag.get_user_preference("state")
        if state:
            self.tools.set_user_location(state)

    def _handle_chit_chat(self, query: str, **kwargs) -> dict:
        """
        Handle casual conversation with local Llama 8B.

        Fast, friendly responses for greetings and small talk.
        """
        llm_config = self.llms_config.get("chat_llm", {})

        system_prompt = """You are Reachy, a friendly robot assistant.
Keep responses short, warm, and conversational.
You enjoy chatting and helping people."""

        response = self._call_ollama(
            prompt=query, system=system_prompt, config=llm_config
        )

        return {
            "response": response,
            "model": llm_config.get("model_name", "llama3.1:8b"),
        }

    def _handle_complex_reasoning(self, query: str, **kwargs) -> dict:
        """
        Handle complex queries with Claude Sonnet via cloud API.

        Used for: coding, math, logic, detailed explanations, analysis.
        """
        llm_config = self.llms_config.get("reasoning_llm", {})

        system_prompt = """You are Reachy, an intelligent assistant with advanced reasoning capabilities.
Provide thorough, accurate, and well-structured responses.
For coding questions, include working code examples.
For math problems, show your work step by step.
For analysis tasks, consider multiple perspectives."""

        response = self._call_openai_compatible(
            prompt=query, system=system_prompt, config=llm_config
        )

        return {
            "response": response,
            "model": llm_config.get("model_name", "claude-sonnet-4-5-20250929"),
            "metadata": {"source": "cloud"},
        }

    def _handle_rag_query(self, query: str, **kwargs) -> dict:
        """
        Handle personal knowledge queries with RAG + Local LLM.

        Process:
        1. Check if this is a "remember" request (store new info)
        2. Otherwise, search knowledge base for relevant context
        3. Generate response using context-augmented prompt
        """
        llm_config = self.llms_config.get("rag_llm", {})

        # Check for "remember" pattern
        remember_patterns = [
            r"remember (?:that )?(?:my )?(.+)",
            r"my (\w+) is (.+)",
            r"i(?:'m| am) (.+)",
            r"call me (.+)",
        ]

        for pattern in remember_patterns:
            match = re.search(pattern, query.lower())
            if match:
                return self._handle_remember(query, match)

        # Search knowledge base
        search_results = self.rag.search(query)

        # Build context from results
        context_parts = []
        for result in search_results:
            if "content" in result:
                context_parts.append(result["content"])

        context_str = (
            "\n".join(context_parts)
            if context_parts
            else "No relevant information found."
        )

        # Generate response with context
        system_prompt = f"""You are Reachy, a personal assistant with access to stored knowledge.

RELEVANT KNOWLEDGE:
{context_str}

Use this knowledge to answer the user's question. If the knowledge doesn't contain the answer,
say you don't have that information stored yet."""

        response = self._call_ollama(
            prompt=query, system=system_prompt, config=llm_config
        )

        return {
            "response": response,
            "model": llm_config.get("model_name", "llama3.1:8b"),
            "metadata": {"rag_results": len(search_results)},
        }

    def _handle_remember(self, query: str, match: re.Match) -> dict:
        """Handle requests to remember information."""
        # Extract what to remember
        groups = match.groups()

        # Detect the type of preference
        query_lower = query.lower()

        if "name" in query_lower or "call me" in query_lower:
            # Extract name
            name_match = re.search(r"(?:name is|call me) (\w+)", query_lower)
            if name_match:
                name = name_match.group(1).title()
                self.rag.store_preference("name", name)
                return {
                    "response": f"I'll remember that your name is {name}!",
                    "model": "local",
                    "metadata": {"stored": "name"},
                }

        # Check for location (city, state, or "I live in")
        elif any(
            word in query_lower
            for word in ["live in", "from", "located in", "location is"]
        ):
            # Extract location
            loc_match = re.search(
                r"(?:live in|from|located in|location is)\s+(.+?)(?:\.|$|,)",
                query_lower,
            )
            if loc_match:
                location = loc_match.group(1).strip().title()
                self.rag.store_preference("location", location)

                # Sync with real-world tools for timezone
                tz_result = self.tools.set_user_location(location)
                timezone = tz_result.get("timezone", "unknown")
                current_time = tz_result.get("current_time", "")

                return {
                    "response": f"Got it! I'll remember you're in {location}. That's in the {timezone} timezone. The current time there is {current_time}.",
                    "model": "local",
                    "metadata": {"stored": "location", "timezone": timezone},
                }

        elif "favorite" in query_lower:
            # Extract favorite thing
            fav_match = re.search(r"favorite (\w+) is (\w+)", query_lower)
            if fav_match:
                category, value = fav_match.groups()
                self.rag.store_preference(f"favorite_{category}", value)
                return {
                    "response": f"Got it! I'll remember that your favorite {category} is {value}.",
                    "model": "local",
                    "metadata": {"stored": f"favorite_{category}"},
                }

        # Generic remember
        to_remember = " ".join(groups)
        self.rag.store(f"User mentioned: {to_remember}", doc_type="memory")

        return {
            "response": f"I'll remember that: {to_remember}",
            "model": "local",
            "metadata": {"stored": "memory"},
        }

    def _handle_image_understanding(
        self, query: str, image: bytes = None, **kwargs
    ) -> dict:
        """
        Handle vision queries with local LLaVA model.

        Processes images and answers questions about visual content.
        Can also validate clock times against user's timezone.
        """
        llm_config = self.llms_config.get("vision_llm", {})
        query_lower = query.lower()

        if not image:
            return {
                "response": "I don't have access to a camera image right now. Please make sure the camera is enabled.",
                "model": llm_config.get("model_name", "llava:13b"),
            }

        # Check if asking about clock/time in image
        is_clock_query = any(
            word in query_lower
            for word in ["clock", "time", "watch", "correct time", "right time"]
        )

        if is_clock_query:
            # First, use LLaVA to read the clock
            clock_prompt = """Look at this image and find any clock or time display.
Report the time shown in the format HH:MM AM/PM.
If you can't see a clock, say 'no clock visible'."""

            clock_reading = self._call_ollama_vision(
                prompt=clock_prompt,
                image=image,
                system="You are a vision assistant. Read clocks accurately.",
                config=llm_config,
            )

            # Extract time from response
            import re

            time_match = re.search(r"(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?)", clock_reading)

            if time_match:
                observed_time = time_match.group(1)

                # Validate against expected time
                validation = self.tools.validate_clock_time(observed_time)

                if validation["status"] == "correct":
                    response = f"I can see the clock showing {observed_time}. {validation['message']}"
                elif validation["status"] == "close":
                    response = f"I see {observed_time} on the clock. {validation['message']} The actual time is {validation['expected']}."
                elif validation["status"] == "different_timezone":
                    response = f"I see {observed_time} on the clock. {validation['message']} For your location, it should be {validation['expected']}."
                else:
                    response = f"I can see a clock showing {observed_time}."

                return {
                    "response": response,
                    "model": llm_config.get("model_name", "llava:13b"),
                    "metadata": {"vision": True, "clock_validation": validation},
                }
            else:
                return {
                    "response": f"I looked at the image: {clock_reading}",
                    "model": llm_config.get("model_name", "llava:13b"),
                    "metadata": {"vision": True},
                }

        # Standard vision query
        system_prompt = """You are Reachy, a robot with vision capabilities.
Describe what you see accurately and helpfully.
If asked about specific objects or people, focus on those."""

        response = self._call_ollama_vision(
            prompt=query, image=image, system=system_prompt, config=llm_config
        )

        return {
            "response": response,
            "model": llm_config.get("model_name", "llava:13b"),
            "metadata": {"vision": True},
        }

    def _handle_other(self, query: str, **kwargs) -> dict:
        """
        Handle queries requiring tools (web search, Wikipedia, etc.).

        Uses real-world tools for time, weather, etc.
        """
        llm_config = self.llms_config.get("chat_llm", {})
        query_lower = query.lower()

        # Check for TIME queries - use real tools
        if any(
            word in query_lower for word in ["what time", "current time", "time is it"]
        ):
            time_info = self.tools.get_current_time()

            if self.tools.user_location:
                response = f"It's currently {time_info['time']} ({time_info['day']}) in {self.tools.user_location}."
            else:
                response = f"It's currently {time_info['time']} ({time_info['day']}). If you tell me where you live, I can give you the time in your timezone."

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "time", "data": time_info},
            }

        # Check for DATE queries
        if any(
            word in query_lower for word in ["what date", "today's date", "what day"]
        ):
            date_info = self.tools.get_current_date()
            response = f"Today is {date_info['day']}, {date_info['date']}."

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "date", "data": date_info},
            }

        # Check for WEATHER queries
        if "weather" in query_lower:
            # Try to extract location from query or use stored location
            location = None

            # Check for "weather in [location]"
            loc_match = re.search(r"weather (?:in|for|at) (.+?)(?:\?|$)", query_lower)
            if loc_match:
                location = loc_match.group(1).strip()

            weather_info = self.tools.get_weather(location)

            if "error" in weather_info:
                if not self.tools.user_location:
                    response = "I don't know your location yet. Tell me where you live, and I can get the weather for you!"
                else:
                    response = (
                        f"Sorry, I couldn't get the weather: {weather_info['error']}"
                    )
            else:
                response = (
                    f"Weather in {weather_info['location']}:\n"
                    f"Temperature: {weather_info['temperature']}\n"
                    f"Conditions: {weather_info['conditions']}\n"
                    f"Humidity: {weather_info['humidity']}\n"
                    f"Wind: {weather_info['wind_speed']}"
                )

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "weather", "data": weather_info},
            }

        # Check for STOCK queries
        if any(word in query_lower for word in ["stock", "share price", "stock price"]):
            # Extract ticker symbol
            ticker_match = re.search(r"\b([A-Z]{1,5})\b", query.upper())
            common_names = {
                "apple": "AAPL",
                "google": "GOOGL",
                "amazon": "AMZN",
                "microsoft": "MSFT",
                "tesla": "TSLA",
                "nvidia": "NVDA",
                "meta": "META",
                "facebook": "META",
                "netflix": "NFLX",
            }

            symbol = None
            for name, ticker in common_names.items():
                if name in query_lower:
                    symbol = ticker
                    break

            if not symbol and ticker_match:
                symbol = ticker_match.group(1)

            if symbol:
                stock_info = get_stock(symbol)
                if "error" not in stock_info:
                    change = float(stock_info["price"]) - float(
                        stock_info["previous_close"]
                    )
                    change_pct = (change / float(stock_info["previous_close"])) * 100
                    direction = "up" if change > 0 else "down"
                    response = (
                        f"{stock_info['symbol']} is currently ${stock_info['price']:.2f} "
                        f"({direction} {abs(change_pct):.2f}% from yesterday's close of ${stock_info['previous_close']:.2f}). "
                        f"Market is {stock_info['market_state'].lower()}."
                    )
                else:
                    response = stock_info["error"]
            else:
                response = "Which stock would you like me to look up? Give me the ticker symbol (like AAPL for Apple)."

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "stock"},
            }

        # Check for CRYPTO queries
        if any(
            word in query_lower
            for word in [
                "bitcoin",
                "crypto",
                "ethereum",
                "btc",
                "eth",
                "cryptocurrency",
            ]
        ):
            coin = "bitcoin"
            if "ethereum" in query_lower or "eth" in query_lower:
                coin = "ethereum"

            crypto_info = get_crypto(coin)
            if "error" not in crypto_info:
                response = f"{crypto_info['coin']} is currently {crypto_info['price_usd']} (24h change: {crypto_info['change_24h']})."
            else:
                response = crypto_info["error"]

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "crypto"},
            }

        # Check for NEWS queries
        if any(
            word in query_lower
            for word in ["news", "headlines", "what's happening", "current events"]
        ):
            topic = None
            # Extract topic after "news about"
            topic_match = re.search(r"news (?:about|on|for) (.+?)(?:\?|$)", query_lower)
            if topic_match:
                topic = topic_match.group(1).strip()

            news_results = get_news(topic)

            if news_results and "error" not in news_results[0]:
                headlines = "\n".join([f"• {n['title']}" for n in news_results[:5]])
                topic_str = f" about {topic}" if topic else ""
                response = f"Here are the latest headlines{topic_str}:\n\n{headlines}"
            else:
                response = "I couldn't fetch the latest news right now."

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "news", "count": len(news_results)},
            }

        # Check for WIKIPEDIA queries
        if any(
            word in query_lower
            for word in ["wikipedia", "wiki", "what is", "who is", "tell me about"]
        ):
            # Extract topic
            topic_patterns = [
                r"wikipedia (?:for |about )?(.+?)(?:\?|$)",
                r"wiki (?:for |about )?(.+?)(?:\?|$)",
                r"what is (?:a |an |the )?(.+?)(?:\?|$)",
                r"who is (.+?)(?:\?|$)",
                r"tell me about (.+?)(?:\?|$)",
            ]

            topic = None
            for pattern in topic_patterns:
                match = re.search(pattern, query_lower)
                if match:
                    topic = match.group(1).strip()
                    break

            if topic:
                wiki_info = wikipedia(topic)
                if "error" not in wiki_info:
                    response = f"**{wiki_info['title']}**\n\n{wiki_info['summary']}"
                else:
                    # Fall back to web search
                    search_results = web_search(topic)
                    if search_results and "error" not in search_results[0]:
                        response = "I couldn't find a Wikipedia article, but here's what I found:\n\n"
                        for r in search_results[:3]:
                            response += f"• {r['title']}: {r['snippet']}\n"
                    else:
                        response = f"I couldn't find information about '{topic}'."
            else:
                response = "What would you like me to look up?"

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "wikipedia"},
            }

        # Check for general SEARCH queries
        if any(word in query_lower for word in ["search", "look up", "find", "google"]):
            # Extract search query
            search_match = re.search(
                r"(?:search|look up|find|google) (?:for )?(.+?)(?:\?|$)", query_lower
            )

            if search_match:
                search_query = search_match.group(1).strip()
                search_results = web_search(search_query)

                if search_results and "error" not in search_results[0]:
                    response = f"Here's what I found for '{search_query}':\n\n"
                    for r in search_results[:5]:
                        response += f"• **{r['title']}**\n  {r['snippet']}\n\n"
                else:
                    response = f"I couldn't find results for '{search_query}'."
            else:
                response = "What would you like me to search for?"

            return {
                "response": response,
                "model": "tools",
                "metadata": {"tool": "search"},
            }

        # Default handling with LLM
        system_prompt = """You are Reachy, a helpful robot assistant.
Answer the user's question to the best of your ability.
If you don't know something, say so honestly."""

        response = self._call_ollama(
            prompt=query, system=system_prompt, config=llm_config
        )

        return {
            "response": response,
            "model": llm_config.get("model_name", "llama3.1:8b"),
        }

    def _call_ollama(self, prompt: str, system: str, config: dict) -> str:
        """Call local Ollama model."""
        if not REQUESTS_AVAILABLE:
            return "Error: requests library not available"

        base_url = config.get("base_url", "http://localhost:11434")
        model = config.get("model_name", "llama3.1:8b")
        temperature = config.get("temperature", 0.7)

        try:
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": config.get("max_tokens", 1024),
                    },
                },
                timeout=60,
            )

            if response.status_code == 200:
                return (
                    response.json()
                    .get("message", {})
                    .get("content", "No response generated")
                )
            else:
                return f"Error calling Ollama: {response.status_code}"

        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to Ollama. Make sure it's running on localhost:11434"
        except Exception as e:
            return f"Error: {str(e)}"

    def _call_ollama_vision(
        self, prompt: str, image: bytes, system: str, config: dict
    ) -> str:
        """Call local Ollama vision model (LLaVA)."""
        import base64

        if not REQUESTS_AVAILABLE:
            return "Error: requests library not available"

        base_url = config.get("base_url", "http://localhost:11434")
        model = config.get("model_name", "llava:13b")

        # Encode image to base64
        image_b64 = base64.b64encode(image).decode("utf-8")

        try:
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt, "images": [image_b64]},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": config.get("temperature", 0.5),
                        "num_predict": config.get("max_tokens", 2048),
                    },
                },
                timeout=120,
            )

            if response.status_code == 200:
                return (
                    response.json()
                    .get("message", {})
                    .get("content", "No response generated")
                )
            else:
                return f"Error calling LLaVA: {response.status_code}"

        except Exception as e:
            return f"Error: {str(e)}"

    def _call_openai_compatible(self, prompt: str, system: str, config: dict) -> str:
        """Call OpenAI-compatible API (Claude Sonnet via gateway)."""
        if not OPENAI_AVAILABLE:
            return "Error: openai library not available. Run: pip install openai"

        try:
            client = OpenAI(
                base_url=config.get("base_url", "https://api.anthropic.com/v1"),
                api_key=config.get("api_key", ""),
            )

            response = client.chat.completions.create(
                model=config.get("model_name", "claude-sonnet-4-5-20250929"),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=config.get("temperature", 0.3),
                max_tokens=config.get("max_tokens", 4096),
            )

            return response.choices[0].message.content

        except Exception as e:
            # Fallback to local model if cloud fails
            print(f"Cloud API error: {e}, falling back to local model")
            fallback_config = self.llms_config.get("chat_llm", {})
            return self._call_ollama(prompt, system, fallback_config)

    def _add_to_history(self, query: str, response: str, route: str):
        """Add interaction to conversation history."""
        self.history.append({"query": query, "response": response, "route": route})

        # Trim history if needed
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

    def get_history(self) -> list[dict]:
        """Get conversation history."""
        return self.history

    def clear_history(self):
        """Clear conversation history."""
        self.history = []


# Factory function
def create_router_agent(config: dict) -> RouterAgent:
    """Create a router agent from config."""
    return RouterAgent(config)
