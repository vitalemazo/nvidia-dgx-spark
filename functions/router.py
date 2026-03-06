"""
Query Router for Reachy Mini

Classifies incoming queries into 5 routes using local Llama 3.1 8B:
1. chit_chat - Simple greetings and casual conversation
2. complex_reasoning - Coding, math, detailed analysis (→ Claude Sonnet)
3. rag_query - Personal knowledge and memory queries
4. image_understanding - Vision-based queries
5. other - Web search, Wikipedia, tool use
"""

import re
from typing import Optional

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class Router:
    """
    Query classifier that determines the best route for handling a query.

    Uses local Llama 8B for fast classification with keyword fallbacks.
    """

    # Route definitions
    ROUTES = [
        "chit_chat",
        "complex_reasoning",
        "rag_query",
        "image_understanding",
        "other",
    ]

    # Keyword patterns for fallback classification
    PATTERNS = {
        "chit_chat": [
            r"^(hi|hello|hey|greetings|good (morning|afternoon|evening|night)|howdy)\b",
            r"^how are you",
            r"^what'?s up",
            r"^(thanks|thank you|bye|goodbye|see you|later)\b",
            r"^(nice|good) to (meet|see|talk)",
        ],
        "complex_reasoning": [
            r"(write|create|generate|implement|code|program|develop)\s+(a |an |the )?(python|javascript|java|c\+\+|code|script|function|class|program)",
            r"(explain|describe|analyze|compare|contrast)\s+.*(in detail|thoroughly|step by step)",
            r"(solve|calculate|compute|what is)\s+\d+",
            r"(math|algorithm|logic|puzzle|problem)",
            r"(debug|fix|refactor|optimize)\s+(this|my|the)\s+(code|program|script)",
            r"how (do|does|would|can|could)\s+\w+\s+(implement|work|function)",
            r"(pros and cons|advantages|disadvantages|trade-?offs)",
            r"(creative writing|write me a (story|poem|essay))",
        ],
        "rag_query": [
            r"(remember|recall|don'?t forget)\s+(that |my |i )?",
            r"(what('?s| is)|do you (know|remember))\s+(my|about me)",
            r"(my|i) (told you|said|mentioned)",
            r"(what|when|where|who|how) did (i|we|you)",
            r"(favorite|preference|like|dislike)",
            r"personal\s+(info|information|data|detail)",
        ],
        "image_understanding": [
            r"(what|who|how many|describe|tell me about)\s+(do |can )?(you |i )?(see|look)",
            r"(look at|watch|observe|view)",
            r"(camera|video|image|picture|photo|screen)",
            r"(my|the|this)\s+(face|appearance|clothes|surroundings|environment)",
            r"(show|point|gesture|wave)",
            # "In the picture" patterns
            r"in the (picture|image|photo|video)",
            r"showing you",
            r"can you see",
            r"do you see",
            r"what do you see",
            r"what am i (showing|holding)",
            r"this (clock|time|watch)",
        ],
        "other": [
            r"(search|google|look up|find)\s+(for|on|about|the)",
            r"(wikipedia|wiki)\s+",
            r"(current|latest|today'?s|recent)\s+(news|events|price)",
            # Time queries
            r"what time",
            r"the time",
            r"current time",
            r"time is it",
            # Date queries
            r"what date",
            r"what day",
            r"today'?s date",
            # Weather/temperature queries
            r"weather",
            r"temperature",
            r"how hot",
            r"how cold",
            r"outside",
            r"forecast",
            # Stock/crypto
            r"stock",
            r"price of",
            r"bitcoin",
            r"crypto",
            # News
            r"news",
            r"headlines",
        ],
    }

    def __init__(self, config: dict):
        """
        Initialize the router.

        Args:
            config: Configuration dictionary containing LLM settings
        """
        self.config = config
        self.llm_config = config.get("llms", {}).get("router_llm", {})
        self.routes_config = config.get("router", {}).get("routes", [])

        # Build route descriptions for LLM prompt
        self.route_descriptions = self._build_route_descriptions()

    def _build_route_descriptions(self) -> str:
        """Build formatted route descriptions for the LLM prompt."""
        descriptions = []
        for route in self.routes_config:
            name = route.get("name", "")
            desc = route.get("description", "")
            descriptions.append(f"- {name}: {desc}")

        if not descriptions:
            # Default descriptions
            descriptions = [
                "- chit_chat: Simple greetings, small talk, casual conversation",
                "- complex_reasoning: Complex questions requiring deep analysis, coding, math, logic puzzles",
                "- rag_query: Questions about personal info, preferences, memories, stored documents",
                "- image_understanding: Questions about visual content, camera, what you see",
                "- other: Web search, Wikipedia, current events, tool use",
            ]

        return "\n".join(descriptions)

    def classify(self, query: str, image_present: bool = False) -> str:
        """
        Classify a query into one of the 5 routes.

        Args:
            query: The user's query text
            image_present: Whether an image is attached to the query

        Returns:
            Route name (one of ROUTES)
        """
        # Quick check: if image is present and query is about vision
        if image_present:
            vision_keywords = [
                "see",
                "look",
                "view",
                "show",
                "describe",
                "what is this",
            ]
            if any(kw in query.lower() for kw in vision_keywords):
                return "image_understanding"

        # Try keyword-based classification first (faster)
        keyword_route = self._classify_by_keywords(query)
        if keyword_route and self._high_confidence_match(query, keyword_route):
            return keyword_route

        # Use LLM for ambiguous cases
        llm_route = self._classify_by_llm(query)
        if llm_route in self.ROUTES:
            return llm_route

        # Fallback to keyword result or default
        return keyword_route or "other"

    def _classify_by_keywords(self, query: str) -> Optional[str]:
        """Classify query using keyword patterns."""
        query_lower = query.lower().strip()

        scores = {route: 0 for route in self.ROUTES}

        for route, patterns in self.PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    scores[route] += 1

        # Get route with highest score
        best_route = max(scores, key=scores.get)
        if scores[best_route] > 0:
            return best_route

        return None

    def _high_confidence_match(self, query: str, route: str) -> bool:
        """Check if keyword match is high confidence (skip LLM)."""
        query_lower = query.lower().strip()

        # Very short queries with greetings → chit_chat
        if route == "chit_chat" and len(query.split()) <= 5:
            return True

        # Explicit code keywords → complex_reasoning
        if route == "complex_reasoning":
            code_keywords = [
                "python",
                "javascript",
                "code",
                "function",
                "algorithm",
                "debug",
            ]
            if any(kw in query_lower for kw in code_keywords):
                return True

        # Explicit memory keywords → rag_query
        if route == "rag_query":
            memory_keywords = ["remember", "my name", "my favorite", "you know me"]
            if any(kw in query_lower for kw in memory_keywords):
                return True

        # Explicit vision keywords with image context → image_understanding
        if route == "image_understanding":
            vision_keywords = ["camera", "see", "looking at", "show me"]
            if any(kw in query_lower for kw in vision_keywords):
                return True

        return False

    def _classify_by_llm(self, query: str) -> str:
        """Use LLM for query classification."""
        if not REQUESTS_AVAILABLE:
            return "other"

        base_url = self.llm_config.get("base_url", "http://localhost:11434")
        model = self.llm_config.get("model_name", "llama3.1:8b")

        classification_prompt = f"""You are a query classifier. Classify the following user query into exactly one of these routes:

{self.route_descriptions}

User query: "{query}"

Respond with ONLY the route name (e.g., "chit_chat", "complex_reasoning", "rag_query", "image_understanding", or "other"). No explanation, just the route name."""

        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json={
                    "model": model,
                    "prompt": classification_prompt,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 20},
                },
                timeout=10,
            )

            if response.status_code == 200:
                result = response.json().get("response", "").strip().lower()
                # Extract route name from response
                return self._parse_route(result)

        except Exception as e:
            print(f"Router LLM error: {e}")

        return "other"

    def _parse_route(self, llm_response: str) -> str:
        """Parse route name from LLM response."""
        # Clean up response
        response = llm_response.strip().lower()

        # Direct match
        if response in self.ROUTES:
            return response

        # Try to find route name in response
        for route in self.ROUTES:
            if route in response:
                return route

        # Handle variations
        variations = {
            "chat": "chit_chat",
            "chitchat": "chit_chat",
            "greeting": "chit_chat",
            "complex": "complex_reasoning",
            "reasoning": "complex_reasoning",
            "code": "complex_reasoning",
            "coding": "complex_reasoning",
            "rag": "rag_query",
            "memory": "rag_query",
            "personal": "rag_query",
            "remember": "rag_query",
            "image": "image_understanding",
            "vision": "image_understanding",
            "see": "image_understanding",
            "camera": "image_understanding",
        }

        for keyword, route in variations.items():
            if keyword in response:
                return route

        return "other"

    def get_route_info(self, route: str) -> dict:
        """Get configuration for a specific route."""
        for route_config in self.routes_config:
            if route_config.get("name") == route:
                return route_config
        return {"name": route, "llm": "chat_llm"}


# Standalone function for direct use
def classify_query(query: str, config: dict = None) -> str:
    """Classify a query into a route."""
    router = Router(config or {})
    return router.classify(query)
