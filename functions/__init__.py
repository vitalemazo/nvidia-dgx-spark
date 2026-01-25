"""
Reachy Mini Functions Module

This module provides all function implementations for the Reachy personal assistant:
- Router: Query classification into 5 routes
- Router Agent: Main agent handling all routes
- RAG Search: Personal knowledge base with ChromaDB
"""

from .router import Router, classify_query
from .router_agent import RouterAgent, create_router_agent
from .rag_search import (
    RAGSearchFunction,
    create_rag_function,
    rag_search,
    rag_store,
    rag_store_preference,
)
from .tools import (
    RealWorldTools,
    get_tools,
    get_current_time,
    get_current_date,
    set_location,
    get_weather,
    validate_clock,
    # Live data tools
    LiveDataTools,
    get_live_data,
    web_search,
    get_news,
    get_stock,
    get_crypto,
    wikipedia,
)

__all__ = [
    # Router
    "Router",
    "classify_query",

    # Router Agent
    "RouterAgent",
    "create_router_agent",

    # RAG
    "RAGSearchFunction",
    "create_rag_function",
    "rag_search",
    "rag_store",
    "rag_store_preference",

    # Real-world tools
    "RealWorldTools",
    "get_tools",
    "get_current_time",
    "get_current_date",
    "set_location",
    "get_weather",
    "validate_clock",

    # Live data tools
    "LiveDataTools",
    "get_live_data",
    "web_search",
    "get_news",
    "get_stock",
    "get_crypto",
    "wikipedia",
]

# Version
__version__ = "1.0.0"
