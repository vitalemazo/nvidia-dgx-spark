"""
RAG (Retrieval Augmented Generation) Search Function

Provides semantic search and storage capabilities for the personal knowledge base
using ChromaDB for vector storage and Ollama embeddings.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

try:
    import chromadb
    from chromadb.config import Settings

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    print("Warning: chromadb not installed. Run: pip install chromadb")

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class OllamaEmbeddingFunction:
    """Custom embedding function using Ollama's embedding API."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def __call__(self, input: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        embeddings = []
        for text in input:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model_name, "prompt": text},
            )
            if response.status_code == 200:
                embeddings.append(response.json()["embedding"])
            else:
                raise RuntimeError(f"Ollama embedding failed: {response.text}")
        return embeddings


class RAGSearchFunction:
    """
    RAG Search and Storage Function for personal knowledge management.

    Capabilities:
    - Store user preferences and personal information
    - Store conversation history
    - Index and search documents
    - Semantic search across all knowledge
    """

    def __init__(self, config: dict):
        """Initialize RAG with configuration."""
        self.config = config
        self.base_path = Path(config.get("base_path", "."))

        # RAG configuration
        rag_config = config.get("rag", {})
        vector_config = rag_config.get("vector_store", {})

        self.persist_dir = self.base_path / vector_config.get(
            "persist_directory", "./data/chroma_db"
        )
        self.collection_name = vector_config.get("collection_name", "reachy_knowledge")

        # Knowledge paths
        knowledge_paths = rag_config.get("knowledge_paths", {})
        self.preferences_path = self.base_path / knowledge_paths.get(
            "user_preferences", "./data/knowledge/user_preferences.json"
        )
        self.conversations_path = self.base_path / knowledge_paths.get(
            "conversations", "./data/knowledge/conversations.json"
        )
        self.documents_dir = self.base_path / knowledge_paths.get(
            "documents_dir", "./data/knowledge/documents"
        )

        # Retrieval settings
        retrieval_config = rag_config.get("retrieval", {})
        self.top_k = retrieval_config.get("top_k", 5)
        self.similarity_threshold = retrieval_config.get("similarity_threshold", 0.7)

        # Embedding configuration
        embed_config = config.get("embeddings", {}).get("default", {})
        self.embed_model = embed_config.get("model_name", "nomic-embed-text")
        self.embed_url = embed_config.get("base_url", "http://localhost:11434")

        # Initialize ChromaDB
        self._init_chromadb()

        # Load existing knowledge files
        self._load_knowledge_files()

    def _init_chromadb(self):
        """Initialize ChromaDB client and collection."""
        if not CHROMADB_AVAILABLE:
            self.client = None
            self.collection = None
            return

        # Ensure persist directory exists
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Create ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False)
        )

        # Create embedding function
        self.embedding_fn = OllamaEmbeddingFunction(
            model_name=self.embed_model, base_url=self.embed_url
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"description": "Reachy personal knowledge base"},
        )

    def _load_knowledge_files(self):
        """Load existing knowledge files into ChromaDB."""
        # Load user preferences
        if self.preferences_path.exists():
            self._index_preferences()

        # Load conversation history
        if self.conversations_path.exists():
            self._index_conversations()

    def _index_preferences(self):
        """Index user preferences into vector store."""
        if not self.collection:
            return

        with open(self.preferences_path, "r") as f:
            prefs = json.load(f)

        for key, value in prefs.items():
            if isinstance(value, (str, int, float, bool)):
                doc_text = f"User preference: {key} is {value}"
                doc_id = f"pref_{key}"

                # Check if document already exists
                existing = self.collection.get(ids=[doc_id])
                if not existing["ids"]:
                    self.collection.add(
                        documents=[doc_text],
                        ids=[doc_id],
                        metadatas=[
                            {"type": "preference", "key": key, "value": str(value)}
                        ],
                    )

    def _index_conversations(self):
        """Index important conversation snippets into vector store."""
        if not self.collection:
            return

        with open(self.conversations_path, "r") as f:
            conversations = json.load(f)

        for i, conv in enumerate(conversations.get("important", [])):
            doc_text = (
                f"Past conversation: {conv.get('summary', conv.get('content', ''))}"
            )
            doc_id = f"conv_{i}"

            existing = self.collection.get(ids=[doc_id])
            if not existing["ids"]:
                self.collection.add(
                    documents=[doc_text],
                    ids=[doc_id],
                    metadatas=[
                        {
                            "type": "conversation",
                            "timestamp": conv.get("timestamp", ""),
                            "topic": conv.get("topic", "general"),
                        }
                    ],
                )

    def search(
        self, query: str, n_results: int = None, filter_type: str = None
    ) -> list[dict]:
        """
        Search the knowledge base for relevant information.

        Args:
            query: The search query
            n_results: Number of results to return (default: top_k from config)
            filter_type: Optional filter by document type (preference, conversation, document)

        Returns:
            List of relevant documents with metadata
        """
        if not self.collection:
            return [
                {"error": "ChromaDB not available. Install with: pip install chromadb"}
            ]

        n_results = n_results or self.top_k

        # Build where clause for filtering
        where = None
        if filter_type:
            where = {"type": filter_type}

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )

            # Format results
            formatted = []
            for i, doc in enumerate(results["documents"][0]):
                distance = results["distances"][0][i] if results["distances"] else 0
                # ChromaDB returns L2 distance, convert to similarity
                similarity = 1 / (1 + distance)

                if similarity >= self.similarity_threshold:
                    formatted.append(
                        {
                            "content": doc,
                            "metadata": results["metadatas"][0][i]
                            if results["metadatas"]
                            else {},
                            "similarity": round(similarity, 3),
                        }
                    )

            return (
                formatted
                if formatted
                else [{"message": "No relevant information found"}]
            )

        except Exception as e:
            return [{"error": f"Search failed: {str(e)}"}]

    def store(
        self, content: str, doc_type: str = "memory", metadata: dict = None
    ) -> dict:
        """
        Store information in the knowledge base.

        Args:
            content: The content to store
            doc_type: Type of document (memory, preference, document)
            metadata: Additional metadata

        Returns:
            Status of the storage operation
        """
        if not self.collection:
            return {"error": "ChromaDB not available"}

        try:
            # Generate unique ID
            timestamp = datetime.now().isoformat()
            doc_id = f"{doc_type}_{timestamp.replace(':', '-').replace('.', '-')}"

            # Prepare metadata
            meta = metadata or {}
            meta["type"] = doc_type
            meta["timestamp"] = timestamp
            meta["stored_at"] = timestamp

            # Add to collection
            self.collection.add(documents=[content], ids=[doc_id], metadatas=[meta])

            # Also persist to JSON files for backup
            self._persist_to_json(content, doc_type, meta)

            return {
                "status": "success",
                "message": f"Stored: {content[:50]}..."
                if len(content) > 50
                else f"Stored: {content}",
                "id": doc_id,
            }

        except Exception as e:
            return {"error": f"Storage failed: {str(e)}"}

    def store_preference(self, key: str, value: Any) -> dict:
        """
        Store a user preference.

        Args:
            key: Preference key (e.g., "name", "favorite_color")
            value: Preference value

        Returns:
            Status of the storage operation
        """
        # Store in vector DB
        content = f"User preference: {key} is {value}"
        result = self.store(
            content, doc_type="preference", metadata={"key": key, "value": str(value)}
        )

        # Also update JSON file
        prefs = {}
        if self.preferences_path.exists():
            with open(self.preferences_path, "r") as f:
                prefs = json.load(f)

        prefs[key] = value
        prefs["last_updated"] = datetime.now().isoformat()

        self.preferences_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.preferences_path, "w") as f:
            json.dump(prefs, f, indent=2)

        return result

    def store_conversation(self, summary: str, topic: str = "general") -> dict:
        """
        Store an important conversation snippet.

        Args:
            summary: Summary of the conversation
            topic: Topic of the conversation

        Returns:
            Status of the storage operation
        """
        content = f"Past conversation about {topic}: {summary}"
        return self.store(
            content,
            doc_type="conversation",
            metadata={"topic": topic, "summary": summary},
        )

    def _persist_to_json(self, content: str, doc_type: str, metadata: dict):
        """Persist stored content to JSON backup files."""
        if doc_type == "conversation":
            # Add to conversations file
            convs = {"important": []}
            if self.conversations_path.exists():
                with open(self.conversations_path, "r") as f:
                    convs = json.load(f)

            convs["important"].append(
                {
                    "content": content,
                    "timestamp": metadata.get("timestamp"),
                    "topic": metadata.get("topic", "general"),
                    "summary": metadata.get("summary", content[:100]),
                }
            )

            # Keep only last 100 conversations
            convs["important"] = convs["important"][-100:]

            with open(self.conversations_path, "w") as f:
                json.dump(convs, f, indent=2)

    def get_user_preference(self, key: str) -> Optional[Any]:
        """Get a specific user preference."""
        if self.preferences_path.exists():
            with open(self.preferences_path, "r") as f:
                prefs = json.load(f)
                return prefs.get(key)
        return None

    def get_all_preferences(self) -> dict:
        """Get all user preferences."""
        if self.preferences_path.exists():
            with open(self.preferences_path, "r") as f:
                return json.load(f)
        return {}

    def add_document(self, file_path: str, doc_name: str = None) -> dict:
        """
        Add a document to the knowledge base.

        Args:
            file_path: Path to the document file
            doc_name: Optional name for the document

        Returns:
            Status of the indexing operation
        """
        file_path = Path(file_path)
        if not file_path.exists():
            return {"error": f"File not found: {file_path}"}

        doc_name = doc_name or file_path.stem

        try:
            # Read file content
            content = file_path.read_text()

            # Split into chunks if content is large
            chunks = self._chunk_text(content, max_length=1000)

            # Store each chunk
            for i, chunk in enumerate(chunks):
                chunk_id = f"doc_{doc_name}_{i}"
                self.collection.add(
                    documents=[chunk],
                    ids=[chunk_id],
                    metadatas=[
                        {
                            "type": "document",
                            "source": str(file_path),
                            "name": doc_name,
                            "chunk": i,
                        }
                    ],
                )

            return {
                "status": "success",
                "message": f"Indexed document: {doc_name}",
                "chunks": len(chunks),
            }

        except Exception as e:
            return {"error": f"Failed to index document: {str(e)}"}

    def _chunk_text(
        self, text: str, max_length: int = 1000, overlap: int = 100
    ) -> list[str]:
        """Split text into overlapping chunks."""
        if len(text) <= max_length:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + max_length
            # Try to break at a sentence or paragraph
            if end < len(text):
                # Look for paragraph break
                para_break = text.rfind("\n\n", start, end)
                if para_break > start + max_length // 2:
                    end = para_break
                else:
                    # Look for sentence break
                    sent_break = text.rfind(". ", start, end)
                    if sent_break > start + max_length // 2:
                        end = sent_break + 1

            chunks.append(text[start:end].strip())
            start = end - overlap

        return chunks

    def clear(self) -> dict:
        """Clear all data from the knowledge base."""
        if self.collection:
            # Delete all items
            all_ids = self.collection.get()["ids"]
            if all_ids:
                self.collection.delete(ids=all_ids)

        return {"status": "success", "message": "Knowledge base cleared"}


# Factory function for creating RAG instance
def create_rag_function(config: dict) -> RAGSearchFunction:
    """Create a RAG search function instance from config."""
    return RAGSearchFunction(config)


# Standalone function wrappers for the function registry
def rag_search(query: str, config: dict = None, n_results: int = 5) -> list[dict]:
    """Search the knowledge base."""
    rag = RAGSearchFunction(config or {})
    return rag.search(query, n_results=n_results)


def rag_store(content: str, doc_type: str = "memory", config: dict = None) -> dict:
    """Store content in the knowledge base."""
    rag = RAGSearchFunction(config or {})
    return rag.store(content, doc_type=doc_type)


def rag_store_preference(key: str, value: Any, config: dict = None) -> dict:
    """Store a user preference."""
    rag = RAGSearchFunction(config or {})
    return rag.store_preference(key, value)
