# Reachy Mini Enhancement Plan

## Overview
Upgrade the DGX Spark Reachy assistant with better models and full feature activation.

---

## Enhancement 1: Upgrade Reasoning Model (Nemotron 3 Nano 30B)

### Current State
- Model: `meta/llama-3.1-8b-instruct` via NIM on port 8003

### Target State
- Model: `nvidia/nemotron-3-nano-30b-instruct` via NIM

### Steps

```bash
# SSH to Spark
ssh ghost@spanky1.local.lan

# Check available disk space (need ~65GB)
df -h /home/ghost

# Pull the Nemotron model via NIM
# Option A: If using NIM container
docker pull nvcr.io/nim/nvidia/nemotron-3-nano-30b-instruct:latest

# Option B: If using Ollama
ollama pull nemotron:30b

# Update config_spark.yml
```

### Config Changes (`/home/ghost/reachy-personal-assistant/nat/src/ces_tutorial/config_spark.yml`)

```yaml
llms:
   # UPGRADED: Nemotron 30B for reasoning
   chitchat_llm:
      _type: openai
      model_name: nvidia/nemotron-3-nano-30b-instruct
      base_url: http://localhost:8003/v1
      api_key: not-needed
      temperature: 0.7

   routing_llm:
      _type: openai
      model_name: nvidia/nemotron-3-nano-30b-instruct
      base_url: http://localhost:8003/v1
      api_key: not-needed
      temperature: 0.0

   agent_llm:
      _type: openai
      model_name: nvidia/nemotron-3-nano-30b-instruct
      base_url: http://localhost:8003/v1
      api_key: not-needed
      temperature: 0.0
```

### Verification
```bash
curl http://localhost:8003/v1/models
# Should show nemotron-3-nano-30b
```

---

## Enhancement 2: Upgrade Vision Model (Nemotron Nano 2 VL 12B)

### Current State
- Model: `llava:13b` via Ollama on port 11434

### Target State
- Model: `nvidia/nemotron-nano-12b-v2-vl` via NIM or Ollama

### Steps

```bash
# SSH to Spark
ssh ghost@spanky1.local.lan

# Check disk space (need ~28GB)
df -h /home/ghost

# Option A: Pull via Ollama (if available)
ollama pull nemotron-vl:12b

# Option B: Use NVIDIA NIM for vision
# May need separate container or API endpoint
```

### Config Changes (`router_agent.py`)

Update the Ollama vision model constant:
```python
# Change from:
OLLAMA_VISION_MODEL = "llava:13b"

# To:
OLLAMA_VISION_MODEL = "nemotron-vl:12b"  # Or appropriate model name
```

### Alternative: Use Cloud NIM for Vision

If local deployment is too heavy, use NVIDIA's cloud endpoint:

```yaml
# In config_spark.yml
llms:
   image_llm:
      _type: nim
      model_name: nvidia/nemotron-nano-12b-v2-vl
      # Uses NVIDIA API (requires NVIDIA_API_KEY)
```

Update `router_agent.py` to use NIM instead of Ollama for vision.

---

## Enhancement 3: Add Claude Sonnet for Complex Reasoning

### Purpose
Route coding, math, and complex analysis to Claude Sonnet 4 via cloud API gateway.

### Config Changes (`config_spark.yml`)

Add new LLM definition:
```yaml
llms:
   # ... existing LLMs ...

   # NEW: Claude Sonnet for complex reasoning
   reasoning_llm:
      _type: openai
      model_name: claude-sonnet-4-5-20250929
      base_url: https://api.anthropic.com/v1  # Or your OpenAI-compatible gateway URL
      api_key: YOUR_API_KEY_HERE  # Replace with your actual API key
      temperature: 0.3
      max_tokens: 4096
```

### Router Changes (`router_agent.py`)

Add new route handling:
```python
# Add to imports
from langchain_openai import ChatOpenAI

# In create_router_agent function, add:
reasoning_llm = ChatOpenAI(
    model="claude-sonnet-4-5-20250929",
    base_url="https://api.anthropic.com/v1",  # Or your gateway URL
    api_key="YOUR_API_KEY_HERE",  # Load from config
    temperature=0.3,
)

# Add route config
- name: complex_reasoning
  description: "Coding, programming, math problems, logic puzzles, detailed analysis, step-by-step explanations, creative writing"

# In _response_fn, add handling:
elif route == "complex_reasoning":
    logger.warn("RouterAgent: Routing to Claude Sonnet for complex reasoning")
    langchain_messages = _convert_to_langchain_messages(chat_request.messages, redact_images=True)
    response = reasoning_llm.invoke(langchain_messages)
    content = response.content if hasattr(response, 'content') else str(response)
    return _create_chat_response(content, "claude-sonnet")
```

### Keywords for Complex Reasoning Route
```python
COMPLEX_KEYWORDS = [
    "code", "program", "function", "algorithm", "debug",
    "python", "javascript", "java", "c++",
    "solve", "calculate", "compute", "math",
    "explain in detail", "step by step", "analyze",
    "compare", "pros and cons", "trade-offs",
    "write me a", "create a", "implement"
]
```

---

## Enhancement 4: Activate RAG System

### Current State
- RAG code exists at `/Users/ghost/reachy-personal-assistant/functions/rag_search.py`
- Not integrated into the NAT router

### Steps

1. **Copy RAG files to Spark**
```bash
scp /Users/ghost/reachy-personal-assistant/functions/rag_search.py \
    ghost@spanky1.local.lan:/home/ghost/reachy-personal-assistant/nat/src/ces_tutorial/functions/
```

2. **Install ChromaDB on Spark**
```bash
ssh ghost@spanky1.local.lan
cd /home/ghost/reachy-personal-assistant/nat
source .venv/bin/activate
pip install chromadb sentence-transformers
```

3. **Create data directories**
```bash
mkdir -p /home/ghost/reachy-personal-assistant/data/knowledge
mkdir -p /home/ghost/reachy-personal-assistant/data/chroma_db
```

4. **Add RAG route to router_agent.py**
```python
# Import RAG functions
from ces_tutorial.functions.rag_search import rag_search, rag_store

# Add route
- name: rag_query
  description: "Questions about personal info, preferences, memories, 'remember' requests, 'what's my...', 'do you remember...'"

# Add handling in _response_fn
elif route == "rag_query":
    logger.warn("RouterAgent: Routing to RAG system")

    # Check if storing or retrieving
    if any(word in user_text.lower() for word in ["remember", "my name is", "i like", "i prefer"]):
        # Store information
        result = rag_store(user_text)
        return _create_chat_response(result, "rag_store")
    else:
        # Retrieve information
        results = rag_search(user_text)
        if results:
            context = "\n".join([r['content'] for r in results])
            # Use chitchat LLM to synthesize response with context
            prompt = f"Based on this context about the user:\n{context}\n\nAnswer: {user_text}"
            response = chitchat_llm.invoke([HumanMessage(content=prompt)])
            return _create_chat_response(response.content, "rag_query")
        else:
            return _create_chat_response("I don't have any stored information about that yet.", "rag_query")
```

---

## Enhancement 5: Local STT (Optional - Latency Reduction)

### Challenge
DGX Spark uses ARM architecture. CTranslate2 (used by faster-whisper) isn't compiled with CUDA for ARM.

### Options

**Option A: Use Whisper.cpp (ARM-compatible)**
```bash
# Build whisper.cpp with CUDA on Spark
git clone https://github.com/ggerganov/whisper.cpp
cd whisper.cpp
make WHISPER_CUDA=1

# Download model
./models/download-ggml-model.sh base.en
```

**Option B: Use NVIDIA Riva (if available)**
```yaml
# Config for Riva STT
stt:
  _type: riva
  server: localhost:50051
```

**Option C: Keep ElevenLabs STT** (current - works reliably)

---

## Execution Order

1. **Enhancement 3: Claude Sonnet** - Easiest, just config changes
2. **Enhancement 4: RAG System** - Medium, needs file copy + integration
3. **Enhancement 2: Vision Model** - Check if Nemotron VL available
4. **Enhancement 1: Reasoning Model** - Largest download, most impactful
5. **Enhancement 5: Local STT** - Optional, complex

---

## Quick Reference: File Locations

| File | Location on Spark |
|------|-------------------|
| NAT Config | `/home/ghost/reachy-personal-assistant/nat/src/ces_tutorial/config_spark.yml` |
| Router Agent | `/home/ghost/reachy-personal-assistant/nat/src/ces_tutorial/functions/router_agent.py` |
| Router | `/home/ghost/reachy-personal-assistant/nat/src/ces_tutorial/functions/router.py` |
| Bot Main | `/home/ghost/reachy-personal-assistant/bot/main.py` |
| RAG Search | `/home/ghost/reachy-personal-assistant/nat/src/ces_tutorial/functions/rag_search.py` (to create) |

---

## Restart Commands

After any changes:
```bash
# Restart NAT
ssh ghost@spanky1.local.lan 'pkill -f "nat serve"; sleep 2; cd /home/ghost/reachy-personal-assistant/nat && source .venv/bin/activate && nohup nat serve --config_file src/ces_tutorial/config_spark.yml --port 8001 > /tmp/nat.log 2>&1 &'

# Restart Bot
ssh ghost@spanky1.local.lan 'pkill -f "python main.py"; sleep 2; cd /home/ghost/reachy-personal-assistant/bot && source .venv/bin/activate && nohup python main.py --host 0.0.0.0 > /tmp/bot.log 2>&1 &'

# Check logs
ssh ghost@spanky1.local.lan 'tail -50 /tmp/nat.log'
ssh ghost@spanky1.local.lan 'tail -50 /tmp/bot.log'
```

---

## Verification Tests

After all enhancements:

1. **Chitchat**: "Hello, how are you?" → Should respond naturally
2. **Vision**: "What am I wearing?" → Should describe accurately
3. **Complex Reasoning**: "Write a Python function to sort a list" → Should route to Claude Sonnet
4. **RAG Store**: "Remember my favorite color is blue" → Should store
5. **RAG Retrieve**: "What's my favorite color?" → Should return "blue"
6. **Real-time**: "What time is it?" → Should return actual time
7. **Weather**: "What's the weather in Austin?" → Should return live weather
