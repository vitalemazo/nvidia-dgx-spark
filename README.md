# Reachy Personal Assistant - DGX Spark Enhanced Edition

A multi-modal AI assistant running on NVIDIA DGX Spark with smart routing, vision capabilities, RAG memory, and cloud-enhanced reasoning.

## Features

- **Smart 5-Route System** - Automatically routes queries to the optimal model
- **Vision Understanding** - Describes what it sees via camera using LLaVA
- **RAG Memory** - Remembers personal preferences and information
- **Cloud-Enhanced Reasoning** - Uses Claude Sonnet for complex coding/math
- **Real-time Tools** - Weather, time, stocks, news, Wikipedia
- **Natural Voice** - ElevenLabs TTS with Rachel voice
- **GPU-Accelerated STT** - NVIDIA Riva Parakeet ASR

## Vision Capabilities

Reachy uses the LLaVA 13B vision model running locally on Ollama to understand and describe what it sees through the camera. The system processes camera frames in real-time and can:

### Object Recognition & Description
Reachy can identify and describe objects with remarkable detail:

![Object Description Example](images/Screenshot%202026-01-24%20at%206.07.13%20PM.png)

**User**: "Okay. Describe this."

**Reachy**: "The mug you are holding has a warm and festive design on it. It features holiday phrases such as 'Happy Holidays,' 'You You,' 'Wish Me Luck in My New Year's Resolutions,' 'I Love the Holidays,' and 'Merry Christmas.' There is also an image of a poinsettia plant, which is a traditional symbol of the holiday season. The mug itself appears to be ceramic and is being held with both hands."

### Environment & Scene Understanding
Reachy can analyze the surroundings and provide context-aware descriptions:

![Environment Recognition Example](images/Screenshot%202026-01-24%20at%208.10.13%20PM.png)

**User**: "What do you see?"

**Reachy**: "Hello there! It seems like we're having a video call, is that correct? Can I help with anything specific?"

**User**: "Well, tell me what you see."

**Reachy**: "As an AI assistant viewing the image, I can see a person sitting at a table or desk inside a room. The individual is wearing a red t-shirt and has a bald head. There's a framed picture hanging on the wall in the background. The setting appears to be a typical indoor office or home environment."

### Gesture & Hand Recognition
Reachy can count fingers and understand hand gestures:

![Finger Counting Example](images/Screenshot%202026-01-24%20at%208.22.20%20PM.png)

**User**: "How many fingers do I have up?"

**Reachy**: "This image shows a man who appears to be sitting down with his right hand raised while making an 'OK' or a calming gesture with open palm and fingers extended. He seems to be engaged in a conversation or interaction where he wants to signal that something is acceptable or under control. It looks like someone taking the photo may be doing so remotely, possibly through a video call or a similar mode of communication, as indicated by the low image quality and the presence of what appears to be another person on the left edge."

**User**: "How many fingers are up on my hand?"

**Reachy**: "You're holding out five fingers, which could represent your age or a symbolic gesture to signify 'stop' when communicating."

### Clothing & Personal Appearance Detection
Reachy can identify what people are wearing and describe their appearance:

![Clothing Detection Example](images/Screenshot%202026-01-24%20at%209.18.28%20PM.png)

**User**: "(clears throat) Can you see me? What am I wearing?"

**Reachy**: "Hello! Yes, I can see you, and you're wearing a red shirt with some sort of logo on it. Is there something specific you'd like to talk about or ask for help with?"

**User**: "Can you describe the scenery behind me?"

**Reachy**: "Behind you is a wall adorned with several pictures, adding a personal touch to your space."

### How Vision Routing Works

The vision system is automatically triggered when:
1. **Camera image is present** in the request
2. **Vision keywords detected** such as "what do you see", "describe", "look at", "camera", "what am I wearing"
3. **Gesture queries** like "how many fingers", "what's this", "show you"

The router analyzes the query and, if vision-related, sends both the text and camera frame to the LLaVA 13B model running locally on Ollama (port 11434). This provides:
- **Privacy**: All vision processing happens locally on the DGX Spark
- **Speed**: ~5-8 seconds for detailed descriptions
- **Accuracy**: Can read text, count objects, identify people, and understand complex scenes

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              USER (Browser)                                      │
│                        https://reachy.vitalemazo.com                            │
└─────────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      │ WebRTC (Audio + Video)
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         CLOUDFLARE TUNNEL (Unraid)                              │
│                              reachy.vitalemazo.com                              │
└─────────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                                                                                  │
│                        DGX SPARK (spanky1.local.lan)                            │
│                              NVIDIA GB10 GPU                                     │
│                                                                                  │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                      PIPECAT BOT (Port 7860)                               │ │
│  │                        main_riva_stt.py                                    │ │
│  │                                                                            │ │
│  │   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                │ │
│  │   │   WebRTC     │───▶│   Silero     │───▶│  NVIDIA Riva │                │ │
│  │   │   Input      │    │     VAD      │    │  STT (Cloud) │                │ │
│  │   │ (audio+video)│    │(voice detect)│    │  Parakeet    │                │ │
│  │   └──────────────┘    └──────────────┘    └──────┬───────┘                │ │
│  │                                                   │                        │ │
│  │                                                   │ Text                   │ │
│  │                                                   ▼                        │ │
│  │   ┌──────────────┐    ┌──────────────────────────────────────────────┐    │ │
│  │   │  ElevenLabs  │◀───│              NAT ROUTER (Port 8001)          │    │ │
│  │   │     TTS      │    │                                              │    │ │
│  │   │   (Rachel)   │    │  ┌─────────────────────────────────────────┐ │    │ │
│  │   └──────┬───────┘    │  │         SMART ROUTING ENGINE            │ │    │ │
│  │          │            │  │                                         │ │    │ │
│  │          │            │  │  Analyzes: images, vision keywords,     │ │    │ │
│  │   ┌──────▼───────┐    │  │  complex queries, RAG triggers          │ │    │ │
│  │   │   WebRTC     │    │  │                                         │ │    │ │
│  │   │   Output     │    │  └──────────────────┬──────────────────────┘ │    │ │
│  │   │   (audio)    │    │                     │                        │    │ │
│  │   └──────────────┘    └─────────────────────┼────────────────────────┘    │ │
│  │                                             │                              │ │
│  └─────────────────────────────────────────────┼──────────────────────────────┘ │
│                                                │                                 │
│                    ┌───────────────────────────┼───────────────────────────┐    │
│                    │                           │                           │    │
│                    ▼                           ▼                           ▼    │
│  ┌─────────────────────────┐ ┌─────────────────────────┐ ┌─────────────────────┐│
│  │      ROUTE 1: CHITCHAT  │ │  ROUTE 2: COMPLEX       │ │  ROUTE 3: VISION    ││
│  │                         │ │                         │ │                     ││
│  │  ┌───────────────────┐  │ │  ┌───────────────────┐  │ │ ┌─────────────────┐ ││
│  │  │  NIM (Port 8003)  │  │ │  │   Claude Sonnet   │  │ │ │ Ollama LLaVA    │ ││
│  │  │                   │  │ │  │                   │  │ │ │  (Port 11434)   │ ││
│  │  │  Llama 3.1 8B     │  │ │  │  via Cloud API    │  │ │ │                 │ ││
│  │  │                   │  │ │  │  (Cloud API)      │  │ │ │  llava:13b      │ ││
│  │  │  LOCAL • FAST     │  │ │  │                   │  │ │ │                 │ ││
│  │  │  ~3 seconds       │  │ │  │  CLOUD • SMART    │  │ │ │  LOCAL • VISION │ ││
│  │  └───────────────────┘  │ │  │  ~5-10 seconds    │  │ │ │  ~5-8 seconds   │ ││
│  │                         │ │  └───────────────────┘  │ │ └─────────────────┘ ││
│  │  Triggers:              │ │                         │ │                     ││
│  │  • "Hello"              │ │  Triggers:              │ │ Triggers:           ││
│  │  • "How are you?"       │ │  • "Write code..."      │ │ • "What do you see?"││
│  │  • Small talk           │ │  • "Explain..."         │ │ • "Describe..."     ││
│  │                         │ │  • "Calculate..."       │ │ • Has camera image  ││
│  └─────────────────────────┘ │  • Math/logic           │ │                     ││
│                              └─────────────────────────┘ └─────────────────────┘│
│                                                                                 │
│                    ┌───────────────────────────┬───────────────────────────┐    │
│                    │                           │                           │    │
│                    ▼                           ▼                           │    │
│  ┌─────────────────────────┐ ┌─────────────────────────┐                   │    │
│  │      ROUTE 4: RAG       │ │     ROUTE 5: AGENT      │                   │    │
│  │                         │ │                         │                   │    │
│  │  ┌───────────────────┐  │ │  ┌───────────────────┐  │                   │    │
│  │  │    ChromaDB       │  │ │  │   ReAct Agent     │  │                   │    │
│  │  │  (Vector Store)   │  │ │  │   + Tools         │  │                   │    │
│  │  │                   │  │ │  │                   │  │                   │    │
│  │  │  sentence-        │  │ │  │  • Wikipedia      │  │                   │    │
│  │  │  transformers     │  │ │  │  • Web Search     │  │                   │    │
│  │  │  all-MiniLM-L6-v2 │  │ │  │  • Weather        │  │                   │    │
│  │  │                   │  │ │  │  • Time           │  │                   │    │
│  │  │  LOCAL • MEMORY   │  │ │  │  • Stocks/Crypto  │  │                   │    │
│  │  └───────────────────┘  │ │  │  • News           │  │                   │    │
│  │                         │ │  └───────────────────┘  │                   │    │
│  │  Triggers:              │ │                         │                   │    │
│  │  • "Remember..."        │ │  Triggers:              │                   │    │
│  │  • "What's my..."       │ │  • "Search Wikipedia"   │                   │    │
│  │  • "My favorite..."     │ │  • "What's the weather?"│                   │    │
│  │                         │ │  • "What time is it?"   │                   │    │
│  │  Storage:               │ │                         │                   │    │
│  │  /nat/data/chroma_db/   │ │                         │                   │    │
│  └─────────────────────────┘ └─────────────────────────┘                   │    │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow Sequence

```
1. USER SPEAKS ──────────────────────────────────────────────────────────────────▶

   Browser ──WebRTC──▶ Cloudflare Tunnel ──▶ Pipecat (7860)
                                                   │
                                                   ▼
                                            ┌─────────────┐
                                            │ Silero VAD  │ (Voice Activity Detection)
                                            └──────┬──────┘
                                                   │
                                                   ▼
                                            ┌─────────────┐
                                            │ NVIDIA Riva │ ──▶ NVIDIA Cloud
                                            │     STT     │ ◀── (grpc.nvcf.nvidia.com)
                                            └──────┬──────┘
                                                   │ "What do you see?"
                                                   ▼

2. ROUTING ──────────────────────────────────────────────────────────────────────▶

                                            ┌─────────────┐
                                            │ NAT Router  │
                                            │  (8001)     │
                                            └──────┬──────┘
                                                   │
                              ┌────────────────────┼────────────────────┐
                              │                    │                    │
                       Has Images?           Vision Keywords?     Complex Query?
                              │                    │                    │
                              ▼                    ▼                    ▼
                         [YES: Vision]      [YES: Vision]      [YES: Claude]
                         [NO: Continue]     [NO: Continue]     [NO: Continue]
                                                   │
                                                   ▼
                                          Route Selected!

3. MODEL PROCESSING ─────────────────────────────────────────────────────────────▶

   Example: Vision Query with Camera Image

   ┌──────────────────────────────────────────────────────────────────────────┐
   │                                                                          │
   │  User Message:                                                           │
   │  ┌────────────────────────────────────────────────────────────────────┐  │
   │  │ { "role": "user",                                                  │  │
   │  │   "content": [                                                     │  │
   │  │     { "type": "text", "text": "What do you see?" },               │  │
   │  │     { "type": "image_url", "image_url": { "url": "data:image/..." }} │
   │  │   ]                                                                │  │
   │  │ }                                                                  │  │
   │  └────────────────────────────────────────────────────────────────────┘  │
   │                                                                          │
   │                              │                                           │
   │                              ▼                                           │
   │                    ┌─────────────────┐                                   │
   │                    │  Ollama LLaVA   │                                   │
   │                    │   (11434)       │                                   │
   │                    │                 │                                   │
   │                    │  Processes      │                                   │
   │                    │  image + text   │                                   │
   │                    └────────┬────────┘                                   │
   │                             │                                            │
   │                             ▼                                            │
   │  Response: "You're sitting on a couch with a lamp behind you"           │
   │                                                                          │
   └──────────────────────────────────────────────────────────────────────────┘

4. RESPONSE ─────────────────────────────────────────────────────────────────────▶

   LLM Response ──▶ ElevenLabs TTS ──▶ Audio ──▶ WebRTC ──▶ Browser Speaker
                       (Cloud)          (Rachel voice)
```

## Route Summary

| Route | Trigger | Model | Location | Speed |
|-------|---------|-------|----------|-------|
| **chitchat** | Greetings, small talk | Llama 3.1 8B | Local NIM | ~3s |
| **complex_reasoning** | Code, math, analysis | Claude Sonnet | Cloud | ~5-10s |
| **image_understanding** | Vision queries + camera | LLaVA 13B | Local Ollama | ~5-8s |
| **rag_query** | Remember/recall personal info | ChromaDB + embeddings | Local | ~2-4s |
| **other** | Wikipedia, weather, time, etc. | Agent + Tools | Local | ~5-15s |

## Port Summary

| Port | Service |
|------|---------|
| 7860 | Pipecat Bot (WebRTC endpoint) |
| 8001 | NAT Router (LLM routing & orchestration) |
| 8003 | NVIDIA NIM (Llama 3.1 8B - fast local inference) |
| 11434 | Ollama (LLaVA 13B vision + embeddings) |

## External Services

| Service | Purpose |
|---------|---------|
| NVIDIA Riva Cloud (grpc.nvcf.nvidia.com) | Speech-to-Text (Parakeet ASR model) |
| ElevenLabs (api.elevenlabs.io) | Text-to-Speech (Rachel voice) |
| Claude Sonnet (Cloud API) | Complex reasoning (coding, math, analysis) |

## Directory Structure

```
/home/ghost/reachy-personal-assistant/
├── .env                          # API keys (NVIDIA, ElevenLabs, NGC)
├── bot/
│   ├── main.py                   # Original bot (ElevenLabs STT)
│   ├── main_local_stt.py         # Bot with local Whisper STT
│   ├── main_riva_stt.py          # Bot with NVIDIA Riva STT (recommended)
│   ├── nat_vision_llm.py         # NAT vision LLM service
│   └── services/
│       ├── reachy_service.py
│       └── processor.py
├── nat/
│   ├── src/ces_tutorial/
│   │   ├── config_spark.yml      # Main configuration
│   │   └── functions/
│   │       ├── router_agent.py   # Smart routing logic
│   │       ├── router.py         # Route classification
│   │       ├── rag_search.py     # RAG implementation
│   │       └── tools.py          # Real-time tools
│   └── data/
│       ├── chroma_db/            # Vector database storage
│       └── knowledge/            # RAG documents
└── dashboard/                    # Web interface
```

## Configuration

### Environment Variables (.env)

**IMPORTANT: Never commit your .env file or real API keys to version control!**

```bash
# NVIDIA Services
NVIDIA_API_KEY=nvapi-xxxxx
NGC_API_KEY=xxxxx

# Text-to-Speech
ELEVENLABS_API_KEY=sk_xxxxx

# Cloud LLM for complex reasoning (optional - configure in config_spark.yml)
# For Claude via Anthropic API:
ANTHROPIC_API_KEY=sk-ant-xxxxx

# Or for OpenAI-compatible gateways:
OPENAI_API_KEY=sk-xxxxx
```

### NAT Router Configuration (config_spark.yml)

```yaml
llms:
  # Local fast model for chitchat
  chitchat_llm:
    _type: openai
    model_name: meta/llama-3.1-8b-instruct
    base_url: http://localhost:8003/v1
    api_key: not-needed
    temperature: 0.7

  # Cloud model for complex reasoning
  reasoning_llm:
    _type: openai
    model_name: claude-sonnet-4-5-20250929
    base_url: https://api.anthropic.com/v1  # Or your OpenAI-compatible gateway
    api_key: YOUR_API_KEY_HERE  # Replace with your actual API key
    temperature: 0.3
    max_tokens: 4096

  # Local vision model
  image_llm:
    _type: openai
    model_name: llava:13b
    base_url: http://localhost:11434/v1
    api_key: not-needed
    temperature: 0.0

functions:
  router:
    _type: router
    route_config:
      - name: image_understanding
        description: "Questions about visual appearance, camera, what you see"
      - name: complex_reasoning
        description: "Coding, math, detailed analysis, step-by-step explanations"
      - name: rag_query
        description: "Personal info, preferences, memories, remember requests"
      - name: chit_chat
        description: "Simple greetings, small talk, casual conversation"
      - name: other
        description: "Web search, Wikipedia, weather, time, stocks, news"
```

## Installation

### Prerequisites

- NVIDIA DGX Spark (or compatible ARM64 system with GPU)
- Docker
- Python 3.12+
- Ollama
- NVIDIA NIM

### 1. Clone Repository

```bash
git clone https://github.com/yourusername/reachy-personal-assistant.git
cd reachy-personal-assistant
```

### 2. Install Ollama Models

```bash
ollama pull llama3.1:8b
ollama pull llava:13b
ollama pull nomic-embed-text
```

### 3. Install Python Dependencies

```bash
# Bot environment
cd bot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "pipecat-ai[nvidia]"
pip install faster-whisper

# NAT environment
cd ../nat
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install chromadb sentence-transformers
```

### 4. Configure Environment

```bash
cp .env.template .env
# Edit .env with your API keys
```

### 5. Start Services

```bash
# Terminal 1: Start NAT Router
cd nat
source .venv/bin/activate
nat serve --config_file src/ces_tutorial/config_spark.yml --port 8001

# Terminal 2: Start Bot
cd bot
source .venv/bin/activate
python main_riva_stt.py --host 0.0.0.0
```

## Usage

### Access the Bot

Open https://reachy.vitalemazo.com (or your configured domain)

### Test Commands

| Test | What to Say | Expected Route |
|------|-------------|----------------|
| Chitchat | "Hello, how are you?" | Local Llama 8B |
| Complex | "Write a Python function to check if prime" | Claude Sonnet |
| RAG Store | "Remember my favorite color is blue" | RAG system |
| RAG Recall | "What is my favorite color?" | RAG system |
| Vision | "What do you see?" | LLaVA vision |
| Tools | "What time is it?" | Agent + tools |

### Monitor Logs

```bash
# Bot logs
tail -f /tmp/bot_riva.log

# NAT Router logs
tail -f /tmp/nat_new.log
```

## STT Options

Three STT implementations are available:

| File | STT Service | Pros | Cons |
|------|-------------|------|------|
| `main.py` | ElevenLabs (cloud) | Good quality | Cloud latency, cost |
| `main_local_stt.py` | Whisper (local CPU) | Free, private | Slower on ARM |
| `main_riva_stt.py` | NVIDIA Riva (cloud) | Fast, excellent quality | Requires API key |

### Switch STT Implementation

```bash
# Stop current bot
pkill -f "python.*main"

# Start with different STT
cd /home/ghost/reachy-personal-assistant/bot
source .venv/bin/activate

# Option 1: NVIDIA Riva (recommended)
python main_riva_stt.py --host 0.0.0.0

# Option 2: Local Whisper
python main_local_stt.py --host 0.0.0.0

# Option 3: ElevenLabs
python main.py --host 0.0.0.0
```

## RAG System

### Store Information

Say: "Remember my name is John" or "My favorite food is pizza"

### Retrieve Information

Say: "What's my name?" or "What's my favorite food?"

### Manual RAG Operations

```python
from ces_tutorial.functions.rag_search import rag_store, rag_search

# Store
rag_store("My favorite color is blue", doc_type="preference")

# Search
results = rag_search("What is my favorite color?", n_results=3)
```

## Troubleshooting

### Bot Not Accessible

```bash
# Check if listening on 0.0.0.0
lsof -i :7860

# Restart with correct host
python main_riva_stt.py --host 0.0.0.0
```

### Vision Not Working

```bash
# Test Ollama LLaVA directly
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llava:13b", "messages": [{"role": "user", "content": "Hello"}]}'
```

### NAT Router Errors

```bash
# Check NAT logs
tail -f /tmp/nat_new.log

# Restart NAT
pkill -f "nat serve"
cd /home/ghost/reachy-personal-assistant/nat
source .venv/bin/activate
nat serve --config_file src/ces_tutorial/config_spark.yml --port 8001
```

### RAG Not Finding Results

```bash
# Clear and rebuild ChromaDB
rm -rf /home/ghost/reachy-personal-assistant/nat/data/chroma_db/*
# Then re-store your data
```

## License

BSD 2-Clause License

## Acknowledgments

- [Pipecat](https://github.com/pipecat-ai/pipecat) - Audio/video AI pipeline framework
- [NVIDIA NAT](https://github.com/NVIDIA/NAT) - NVIDIA Agent Toolkit
- [Ollama](https://ollama.ai/) - Local LLM inference
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [ElevenLabs](https://elevenlabs.io/) - Text-to-speech
- [Anthropic Claude](https://www.anthropic.com/) - Advanced reasoning
