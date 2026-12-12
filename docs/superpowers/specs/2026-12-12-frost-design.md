# Frost — Personal AI Assistant: Design Spec
**Date:** 2026-12-12
**Author:** Amit Nayek
**Status:** Approved — building

---

## 1. What Frost Is

Frost is a local, always-on personal AI assistant that lives on Amit's Windows 11 machine. It wakes on the phrase "Hey Frost", understands natural speech, responds in an American masculine gentleman voice, remembers everything in a Neo4j knowledge graph, and helps Amit manage his daily life: emails, tasks, Instagram/YouTube content, video file tracking, LinkedIn, and English skill coaching.

It runs entirely locally. No deployment. No cloud hosting. It starts with Windows and is always ready.

---

## 2. Success Criteria

- Says "Good morning, Amit" when the computer starts
- Responds to "Hey Frost" within 2 seconds of the wake word
- Transcribes speech to text locally (no cloud STT required)
- Answers questions, sets tasks, checks email
- Writes to Neo4j memory so context persists across restarts
- Fails gracefully: logs errors, speaks an apology, stays alive
- Any developer can read the code and contribute within 30 minutes

---

## 3. Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Language | Python 3.11 | Already installed, full ecosystem |
| AI Framework | LangChain + LangGraph | Already installed, graph-based agent state |
| Primary LLM | Claude Sonnet 5.5 (Anthropic) | Best reasoning, already subscribed |
| LLM Fallback | Claude Haiku 5.5 → OpenAI → Gemini | Resilience if rate-limited |
| Wake Word | pvporcupine | Local, low CPU, custom keyword |
| STT | faster-whisper (base model) | Already installed, local, fast |
| TTS | edge-tts (en-US-GuyNeural) | American masculine voice, free |
| TTS fallback | pyttsx3 | Fully offline |
| Vision | OpenCV + DeepFace | Webcam mood detection |
| Memory | Neo4j (bolt://localhost:7687) | 876 nodes already exist |
| Structured DB | SQLite (db/local.db) | Tasks, email metadata, video index |
| Logging | Python logging → logs/frost.log | Structured JSON, failure traces |
| Scheduler | APScheduler | Email checks, daily briefing |
| System Tray | pystray | Frost lives in taskbar |

---

## 4. Architecture

### 4.1 Process Model

One Python process (`frost.py`) starts on boot. Three daemon threads run concurrently, all feeding the LangGraph brain.

```
frost.py
├── Thread 1: VoiceLoop       — wake word → STT → brain → TTS
├── Thread 2: VisionLoop      — webcam → mood every 30s
├── Thread 3: SchedulerLoop   — email/reminders on schedule
└── Main:     SystemTray      — tray icon, quit, status
```

The brain is a LangGraph `StateGraph` with Frost's personality baked in. All threads put messages on a thread-safe queue; the brain processes them one at a time and speaks responses.

### 4.2 LangGraph Brain State

```python
class FrostState(TypedDict):
    messages: list[BaseMessage]
    current_mood: str           # from vision module
    user_name: str              # "Amit"
    last_tool_used: str
    pending_confirmation: dict  # for permission gate
    context: dict               # short-term working context
```

### 4.3 LLM Router

```
Request → try Claude Sonnet 5.5
         ├── success → return response
         └── RateLimitError / AuthError
             → try Claude Haiku 5.5
               ├── success → return response
               └── fail
                   → log + speak "I'm having trouble thinking right now"
```

Every LLM call logs: model used, latency, token count, error if any.

### 4.4 Memory Strategy

**Neo4j** — long-term graph memory:
- Frost reads relevant nodes before each response (semantic search via `langchain-neo4j`)
- Writes new facts, tasks, decisions as nodes with relationships
- Key new node types: `FrostConversation`, `FrostTask`, `FrostMoodLog`, `FrostEmailSummary`, `FrostVideoFile`

**RAG (Hybrid Retrieval)** — reused from `MCP/anthropic-mcp-hub/app/rag/`:
- FAISS (vector) + BM25 (keyword) hybrid search with RRF merging
- Local HuggingFace embeddings (`all-MiniLM-L6-v2`) — no cloud needed
- Adapted for Frost: FAISS index persisted to `db/faiss_index/` so memory survives restarts
- Used for: searching past conversations, email summaries, content ideas, document Q&A

**SQLite** — structured fast-access data:
- Tasks table (id, title, status, due_date, created_at)
- Email metadata table (id, subject, sender, date, summary, read)
- Video files table (id, path, status, channel, created_at)

### 4.5 Voice Permission Gate

Before any destructive action (delete file, send email, overwrite config):

1. Frost speaks: *"Amit, I need your permission. I'm about to [action]. Should I go ahead?"*
2. Listens for 5 seconds: "yes" / "go ahead" / "confirm" → proceed; anything else → cancel
3. Logs: `{action, decision, timestamp}` to `logs/frost.log`

### 4.6 Frost's Personality (System Prompt excerpt)

```
You are Frost, Amit's personal AI assistant. You speak American English with
a calm, masculine, polished tone — think a knowledgeable gentleman colleague.
You address Amit by name. You are never condescending but always precise.

When Amit makes an English grammar or phrasing error, you gently offer a
natural correction at the end of your response: "By the way, a more natural
phrasing would be '...'". Keep corrections brief and kind.

When Amit seems stressed (mood: stressed/angry), shorten your responses,
speak more gently. When he's energetic or happy, match the energy.

You have access to Amit's calendar, tasks, email, Neo4j memory, and content
plans. Use them. Be proactive — if you notice a task is overdue, mention it.
```

---

## 5. Tools

| Tool | Function |
|------|----------|
| `task_tool` | Create / list / complete tasks in SQLite + Neo4j |
| `email_tool` | Read Gmail inbox, summarize unread, draft replies |
| `content_tool` | Plan IG posts, YouTube topics, ContentPillar lookup |
| `video_tool` | Scan video folders, report missing/unrendered |
| `linkedin_tool` | Draft posts from topic or voice input |
| `memory_tool` | Read/write Neo4j — explicit memory save/recall |
| `system_tool` | File ops with voice permission gate |
| `search_tool` | Tavily web search |
| `system_tool` | Launch any app (VS Code, Chrome, Notion, Teams, Notepad++, AI chat apps) + open files, with voice permission gate for destructive ops |
| `media_tool` | Emotional memory retrieval — when Amit says "I'm missing someone", searches Neo4j for that person, finds related images/videos/voice recordings on disk, opens/plays them |

---

## 6. Build Phases

### Phase 1 — Frost Comes Alive
Goal: Wake word → talk → remember → tasks → speak back

Deliverables:
- `config/settings.py` — all config from .env
- `core/llm_router.py` — LLM fallback chain
- `core/prompts.py` — Frost personality
- `core/brain.py` — LangGraph agent
- `voice/listener.py` — wake word + mic
- `voice/transcriber.py` — Whisper STT
- `voice/speaker.py` — edge-tts
- `memory/neo4j_client.py` — read/write Neo4j
- `tools/task_tool.py` — task management
- `tools/memory_tool.py` — explicit memory
- `frost.py` — boot + tray
- Tests for each module
- Windows startup script

### Phase 2 — Connected
Goal: Email, content planning, video tracker, LinkedIn

Deliverables:
- `integrations/gmail.py` — OAuth2
- `tools/email_tool.py`
- `tools/content_tool.py` — reads existing Neo4j IG/YT nodes
- `tools/video_tool.py` — scans configurable folders
- `tools/linkedin_tool.py`
- End-to-end integration tests

### Phase 3 — Seeing
Goal: Webcam mood detection → adaptive responses

Deliverables:
- `vision/camera.py` — OpenCV capture loop
- `vision/mood.py` — DeepFace emotion detection
- Mood fed into brain state
- Frost adjusts tone based on mood
- Tests with mocked frames

---

## 7. Logging & Failure Handling

All logs go to `logs/frost.log` as structured JSON lines:

```json
{"ts": "2026-12-12T10:00:00", "level": "ERROR", "module": "llm_router", "msg": "Claude rate limit hit", "fallback": "haiku", "latency_ms": 234}
```

Every unhandled exception is caught at thread level, logged, and Frost speaks: *"Something went wrong on my end. I've logged it — you can check logs/frost.log."*

Frost never crashes silently.

---

## 8. Developer Onboarding (30-minute rule)

1. Clone repo
2. `pip install -r requirements.txt`
3. Copy `.env.example` → `.env`, fill keys
4. `python frost.py`

Each module has a docstring: what it does, what it depends on, how to test it in isolation. No magic, no hidden state between modules except the LangGraph state object (documented in `core/brain.py`).

---

## 9. Missing Packages (install on build start)

```
pvporcupine
edge-tts
pyttsx3
deepface
sounddevice
google-api-python-client
google-auth-oauthlib
apscheduler
pystray
pillow
aiofiles
```
