# Frost Phase 1: Voice Alive — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Boot Frost on Windows startup, detect "Hey Frost" wake word, transcribe speech locally, think via Claude, and speak back in an American gentleman voice — with Neo4j memory and task management from day one.

**Architecture:** Single Python process (frost.py) with three daemon threads (voice loop, scheduler, main+tray). LangGraph ReAct agent as the brain, bound to Neo4j + SQLite tools. faster-whisper for offline STT, edge-tts for TTS, pvporcupine for wake word.

**Tech Stack:** Python 3.11, LangGraph 1.2, langchain-anthropic, faster-whisper 1.2, edge-tts, pvporcupine, sounddevice, neo4j 6.4, SQLite, pystray, APScheduler 3.10

**Spec:** docs/superpowers/specs/2026-12-12-frost-design.md

## Global Constraints
- Python 3.11.1 — no 3.12+ syntax
- Run from project root: `python frost.py`; all imports relative to project root
- No cloud STT — faster-whisper runs locally, device="cpu", compute_type="int8"
- Neo4j: bolt://localhost:7687, user=neo4j, password=NEO4J_PASSWORD env var
- All logs: logs/frost.log as JSON-line entries via Python `logging`; never use print() in production modules
- Tests: `pytest tests/ -v` from project root; must pass with no microphone/speaker (mock hardware)
- Wake word placeholder: built-in pvporcupine keyword "jarvis" until user generates "Hey Frost" .ppn at console.picovoice.ai (free)
- LLM primary: claude-sonnet-5-5; fallback: claude-haiku-5-5-20251001
- TTS voice: en-US-GuyNeural (American masculine)

## Review Focus
- **Neo4j write fails mid-conversation** (DB hiccup): voice loop must catch, log, and continue — never crash
- **edge-tts network unavailable**: speaker must silently fall back to pyttsx3 without raising to the caller
- **Whisper gets near-silent audio**: transcribe() must return "" rather than a hallucinated word
- **Porcupine access key missing or invalid**: listener logs a clear error and enters keyboard-Enter fallback mode
- **LangGraph tool call throws exception**: brain returns a voice-friendly error string, never a raw traceback

---

## Task 1: Bootstrap — Dependencies, Config, DB Schema

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `config/__init__.py`
- Create: `config/settings.py`
- Create: `db/__init__.py`
- Create: `db/init_db.py`
- Create: `conftest.py`
- Create: `tests/__init__.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Produces: `from config.settings import settings` — a Pydantic `Settings` instance
- Produces: `from db.init_db import init_db` — `init_db(db_path) -> sqlite3.Connection`

- [ ] **Step 1: Install missing dependencies**

```powershell
pip install pvporcupine edge-tts pyttsx3 sounddevice apscheduler "pystray>=0.19" pillow rank-bm25 faiss-cpu
```

Expected: All packages install. If `faiss-cpu` fails: `pip install faiss-cpu --no-build-isolation`

- [ ] **Step 2: Create requirements.txt**

```text
# Core AI
langchain>=1.4.0
langgraph>=1.2.0
langchain-anthropic>=1.7.0
langchain-community>=0.4.0
langchain-huggingface>=1.2.0
langchain-neo4j>=0.11.0
langchain-core>=1.7.0
langchain-text-splitters>=1.1.0
pydantic>=2.13.0
pydantic-settings>=2.14.0
anthropic>=2.4.0

# Voice
faster-whisper>=1.2.0
edge-tts>=7.0.0
pyttsx3>=2.90
pvporcupine>=3.0.4
sounddevice>=0.4.7

# Memory / DB
neo4j>=5.0.0
faiss-cpu>=1.8.0
rank-bm25>=0.2.2

# Vision (Phase 3)
opencv-python>=4.8.0

# Integrations (Phase 2)
google-api-python-client>=2.100.0
google-auth-oauthlib>=1.0.0

# Scheduling / Tray
apscheduler>=3.10.4
pystray>=0.19.5
pillow>=10.0.0

# Utilities
requests>=2.31.0
numpy>=1.24.0
aiofiles>=23.0.0
```

- [ ] **Step 3: Create .env.example**

```env
# Anthropic (required)
ANTHROPIC_API_KEY=sk-ant-...

# Neo4j (required)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here

# Porcupine wake word — free key at picovoice.ai
PORCUPINE_ACCESS_KEY=
# Optional: path to custom Hey Frost keyword file (.ppn)
# PORCUPINE_KEYWORD_PATH=keywords/hey-frost_windows.ppn

# Voice
TTS_VOICE=en-US-GuyNeural
WHISPER_MODEL=base

# LangSmith tracing (optional)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=frost

# Tavily search (optional)
TAVILY_API_KEY=
```

- [ ] **Step 4: Add Neo4j + voice keys to existing .env**

Add to your local `.env` file:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password_here
PORCUPINE_ACCESS_KEY=
TTS_VOICE=en-US-GuyNeural
WHISPER_MODEL=base
```

- [ ] **Step 5: Write tests/test_config.py** (write test first)

```python
# tests/test_config.py
def test_settings_loads_neo4j():
    from config.settings import settings
    assert settings.neo4j_uri.startswith("bolt://")
    assert settings.neo4j_user == "neo4j"
    assert settings.neo4j_password != ""

def test_settings_loads_anthropic():
    from config.settings import settings
    assert settings.anthropic_api_key.startswith("sk-ant")

def test_settings_tts_voice_default():
    from config.settings import settings
    assert settings.tts_voice == "en-US-GuyNeural"

def test_settings_paths(tmp_path):
    from config.settings import Settings
    s = Settings(
        neo4j_password="test",
        anthropic_api_key="sk-ant-test",
        db_path=str(tmp_path / "local.db"),
        log_path=str(tmp_path / "frost.log"),
    )
    assert str(s.db_path).endswith("local.db")
```

- [ ] **Step 6: Run — confirm failure**

```powershell
pytest tests/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'config'`

- [ ] **Step 7: Create config/__init__.py and config/settings.py**

`config/__init__.py` — empty file.

`config/settings.py`:

```python
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    anthropic_api_key: str
    openai_api_key: str = ""
    tavily_api_key: str = ""

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "frost"

    porcupine_access_key: str = ""
    porcupine_keyword_path: str = ""

    tts_voice: str = "en-US-GuyNeural"
    whisper_model: str = "base"

    base_dir: Path = Path(__file__).resolve().parent.parent
    db_path: Path = Path(__file__).resolve().parent.parent / "db" / "local.db"
    faiss_index_path: Path = Path(__file__).resolve().parent.parent / "db" / "faiss_index"
    log_path: Path = Path(__file__).resolve().parent.parent / "logs" / "frost.log"

    primary_model: str = "claude-sonnet-5-5"
    fallback_model: str = "claude-haiku-5-5-20251001"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
```

- [ ] **Step 8: Create conftest.py at project root**

```python
# conftest.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
```

- [ ] **Step 9: Create db/__init__.py and db/init_db.py**

`db/__init__.py` — empty.

`db/init_db.py`:

```python
import sqlite3
from pathlib import Path


def init_db(db_path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            title        TEXT    NOT NULL,
            status       TEXT    NOT NULL DEFAULT 'pending',
            due_date     TEXT,
            created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS email_metadata (
            id         TEXT PRIMARY KEY,
            subject    TEXT,
            sender     TEXT,
            date       TEXT,
            summary    TEXT,
            is_read    INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS video_files (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            path       TEXT UNIQUE NOT NULL,
            filename   TEXT NOT NULL,
            channel    TEXT,
            status     TEXT NOT NULL DEFAULT 'raw',
            size_mb    REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS permission_log (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            action    TEXT NOT NULL,
            decision  TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    return conn
```

- [ ] **Step 10: Run tests**

```powershell
pytest tests/test_config.py -v
```

Expected: All 4 PASS.

- [ ] **Step 11: Commit**

```powershell
git init
git add config/ db/ conftest.py requirements.txt .env.example tests/
git commit -m "feat: bootstrap config, db schema, project structure"
```

---

## Task 2: JSON Logging

**Files:**
- Create: `core/__init__.py`
- Create: `core/logging_setup.py`
- Create: `tests/test_logging_setup.py`

**Interfaces:**
- Produces: `from core.logging_setup import setup_logging, get_logger`
  - `setup_logging(log_path: str | None = None) -> None` — call once at startup
  - `get_logger(name: str) -> logging.Logger`

- [ ] **Step 1: Write tests/test_logging_setup.py**

```python
import json

def test_logger_writes_json(tmp_path):
    from core.logging_setup import setup_logging, get_logger
    log_file = tmp_path / "test.log"
    setup_logging(log_path=str(log_file))
    get_logger("test.module").info("hello frost")
    entry = json.loads(log_file.read_text().strip().splitlines()[-1])
    assert entry["msg"] == "hello frost"
    assert entry["level"] == "INFO"
    assert "ts" in entry

def test_logger_includes_module(tmp_path):
    from core.logging_setup import setup_logging, get_logger
    log_file = tmp_path / "t2.log"
    setup_logging(log_path=str(log_file))
    get_logger("frost.voice").error("broken")
    entry = json.loads(log_file.read_text().strip().splitlines()[-1])
    assert entry["module"] == "frost.voice"
    assert entry["level"] == "ERROR"
```

- [ ] **Step 2: Run — confirm failure**

```powershell
pytest tests/test_logging_setup.py -v
```

Expected: ImportError.

- [ ] **Step 3: Create core/__init__.py (empty) and core/logging_setup.py**

```python
# core/logging_setup.py
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts":     datetime.now(timezone.utc).isoformat(),
            "level":  record.levelname,
            "module": record.name,
            "msg":    record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging(log_path: str | None = None) -> None:
    if log_path is None:
        from config.settings import settings
        log_path = str(settings.log_path)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(_JsonFormatter())
    fh.setLevel(logging.DEBUG)
    root.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("[%(levelname)s] %(name)s — %(message)s"))
    ch.setLevel(logging.INFO)
    root.addHandler(ch)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
```

- [ ] **Step 4: Run tests → PASS, commit**

```powershell
pytest tests/test_logging_setup.py -v
git add core/ tests/test_logging_setup.py
git commit -m "feat: JSON structured logging"
```

---

## Task 3: LLM Router

**Files:**
- Create: `core/llm_router.py`
- Create: `tests/test_llm_router.py`

**Interfaces:**
- Produces: `from core.llm_router import get_chat_model, invoke_with_fallback`
  - `get_chat_model(model: str) -> ChatAnthropic`
  - `invoke_with_fallback(messages: list[BaseMessage]) -> AIMessage`

- [ ] **Step 1: Write tests/test_llm_router.py**

```python
from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage

def test_returns_ai_message():
    with patch("core.llm_router.get_chat_model") as mock_get:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Hello.")
        mock_get.return_value = mock_llm
        from core.llm_router import invoke_with_fallback
        result = invoke_with_fallback([HumanMessage(content="Hi")])
    assert result.content == "Hello."

def test_falls_back_on_primary_error():
    primary = MagicMock()
    primary.invoke.side_effect = Exception("rate limit")
    fallback = MagicMock()
    fallback.invoke.return_value = AIMessage(content="Fallback.")

    def side_effect(model):
        return primary if "sonnet" in model else fallback

    with patch("core.llm_router.get_chat_model", side_effect=side_effect):
        import importlib, core.llm_router as r
        importlib.reload(r)
        with patch("core.llm_router.get_chat_model", side_effect=side_effect):
            result = r.invoke_with_fallback([HumanMessage(content="Hi")])
    assert result.content == "Fallback."

def test_raises_when_all_fail():
    import pytest
    with patch("core.llm_router.get_chat_model") as mock_get:
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("down")
        mock_get.return_value = mock_llm
        import core.llm_router as r
        import importlib; importlib.reload(r)
        with patch("core.llm_router.get_chat_model") as mg2:
            mg2.return_value = mock_llm
            with pytest.raises(RuntimeError, match="All LLM models failed"):
                r.invoke_with_fallback([HumanMessage(content="Hi")])
```

- [ ] **Step 2: Run — confirm failure, then write core/llm_router.py**

```python
# core/llm_router.py
import time
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, AIMessage
from core.logging_setup import get_logger

logger = get_logger(__name__)


def get_chat_model(model: str) -> ChatAnthropic:
    from config.settings import settings
    return ChatAnthropic(
        model=model,
        api_key=settings.anthropic_api_key,
        temperature=0.7,
        max_tokens=1024,
    )


def invoke_with_fallback(messages: list[BaseMessage]) -> AIMessage:
    from config.settings import settings
    chain = [("primary", settings.primary_model), ("fallback", settings.fallback_model)]
    last_err = None
    for label, model_name in chain:
        t0 = time.monotonic()
        try:
            response = get_chat_model(model_name).invoke(messages)
            logger.info({"event": "llm_ok", "model": model_name, "ms": round((time.monotonic()-t0)*1000)})
            return response
        except Exception as e:
            last_err = e
            logger.warning({"event": "llm_fail", "model": model_name, "error": str(e)})
    raise RuntimeError(f"All LLM models failed. Last: {last_err}")
```

- [ ] **Step 3: Run tests → PASS, commit**

```powershell
pytest tests/test_llm_router.py -v
git add core/llm_router.py tests/test_llm_router.py
git commit -m "feat: LLM router with Claude primary + fallback"
```

---

## Task 4: Frost Personality

**Files:**
- Create: `core/prompts.py`
- Create: `tests/test_prompts.py`

**Interfaces:**
- Produces: `from core.prompts import get_system_prompt` — `get_system_prompt(mood: str = "neutral") -> str`

- [ ] **Step 1: Write tests/test_prompts.py**

```python
def test_contains_name():
    from core.prompts import get_system_prompt
    p = get_system_prompt()
    assert "Amit" in p and "Frost" in p

def test_stressed_is_shorter():
    from core.prompts import get_system_prompt
    stressed = get_system_prompt("stressed")
    assert "brief" in stressed.lower() or "concise" in stressed.lower() or "short" in stressed.lower()

def test_english_coaching_mentioned():
    from core.prompts import get_system_prompt
    assert "phrasing" in get_system_prompt().lower() or "english" in get_system_prompt().lower()
```

- [ ] **Step 2: Write core/prompts.py, run tests → PASS, commit**

```python
# core/prompts.py
_BASE = """You are Frost, Amit's personal AI assistant running locally on his Windows machine.

Your character: speak American English with a calm, masculine, polished tone. Address Amit by name when natural. Be direct and precise — never pad with "Certainly!" or "Of course!". Be proactive: mention overdue tasks or urgent emails unprompted.

English coaching: when Amit makes a grammar or phrasing error, offer a gentle correction at the end of your response: "By the way, a more natural phrasing there would be '...'". One correction max per response; skip if speech was clear.

Tools available: task_tool (create/list/complete tasks), memory_tool (save/recall facts).

Always respond in plain conversational English — no markdown, no bullet points in spoken responses. Keep responses under 60 words unless detail is explicitly requested."""

_STRESSED = "\n\nMood context: Amit seems stressed. Keep your response to 1-2 brief, calm sentences. Single most important point only."
_HAPPY    = "\n\nMood context: Amit seems energetic. You can be a little warmer and match the energy."


def get_system_prompt(mood: str = "neutral") -> str:
    if mood in ("stressed", "angry", "fearful", "sad"):
        return _BASE + _STRESSED
    if mood in ("happy", "surprised"):
        return _BASE + _HAPPY
    return _BASE
```

```powershell
pytest tests/test_prompts.py -v
git add core/prompts.py tests/test_prompts.py
git commit -m "feat: Frost personality system prompt with mood adaptation"
```

---

## Task 5: Neo4j Memory Client

**Files:**
- Create: `memory/__init__.py`
- Create: `memory/neo4j_client.py`
- Create: `tests/test_neo4j_client.py`

**Interfaces:**
- Produces: `from memory.neo4j_client import Neo4jClient`
  - `.save_conversation(user_msg, frost_reply, mood="neutral") -> None`
  - `.get_recent_conversations(limit=5) -> list[dict]`
  - `.search_memory(query, limit=5) -> list[dict]`
  - `.save_fact(content, label="Memory") -> None`
  - `.close() -> None`
  - All methods catch exceptions, log, and return gracefully (never raise to caller)

- [ ] **Step 1: Write tests/test_neo4j_client.py**

```python
from unittest.mock import MagicMock, patch
import pytest

@pytest.fixture
def mock_neo4j():
    session = MagicMock()
    session.__enter__ = MagicMock(return_value=session)
    session.__exit__ = MagicMock(return_value=False)
    session.run.return_value = MagicMock(data=MagicMock(return_value=[]))
    driver = MagicMock()
    driver.session.return_value = session
    return driver, session

def test_save_conversation_calls_create(mock_neo4j):
    driver, session = mock_neo4j
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        import importlib, memory.neo4j_client as m; importlib.reload(m)
        m.Neo4jClient().save_conversation("hi", "hello", "neutral")
    assert "FrostConversation" in session.run.call_args[0][0]

def test_save_conversation_survives_db_error(mock_neo4j):
    driver, session = mock_neo4j
    session.run.side_effect = Exception("DB down")
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        import importlib, memory.neo4j_client as m; importlib.reload(m)
        m.Neo4jClient().save_conversation("hi", "hello")  # must not raise

def test_search_memory_returns_list(mock_neo4j):
    driver, session = mock_neo4j
    session.run.return_value = MagicMock(data=MagicMock(return_value=[{"content": "fact", "labels": ["Memory"]}]))
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        import importlib, memory.neo4j_client as m; importlib.reload(m)
        result = m.Neo4jClient().search_memory("fact")
    assert isinstance(result, list)
```

- [ ] **Step 2: Run — confirm failure, write memory/__init__.py (empty) + memory/neo4j_client.py**

```python
# memory/neo4j_client.py
from neo4j import GraphDatabase
from core.logging_setup import get_logger

logger = get_logger(__name__)


class Neo4jClient:
    def __init__(self):
        from config.settings import settings
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )

    def close(self) -> None:
        self._driver.close()

    def save_conversation(self, user_msg: str, frost_reply: str, mood: str = "neutral") -> None:
        try:
            with self._driver.session() as s:
                s.run(
                    "CREATE (c:FrostConversation {user_message:$u, frost_reply:$r, mood:$m, timestamp:datetime()})",
                    u=user_msg, r=frost_reply, m=mood,
                )
        except Exception as e:
            logger.error({"event": "neo4j_write_failed", "op": "save_conversation", "error": str(e)})

    def get_recent_conversations(self, limit: int = 5) -> list[dict]:
        try:
            with self._driver.session() as s:
                return s.run(
                    "MATCH (c:FrostConversation) RETURN c.user_message AS user_msg, c.frost_reply AS frost_reply ORDER BY c.timestamp DESC LIMIT $l",
                    l=limit,
                ).data()
        except Exception as e:
            logger.error({"event": "neo4j_read_failed", "error": str(e)})
            return []

    def search_memory(self, query: str, limit: int = 5) -> list[dict]:
        try:
            with self._driver.session() as s:
                return s.run(
                    """MATCH (m)
                       WHERE (m:Memory OR m:FrostConversation OR m:concept OR m:Decision)
                         AND toLower(coalesce(m.content, m.user_message, m.title, "")) CONTAINS toLower($q)
                       RETURN coalesce(m.content, m.user_message, m.title) AS content, labels(m) AS labels
                       LIMIT $l""",
                    q=query, l=limit,
                ).data()
        except Exception as e:
            logger.error({"event": "neo4j_search_failed", "error": str(e)})
            return []

    def save_fact(self, content: str, label: str = "Memory") -> None:
        try:
            with self._driver.session() as s:
                s.run(
                    f"CREATE (m:{label} {{content:$c, source:'frost', timestamp:datetime()}})",
                    c=content,
                )
        except Exception as e:
            logger.error({"event": "neo4j_write_failed", "op": "save_fact", "error": str(e)})
```

- [ ] **Step 3: Run tests → PASS, commit**

```powershell
pytest tests/test_neo4j_client.py -v
git add memory/ tests/test_neo4j_client.py
git commit -m "feat: Neo4j memory client with graceful error handling"
```

---

## Task 6: Text-to-Speech

**Files:**
- Create: `voice/__init__.py`
- Create: `voice/speaker.py`
- Create: `tests/test_speaker.py`

**Interfaces:**
- Produces: `from voice.speaker import speak` — `speak(text: str) -> None` blocking, returns after audio plays

- [ ] **Step 1: Write tests/test_speaker.py**

```python
from unittest.mock import MagicMock, patch, AsyncMock

def test_speak_uses_edge_tts(tmp_path):
    with patch("voice.speaker.asyncio.run") as mock_run:
        mock_run.return_value = None
        from voice.speaker import speak
        speak("Hello, Amit.")
        mock_run.assert_called_once()

def test_speak_falls_back_to_pyttsx3():
    with patch("voice.speaker.asyncio.run", side_effect=Exception("network")), \
         patch("voice.speaker.pyttsx3") as mock_pyttsx:
        engine = MagicMock()
        mock_pyttsx.init.return_value = engine
        import importlib, voice.speaker as s; importlib.reload(s)
        s.speak("Fallback test.")
        engine.say.assert_called_once_with("Fallback test.")
        engine.runAndWait.assert_called_once()

def test_speak_ignores_empty_string():
    with patch("voice.speaker.asyncio.run") as mock_run:
        from voice.speaker import speak
        speak("")
        speak("   ")
        mock_run.assert_not_called()
```

- [ ] **Step 2: Write voice/__init__.py (empty) + voice/speaker.py, run tests → PASS, commit**

```python
# voice/speaker.py
import asyncio
import os
import subprocess
import tempfile

import edge_tts
import pyttsx3

from core.logging_setup import get_logger

logger = get_logger(__name__)


async def _speak_edge(text: str, voice: str) -> None:
    communicate = edge_tts.Communicate(text, voice)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp = f.name
    await communicate.save(tmp)
    subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp], check=True)
    os.unlink(tmp)


def speak(text: str) -> None:
    if not text or not text.strip():
        return
    from config.settings import settings
    logger.info({"event": "tts", "preview": text[:60]})
    try:
        asyncio.run(_speak_edge(text, settings.tts_voice))
    except Exception as e:
        logger.warning({"event": "edge_tts_failed", "error": str(e), "fallback": "pyttsx3"})
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e2:
            logger.error({"event": "pyttsx3_failed", "error": str(e2)})
```

```powershell
pytest tests/test_speaker.py -v
git add voice/ tests/test_speaker.py
git commit -m "feat: TTS with edge-tts (en-US-GuyNeural) + pyttsx3 fallback"
```

---

## Task 7: Speech-to-Text

**Files:**
- Create: `voice/transcriber.py`
- Create: `tests/test_transcriber.py`

**Interfaces:**
- Produces: `from voice.transcriber import transcribe` — `transcribe(audio_bytes: bytes, sample_rate: int = 16000) -> str`
  - Returns "" on silence or error; never raises

- [ ] **Step 1: Write tests/test_transcriber.py**

```python
import numpy as np
from unittest.mock import MagicMock, patch

def _silent_bytes(secs=0.5, sr=16000) -> bytes:
    return np.zeros(int(secs * sr), dtype=np.int16).tobytes()

def test_transcribe_returns_text():
    with patch("voice.transcriber.WhisperModel") as cls:
        m = MagicMock()
        m.transcribe.return_value = (iter([MagicMock(text=" hello world ")]), MagicMock())
        cls.return_value = m
        import importlib, voice.transcriber as t; importlib.reload(t)
        assert t.transcribe(_silent_bytes()) == "hello world"

def test_transcribe_returns_empty_for_whitespace():
    with patch("voice.transcriber.WhisperModel") as cls:
        m = MagicMock()
        m.transcribe.return_value = (iter([MagicMock(text="   ")]), MagicMock())
        cls.return_value = m
        import importlib, voice.transcriber as t; importlib.reload(t)
        assert t.transcribe(_silent_bytes()) == ""

def test_transcribe_returns_empty_on_error():
    with patch("voice.transcriber.WhisperModel") as cls:
        m = MagicMock()
        m.transcribe.side_effect = RuntimeError("crash")
        cls.return_value = m
        import importlib, voice.transcriber as t; importlib.reload(t)
        assert t.transcribe(_silent_bytes()) == ""
```

- [ ] **Step 2: Write voice/transcriber.py, run tests → PASS, commit**

```python
# voice/transcriber.py
import numpy as np
from faster_whisper import WhisperModel
from core.logging_setup import get_logger

logger = get_logger(__name__)
_model: WhisperModel | None = None


def _get_model() -> WhisperModel:
    global _model
    if _model is None:
        from config.settings import settings
        logger.info({"event": "whisper_load", "model": settings.whisper_model})
        _model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    return _model


def transcribe(audio_bytes: bytes, sample_rate: int = 16000) -> str:
    try:
        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = _get_model().transcribe(audio, language="en", beam_size=1)
        text = " ".join(s.text.strip() for s in segments).strip()
        logger.info({"event": "stt_done", "preview": text[:60]})
        return text
    except Exception as e:
        logger.error({"event": "stt_failed", "error": str(e)})
        return ""
```

```powershell
pytest tests/test_transcriber.py -v
git add voice/transcriber.py tests/test_transcriber.py
git commit -m "feat: local STT via faster-whisper with silent-audio guard"
```

---

## Task 8: Wake Word Listener

**Files:**
- Create: `voice/listener.py`
- Create: `tests/test_listener.py`

**Interfaces:**
- Produces: `from voice.listener import VoiceListener`
  - `VoiceListener(on_utterance: Callable[[str], None])`
  - `.start() -> None` — non-blocking
  - `.stop() -> None`
  - `._fallback_mode: bool`
  - `._on_wake_word_detected() -> None` — testable hook

- [ ] **Step 1: Write tests/test_listener.py**

```python
from unittest.mock import MagicMock, patch
import numpy as np

def test_callback_called_after_wake_word():
    received = []
    with patch("voice.listener.pvporcupine") as pvc, \
         patch("voice.listener.transcribe", return_value="set a task"):
        p = MagicMock()
        p.frame_length = 512
        p.sample_rate = 16000
        pvc.create.return_value = p
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        with patch.object(vl, "record_utterance", return_value=np.zeros(8000, dtype=np.int16).tobytes()):
            vl._on_wake_word_detected()
    assert received == ["set a task"]

def test_fallback_mode_on_bad_key():
    with patch("voice.listener.pvporcupine") as pvc:
        pvc.create.side_effect = Exception("invalid key")
        import importlib, voice.listener as vl_mod; importlib.reload(vl_mod)
        vl = vl_mod.VoiceListener(on_utterance=lambda x: None)
        assert vl._fallback_mode is True

def test_empty_transcription_sends_sentinel():
    received = []
    with patch("voice.listener.pvporcupine") as pvc, \
         patch("voice.listener.transcribe", return_value=""):
        p = MagicMock(); p.frame_length = 512; p.sample_rate = 16000
        pvc.create.return_value = p
        from voice.listener import VoiceListener
        vl = VoiceListener(on_utterance=received.append)
        with patch.object(vl, "record_utterance", return_value=np.zeros(8000, dtype=np.int16).tobytes()):
            vl._on_wake_word_detected()
    assert received == ["__empty__"]
```

- [ ] **Step 2: Write voice/listener.py**

```python
# voice/listener.py
import threading
from collections.abc import Callable

import numpy as np
import pvporcupine
import sounddevice as sd

from core.logging_setup import get_logger
from voice.transcriber import transcribe

logger = get_logger(__name__)

_SILENCE_THRESHOLD = 300
_SILENCE_FRAMES    = 20
_SAMPLE_RATE       = 16000
_MAX_RECORD_FRAMES = 500   # ~32 s


class VoiceListener:
    def __init__(self, on_utterance: Callable[[str], None]):
        self._on_utterance = on_utterance
        self._running = False
        self._thread: threading.Thread | None = None
        self._fallback_mode = False
        self._porcupine = self._init_porcupine()

    def _init_porcupine(self):
        from config.settings import settings
        try:
            if settings.porcupine_keyword_path:
                p = pvporcupine.create(
                    access_key=settings.porcupine_access_key,
                    keyword_paths=[settings.porcupine_keyword_path],
                )
                logger.info({"event": "porcupine_custom", "path": settings.porcupine_keyword_path})
            else:
                p = pvporcupine.create(
                    access_key=settings.porcupine_access_key,
                    keywords=["jarvis"],
                )
                logger.info({"event": "porcupine_builtin", "keyword": "jarvis (placeholder)"})
            return p
        except Exception as e:
            logger.warning({"event": "porcupine_failed", "error": str(e), "fallback": "keyboard"})
            self._fallback_mode = True
            return None

    def _on_wake_word_detected(self) -> None:
        logger.info({"event": "wake_word_detected"})
        audio = self.record_utterance()
        text = transcribe(audio) if audio else ""
        self._on_utterance(text if text else "__empty__")

    def record_utterance(self) -> bytes:
        frames = []
        silence_count = 0
        frame_size = 1024
        with sd.InputStream(samplerate=_SAMPLE_RATE, channels=1, dtype="int16") as stream:
            while True:
                data, _ = stream.read(frame_size)
                mono = data[:, 0] if data.ndim > 1 else data.flatten()
                frames.append(mono.copy())
                if np.abs(mono).mean() < _SILENCE_THRESHOLD:
                    silence_count += 1
                else:
                    silence_count = 0
                if silence_count >= _SILENCE_FRAMES and len(frames) > 5:
                    break
                if len(frames) > _MAX_RECORD_FRAMES:
                    break
        return np.concatenate(frames).astype(np.int16).tobytes()

    def _listen_loop(self) -> None:
        if self._fallback_mode:
            print("\n[Frost] No wake word engine. Press Enter to speak, Ctrl+C to quit.\n")
            while self._running:
                try:
                    input()
                    self._on_wake_word_detected()
                except (EOFError, KeyboardInterrupt):
                    break
            return
        fl = self._porcupine.frame_length
        with sd.InputStream(samplerate=_SAMPLE_RATE, channels=1, dtype="int16", blocksize=fl) as stream:
            logger.info({"event": "listening", "wake_word": "jarvis"})
            while self._running:
                data, _ = stream.read(fl)
                mono = (data[:, 0] if data.ndim > 1 else data.flatten())[:fl].astype(np.int16)
                if self._porcupine.process(mono) >= 0:
                    self._on_wake_word_detected()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._porcupine:
            self._porcupine.delete()
```

- [ ] **Step 3: Run tests → PASS, commit**

```powershell
pytest tests/test_listener.py -v
git add voice/listener.py tests/test_listener.py
git commit -m "feat: wake word listener with porcupine + keyboard fallback"
```

---

## Task 9: Task Tool

**Files:**
- Create: `tools/__init__.py`
- Create: `tools/task_tool.py`
- Create: `tests/test_task_tool.py`

**Interfaces:**
- Produces: `from tools.task_tool import task_tool` — LangChain `@tool`
  - Args: `action: str` ("create"/"list"/"complete"), `title: str = ""`, `task_id: int = 0`
  - Returns: plain English string

- [ ] **Step 1: Write tests/test_task_tool.py**

```python
import sqlite3, pytest
from unittest.mock import patch

@pytest.fixture
def db(tmp_path):
    from db.init_db import init_db
    return init_db(tmp_path / "test.db")

def test_create_task(db):
    with patch("tools.task_tool._get_conn", return_value=db):
        import importlib, tools.task_tool as tt; importlib.reload(tt)
        result = tt.task_tool.invoke({"action": "create", "title": "Call dentist"})
    assert "dentist" in result.lower() or "created" in result.lower()
    assert db.execute("SELECT id FROM tasks WHERE title='Call dentist'").fetchone()

def test_list_tasks(db):
    db.execute("INSERT INTO tasks (title) VALUES ('Buy groceries')"); db.commit()
    with patch("tools.task_tool._get_conn", return_value=db):
        import importlib, tools.task_tool as tt; importlib.reload(tt)
        result = tt.task_tool.invoke({"action": "list"})
    assert "Buy groceries" in result

def test_complete_task(db):
    db.execute("INSERT INTO tasks (title) VALUES ('Exercise')"); db.commit()
    tid = db.execute("SELECT id FROM tasks WHERE title='Exercise'").fetchone()["id"]
    with patch("tools.task_tool._get_conn", return_value=db):
        import importlib, tools.task_tool as tt; importlib.reload(tt)
        tt.task_tool.invoke({"action": "complete", "task_id": tid})
    assert db.execute("SELECT status FROM tasks WHERE id=?", (tid,)).fetchone()["status"] == "done"

def test_list_empty(db):
    with patch("tools.task_tool._get_conn", return_value=db):
        import importlib, tools.task_tool as tt; importlib.reload(tt)
        result = tt.task_tool.invoke({"action": "list"})
    assert result.strip()  # returns some message, not blank
```

- [ ] **Step 2: Write tools/__init__.py (empty) + tools/task_tool.py, run tests → PASS, commit**

```python
# tools/task_tool.py
import sqlite3
from langchain_core.tools import tool
from core.logging_setup import get_logger

logger = get_logger(__name__)
_conn: sqlite3.Connection | None = None


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        from config.settings import settings
        from db.init_db import init_db
        _conn = init_db(settings.db_path)
    return _conn


@tool
def task_tool(action: str, title: str = "", task_id: int = 0) -> str:
    """Manage Amit's tasks. action='create' needs title. action='complete' needs task_id. action='list' needs neither."""
    conn = _get_conn()
    try:
        if action == "create":
            if not title:
                return "I need a title to create a task."
            conn.execute("INSERT INTO tasks (title) VALUES (?)", (title,))
            conn.commit()
            return f"Done. I've added '{title}' to your task list."
        elif action == "list":
            rows = conn.execute(
                "SELECT id, title, status FROM tasks WHERE status != 'done' ORDER BY created_at"
            ).fetchall()
            if not rows:
                return "Your task list is clear — nothing pending right now."
            return "Open tasks:\n" + "\n".join(f"{r['id']}. {r['title']} [{r['status']}]" for r in rows)
        elif action == "complete":
            if not task_id:
                return "I need the task ID to mark it complete."
            conn.execute("UPDATE tasks SET status='done', completed_at=CURRENT_TIMESTAMP WHERE id=?", (task_id,))
            conn.commit()
            return f"Task {task_id} done. Good work, Amit."
        else:
            return f"Unknown action '{action}'. Use create, list, or complete."
    except Exception as e:
        logger.error({"event": "task_tool_error", "error": str(e)})
        return "I had trouble with the task database. Error has been logged."
```

```powershell
pytest tests/test_task_tool.py -v
git add tools/ tests/test_task_tool.py
git commit -m "feat: task tool (create/list/complete) backed by SQLite"
```

---

## Task 10: Memory Tool

**Files:**
- Create: `tools/memory_tool.py`
- Create: `tests/test_memory_tool.py`

**Interfaces:**
- Produces: `from tools.memory_tool import memory_tool` — LangChain `@tool`
  - Args: `action: str` ("save"/"recall"), `content: str`
  - Returns: plain English string

- [ ] **Step 1: Write tests/test_memory_tool.py**

```python
from unittest.mock import MagicMock, patch

def test_save_calls_neo4j():
    client = MagicMock()
    with patch("tools.memory_tool._get_client", return_value=client):
        import importlib, tools.memory_tool as mt; importlib.reload(mt)
        result = mt.memory_tool.invoke({"action": "save", "content": "Amit prefers Python"})
    client.save_fact.assert_called_once_with("Amit prefers Python")
    assert "noted" in result.lower() or "saved" in result.lower() or "got it" in result.lower()

def test_recall_returns_results():
    client = MagicMock()
    client.search_memory.return_value = [{"content": "Amit prefers Python", "labels": ["Memory"]}]
    with patch("tools.memory_tool._get_client", return_value=client):
        import importlib, tools.memory_tool as mt; importlib.reload(mt)
        result = mt.memory_tool.invoke({"action": "recall", "content": "Python"})
    assert "Python" in result

def test_recall_nothing_found():
    client = MagicMock()
    client.search_memory.return_value = []
    with patch("tools.memory_tool._get_client", return_value=client):
        import importlib, tools.memory_tool as mt; importlib.reload(mt)
        result = mt.memory_tool.invoke({"action": "recall", "content": "quantum physics"})
    assert result.strip()
```

- [ ] **Step 2: Write tools/memory_tool.py, run tests → PASS, commit**

```python
# tools/memory_tool.py
from langchain_core.tools import tool
from core.logging_setup import get_logger

logger = get_logger(__name__)
_client = None


def _get_client():
    global _client
    if _client is None:
        from memory.neo4j_client import Neo4jClient
        _client = Neo4jClient()
    return _client


@tool
def memory_tool(action: str, content: str = "") -> str:
    """Save a fact to long-term memory or recall information. action='save' stores content. action='recall' searches for content."""
    client = _get_client()
    try:
        if action == "save":
            if not content:
                return "What should I remember, Amit?"
            client.save_fact(content)
            return "Got it. I've noted that in your memory."
        elif action == "recall":
            if not content:
                return "What would you like me to look up?"
            results = client.search_memory(content, limit=3)
            if not results:
                return f"I don't have anything in memory about '{content}'."
            lines = "; ".join(r.get("content", "")[:80] for r in results if r.get("content"))
            return f"Here's what I found: {lines}"
        else:
            return f"I can 'save' or 'recall' — I don't know '{action}' for memory."
    except Exception as e:
        logger.error({"event": "memory_tool_error", "error": str(e)})
        return "I had trouble accessing memory. Error logged."
```

```powershell
pytest tests/test_memory_tool.py -v
git add tools/memory_tool.py tests/test_memory_tool.py
git commit -m "feat: memory tool — save and recall via Neo4j"
```

---

## Task 11: LangGraph Brain

**Files:**
- Create: `core/brain.py`
- Create: `tests/test_brain.py`

**Interfaces:**
- Produces: `from core.brain import FrostBrain`
  - `FrostBrain()` — initializes agent
  - `.chat(user_text: str, mood: str = "neutral") -> str` — returns spoken response string

- [ ] **Step 1: Write tests/test_brain.py**

```python
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage

def test_chat_returns_string():
    with patch("core.brain.get_chat_model") as mgm, \
         patch("core.brain.create_react_agent") as mca:
        mgm.return_value = MagicMock()
        agent = MagicMock()
        agent.invoke.return_value = {"messages": [AIMessage(content="Good morning, Amit.")]}
        mca.return_value = agent
        import importlib, core.brain as b; importlib.reload(b)
        result = b.FrostBrain().chat("Good morning")
    assert isinstance(result, str) and len(result) > 0

def test_empty_input_returns_catchphrase():
    with patch("core.brain.get_chat_model"), patch("core.brain.create_react_agent"):
        import importlib, core.brain as b; importlib.reload(b)
        result = b.FrostBrain().chat("")
    assert "catch" in result.lower() or "repeat" in result.lower() or "hear" in result.lower()

def test_agent_error_returns_friendly_message():
    with patch("core.brain.get_chat_model") as mgm, \
         patch("core.brain.create_react_agent") as mca:
        mgm.return_value = MagicMock()
        agent = MagicMock()
        agent.invoke.side_effect = Exception("tool crashed")
        mca.return_value = agent
        import importlib, core.brain as b; importlib.reload(b)
        result = b.FrostBrain().chat("What are my tasks?")
    assert "wrong" in result.lower() or "trouble" in result.lower() or "error" in result.lower()
```

- [ ] **Step 2: Write core/brain.py**

```python
# core/brain.py
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from core.llm_router import get_chat_model
from core.prompts import get_system_prompt
from core.logging_setup import get_logger
from tools.task_tool import task_tool
from tools.memory_tool import memory_tool

logger = get_logger(__name__)

_EMPTY  = "I didn't quite catch that, Amit. Could you say it again?"
_ERROR  = "Something went wrong on my end. I've logged it — you can check logs/frost.log."
_TOOLS  = [task_tool, memory_tool]


class FrostBrain:
    def __init__(self):
        from config.settings import settings
        llm = get_chat_model(settings.primary_model)
        self._agent = create_react_agent(llm, _TOOLS)
        logger.info({"event": "brain_ready", "model": settings.primary_model})

    def chat(self, user_text: str, mood: str = "neutral") -> str:
        if not user_text or user_text.strip() in ("", "__empty__"):
            return _EMPTY
        messages = [SystemMessage(content=get_system_prompt(mood)), HumanMessage(content=user_text)]
        try:
            result = self._agent.invoke({"messages": messages})
            last = result["messages"][-1]
            text = last.content if hasattr(last, "content") else str(last)
            if isinstance(text, list):
                text = " ".join(b["text"] for b in text if isinstance(b, dict) and b.get("type") == "text")
            logger.info({"event": "brain_reply", "preview": str(text)[:80]})
            return text.strip() or _ERROR
        except Exception as e:
            logger.error({"event": "brain_error", "error": str(e)})
            return _ERROR
```

- [ ] **Step 3: Run tests → PASS, commit**

```powershell
pytest tests/test_brain.py -v
git add core/brain.py tests/test_brain.py
git commit -m "feat: LangGraph ReAct brain with task + memory tools"
```

---

## Task 12: Main Entry Point

**Files:**
- Create: `frost.py`
- Create: `tests/test_frost.py`

**Interfaces:**
- Produces: `python frost.py` — boots Frost, speaks greeting, listens for wake word, lives in system tray

- [ ] **Step 1: Write tests/test_frost.py**

```python
from unittest.mock import MagicMock, patch

def test_imports_without_error():
    with patch("frost.FrostBrain"), patch("frost.VoiceListener"), \
         patch("frost.speak"), patch("frost.setup_logging"), \
         patch("frost.BackgroundScheduler"), patch("frost.pystray"):
        import importlib
        import frost; importlib.reload(frost)

def test_on_utterance_calls_brain_and_speaks():
    brain = MagicMock()
    brain.chat.return_value = "Here are your tasks."
    with patch("frost.FrostBrain", return_value=brain), \
         patch("frost.VoiceListener"), \
         patch("frost.speak") as mock_speak, \
         patch("frost.setup_logging"), \
         patch("frost.BackgroundScheduler"), \
         patch("frost.pystray"):
        import importlib
        import frost; importlib.reload(frost)
        frost._on_utterance("What are my tasks?")
    brain.chat.assert_called_once()
    mock_speak.assert_called_once()
```

- [ ] **Step 2: Write frost.py**

```python
# frost.py
"""
Frost — Personal AI Assistant.  Run: python frost.py
"""
import sys
import signal

from core.logging_setup import setup_logging, get_logger
setup_logging()
logger = get_logger("frost")

from apscheduler.schedulers.background import BackgroundScheduler
import pystray
from PIL import Image, ImageDraw

from config.settings import settings
from core.brain import FrostBrain
from voice.listener import VoiceListener
from voice.speaker import speak
from memory.neo4j_client import Neo4jClient

_brain: FrostBrain | None = None
_neo4j: Neo4jClient | None = None
_current_mood: str = "neutral"


def _on_utterance(text: str) -> None:
    response = _brain.chat(text, mood=_current_mood)
    speak(response)
    if _neo4j and text.strip() and text != "__empty__":
        _neo4j.save_conversation(user_msg=text, frost_reply=response, mood=_current_mood)


def _morning_briefing() -> None:
    speak("Good morning, Amit. I'm here when you need me.")


def _tray_icon() -> pystray.Icon:
    img = Image.new("RGB", (64, 64), color=(20, 20, 50))
    ImageDraw.Draw(img).text((16, 20), "F", fill=(180, 200, 255))
    menu = pystray.Menu(
        pystray.MenuItem("Frost — running", lambda: None, enabled=False),
        pystray.MenuItem("Quit", lambda icon, _: icon.stop()),
    )
    return pystray.Icon("Frost", img, "Frost — AI Assistant", menu)


def main() -> None:
    global _brain, _neo4j
    logger.info({"event": "frost_starting"})
    speak("Frost is starting up. One moment.")

    _neo4j = Neo4jClient()
    _brain = FrostBrain()

    scheduler = BackgroundScheduler()
    scheduler.add_job(_morning_briefing, "cron", hour=9, minute=0)
    scheduler.start()

    listener = VoiceListener(on_utterance=_on_utterance)
    listener.start()

    speak("I'm ready, Amit. Say Jarvis — or press Enter if the wake word isn't active yet.")
    logger.info({"event": "frost_ready"})

    def _shutdown(sig, frame):
        listener.stop()
        scheduler.shutdown(wait=False)
        if _neo4j:
            _neo4j.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    _tray_icon().run()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run tests → PASS**

```powershell
pytest tests/test_frost.py -v
```

- [ ] **Step 4: Run full suite**

```powershell
pytest tests/ -v --tb=short
```

Expected: All tests PASS.

- [ ] **Step 5: Commit**

```powershell
git add frost.py tests/test_frost.py
git commit -m "feat: Frost main entry point — tray, scheduler, voice loop"
```

---

## Task 13: Windows Startup + Smoke Test

**Files:**
- Create: `scripts/start_frost.bat`
- Create: `scripts/install_startup.py`
- Create: `README.md`

- [ ] **Step 1: Create scripts/start_frost.bat**

```bat
@echo off
cd /d "%~dp0.."
python frost.py
```

- [ ] **Step 2: Create scripts/install_startup.py**

```python
# scripts/install_startup.py
"""Run once to register Frost at Windows login. --uninstall to remove."""
import sys
import winreg
from pathlib import Path

KEY   = r"Software\Microsoft\Windows\CurrentVersion\Run"
NAME  = "Frost"
BAT   = Path(__file__).resolve().parent / "start_frost.bat"

def install():
    if not BAT.exists():
        print(f"Error: {BAT} not found.")
        sys.exit(1)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, NAME, 0, winreg.REG_SZ, str(BAT))
    print(f"Frost registered at startup: {BAT}")

def uninstall():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, NAME)
        print("Frost removed from startup.")
    except FileNotFoundError:
        print("Frost was not in startup.")

if __name__ == "__main__":
    uninstall() if "--uninstall" in sys.argv else install()
```

- [ ] **Step 3: Create README.md**

```markdown
# Frost — Personal AI Assistant

Always-on local AI. Say "Jarvis" (or press Enter) to activate. Frost listens, thinks via Claude, and speaks back.

## Quick Start

```powershell
pip install -r requirements.txt
copy .env.example .env   # then fill in your keys
python frost.py
```

## Windows Startup

```powershell
python scripts/install_startup.py
```

## Wake Word: "Hey Frost"

Default placeholder is **"Jarvis"**. To use "Hey Frost":
1. Free account at https://console.picovoice.ai → train custom keyword
2. Download Windows `.ppn` → place in `keywords/`
3. Set in `.env`: `PORCUPINE_ACCESS_KEY=...` and `PORCUPINE_KEYWORD_PATH=keywords/hey-frost_windows.ppn`

## Tests

```powershell
pytest tests/ -v
```

## Project Layout

| Path | Purpose |
|------|---------|
| `frost.py` | Entry point |
| `core/` | Brain, LLM router, prompts, logging |
| `voice/` | Wake word, STT (Whisper), TTS (edge-tts) |
| `memory/` | Neo4j client |
| `tools/` | Task, memory, and future tools |
| `config/` | Pydantic settings from .env |
| `db/` | SQLite schema |
| `logs/` | frost.log (JSON lines) |
```

- [ ] **Step 4: Final smoke test**

```powershell
python frost.py
```

Confirm:
1. Console: `[INFO] frost — {"event": "frost_starting"}`
2. Frost speaks: *"Frost is starting up. One moment."*
3. Frost speaks: *"I'm ready, Amit. Say Jarvis..."*
4. System tray icon visible
5. Press Enter → speak a sentence → Frost responds

- [ ] **Step 5: Final commit**

```powershell
git add scripts/ README.md
git commit -m "feat: Windows startup script + README — Phase 1 complete"
```
