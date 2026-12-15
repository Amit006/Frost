# Frost

Frost is Amit's personal, voice-first AI assistant. It runs locally on Windows, listens for the wake word "Frost," and can act on tasks, memory, email, apps, content planning, system power, and more — all through natural speech.

## What Frost can do today

- **Hold a conversation** — wake-word detection ("Frost" / "Hey Frost") followed by a 30-second no-wake-word conversation window, powered by Claude via `core/brain_v2.py`.
- **Manage tasks** — add, list, and complete to-dos.
- **Remember things** — long-term memory in Neo4j, plus emotional/media recall for specific people.
- **Read and send email** — Gmail integration (OAuth2).
- **Launch apps and URLs** — Chrome, VS Code, Notion, Teams, Notepad++, and more.
- **Plan content** — track Instagram/YouTube/LinkedIn ideas and video editing status.
- **Control the PC** — shutdown, restart, sleep, lock, or cancel a pending shutdown.
- **Answer time, weather, and news questions** — current date/time, live weather (auto-detects your location, no API key needed), and recent headlines.
- **Search the public web** — current information, links, and sources with a no-key fallback, plus optional Tavily search.
- **Search Hugging Face** — find public AI models and datasets with downloads and popularity metadata.
- **Check presence via webcam** — Frost can look through the camera to see whether you're alone instead of asking.
- **Watch over the house** — multi-camera monitoring for outdoor motion, pet tracking, and kitchen activity, with spoken alerts for real security events.
- **Read your mood** — webcam-based mood detection adjusts Frost's tone (calmer when you seem stressed, warmer when you seem upbeat).

## Architecture

```
frost.py                 Entry point — wires everything together and runs the main loop
voice/
  listener.py            Continuous wake-word + conversation-mode voice capture (faster-whisper on GPU)
  transcriber.py         Shared transcription model
  speaker.py             Text-to-speech (edge-tts, falls back to pyttsx3)
core/
  brain_v2.py            Tool-calling conversational agent (Claude via langchain)
  llm_router.py          Picks fast vs. smart model per query
  prompts.py             System prompt and personality
vision/
  mood_detector.py       Webcam emotion detection (DeepFace)
  camera_monitor.py      Multi-camera motion/pet/security monitoring (YOLO)
tools/                   One file per tool Frost can call (tasks, memory, email, power, weather, news, time, presence, ...)
config/settings.py       All configuration, loaded from .env
```

## Setup

1. **Python environment**
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Environment variables** — create a `.env` file in the project root:
   ```
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USER=neo4j
   NEO4J_PASSWORD=your-password
   ANTHROPIC_API_KEY=your-key
   TAVILY_API_KEY=your-key          # optional, powers the news tool
   ```
   See `config/settings.py` for the full list of settings and their defaults.

3. **Gmail access** (optional, for email tools) — follow the setup notes at the top of `tools/email_tool.py` to create `credentials.json`; Frost creates `token.json` automatically on first authorization.

4. **Cameras** (optional, for home monitoring) — set `CAMERA_FEEDS` as `name:source` pairs, e.g.:
   ```
   CAMERA_FEEDS=outside:rtsp://192.168.1.10/stream,kitchen:0
   ```

## Memory search and tags

Frost searches one Neo4j full-text index, `frost_memory_search`, that covers its own conversations and facts and the memories Claude saves through the MCP memory server (`name`, `type`, `observations`). Results are ranked, short words are matched loosely to forgive speech-to-text slips, and if the index is missing Frost falls back to a plain keyword scan.

Every node Frost writes gets 1 to 3 lowercase `tags` from a fixed list in `memory/tags.py`: job-search, interview, learning, genai, cert, dsa, instagram-ai, undifinedz, frost, english, decision, task, email, linkedin, video-editing. Ask Frost for "memories tagged dsa" and it uses the `memory_by_tag` tool.

To tag the nodes already in your graph and create the index (run from the Frost folder, with Neo4j running):

```
python scripts/backtag_memory.py                 # dry run: shows what would change, writes nothing
python scripts/backtag_memory.py --apply         # writes tags + search_text and creates the index
python scripts/backtag_memory.py --create-index  # only create the index
```

Re-run `--apply` now and then so new memories saved by Claude get tags too. It skips nodes that haven't changed.

## Local file search

Frost can search your own files and read the one you have open. Everything is indexed on your machine; only the passages Frost picks for an answer are sent to Claude.

- **search_my_files**: hybrid retrieval. Files are chunked (code-aware for source files) and stored twice: as local embeddings in FAISS (`all-MiniLM-L6-v2` by default) and as BM25 keywords. The two rankings are merged with reciprocal rank fusion, so exact names and loose paraphrases both match. Results include the file path and line numbers.
- **reindex_my_files**: incremental. A SQLite manifest in `db/faiss_index/` tracks size, modified time and a hash for each file, so only new or changed files are embedded again. Deleted files are dropped.
- **read_current_file**: reads the file in the foreground window. It works for VS Code and Cursor (title resolved through the editor's workspace list), editors that show the full path in the title (Notepad++), the selected item in File Explorer, and PDF viewers when the file is already in the index.

Only folders listed in `FILE_SEARCH_ROOTS` are indexed. `.env` files, keys and certificates, credential and token JSON files, password manager exports, `node_modules`, virtual environments, `.git` and other hidden folders are always skipped, and so is anything over `FILE_SEARCH_MAX_MB`.

```
FILE_SEARCH_ROOTS=C:\Users\you\Documents;C:\Users\you\Notes
python scripts/index_files.py                      # build or refresh the index
python scripts/index_files.py --search "retry policy"
```

Or just say "Frost, reindex my files", then "Frost, which of my notes mention LangGraph checkpoints?" or "Frost, what does this file say about retries?"

## Running

```
python frost.py
```

Or use `scripts/start_frost.bat`. `scripts/install_startup.py` registers Frost to start automatically with Windows.

## Testing

```
python -m pytest
```

## Voice commands

- Say **"Frost"** or **"Hey Frost"** followed by your request to wake it up.
- After Frost replies, you have ~30 seconds to keep talking without repeating the wake word.
- Say **"system power, cancel"** (or similar) to abort a pending shutdown/restart.
