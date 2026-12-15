"""LangGraph-powered brain with full tool suite.

Replaces core/brain.py for Phase 2+. Uses create_react_agent so the LLM
can call any registered tool and loop until it has a final answer.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from config.settings import settings
from core.llm_router import get_chat_model, get_model_for_query
from core.prompts import get_system_prompt
from core.logging_setup import get_logger
from tools.task_tool import TaskTool
from tools.memory_tool import MemoryTool
from tools.app_launcher import AppLauncher
from tools.emotional_memory_tool import EmotionalMemoryTool
from tools.content_tool import ContentTool
from tools.video_tracker import VideoTracker
from tools.email_tool import EmailTool
from tools.power_tool import PowerTool
from tools.time_tool import TimeTool
from tools.weather_tool import WeatherTool
from tools.news_tool import NewsTool
from tools.presence_tool import PresenceTool
from tools.web_search_tool import WebSearchTool
from tools.huggingface_tool import HuggingFaceTool
from tools.file_search_tool import FileSearchTool

logger = get_logger(__name__)

_FALLBACK = "I had a brief lapse. Could you say that again?"
_HISTORY_LIMIT = 20


class BrainV2:
    def __init__(self):
        self._fast_model = get_chat_model(settings.fast_model)
        self._smart_model = get_chat_model(settings.smart_model)
        self._task_tool = TaskTool()
        self._memory_tool = MemoryTool()
        self._app_launcher = AppLauncher()
        self._emotional_memory = EmotionalMemoryTool()
        self._content_tool = ContentTool()
        self._video_tracker = VideoTracker()
        self._email_tool = EmailTool()
        self._power_tool = PowerTool()
        self._time_tool = TimeTool()
        self._weather_tool = WeatherTool()
        self._news_tool = NewsTool()
        self._presence_tool = PresenceTool()
        self._web_search_tool = WebSearchTool()
        self._huggingface_tool = HuggingFaceTool()
        self._file_search_tool = FileSearchTool()
        self._history: list = []
        self._tools = self._build_tools()
        self._tool_map = {t.name: t for t in self._tools}

    def _build_tools(self):
        task_tool = self._task_tool
        memory_tool = self._memory_tool
        app_launcher = self._app_launcher
        emotional_memory = self._emotional_memory
        content_tool = self._content_tool
        video_tracker = self._video_tracker
        email_tool = self._email_tool
        power_tool = self._power_tool
        time_tool = self._time_tool
        weather_tool = self._weather_tool
        news_tool = self._news_tool
        presence_tool = self._presence_tool
        web_search_tool = self._web_search_tool
        huggingface_tool = self._huggingface_tool
        file_search_tool = self._file_search_tool

        @tool
        def add_task(title: str) -> str:
            """Add a new task to Amit's task list."""
            task_id = task_tool.add_task(title)
            return f"Task added: '{title}' (id: {task_id})"

        @tool
        def list_tasks() -> str:
            """List all pending tasks."""
            tasks = task_tool.list_tasks()
            if not tasks:
                return "No pending tasks."
            return "\n".join(f"- [{t['id'][:8]}] {t['title']}" for t in tasks)

        @tool
        def complete_task(task_id: str) -> str:
            """Mark a task as done by its id."""
            task_tool.complete_task(task_id)
            return f"Task {task_id[:8]} marked done."

        @tool
        def search_memory(query: str) -> str:
            """Search long-term memory in Neo4j for people, events, facts."""
            results = memory_tool.search(query)
            if not results:
                return "Nothing found in memory."
            return str(results[:5])

        @tool
        def memory_by_tag(tag: str) -> str:
            """List recent memories with one tag. Tags: job-search, interview, learning,
            genai, cert, dsa, instagram-ai, undifinedz, frost, english, decision, task,
            email, linkedin, video-editing."""
            results = memory_tool.search_by_tag(tag)
            if not results:
                return f"No memories tagged '{tag}'."
            return str(results[:10])

        @tool
        def remember(fact: str, kind: str = "Memory") -> str:
            """Save something Amit asks you to remember. kind is one of:
            Memory, Person, Event, Preference, Decision, Concept."""
            memory_tool.remember(kind, {"content": fact})
            return "Saved to memory."

        @tool
        def recall_person(name: str) -> str:
            """Recall memories and media files related to a person (e.g. 'Rima', 'Mom')."""
            result = emotional_memory.recall_person(name)
            nodes = result.get("neo4j", [])
            media = result.get("media", [])
            lines = [f"Found {len(nodes)} memory node(s) for {name}."]
            if media:
                lines.append(f"Media files ({len(media)}):")
                lines.extend(f"  {m}" for m in media[:10])
            return "\n".join(lines)

        @tool
        def launch_app(app_name: str) -> str:
            """Launch an application by name: vscode, chrome, notion, teams, notepad++, kimi, claude."""
            success = app_launcher.launch(app_name)
            return f"{'Launched' if success else 'Could not launch'}: {app_name}"

        @tool
        def open_url(url: str) -> str:
            """Open a URL in the default browser."""
            success = app_launcher.open_url(url)
            return f"{'Opened' if success else 'Failed to open'}: {url}"

        @tool
        def add_content_idea(platform: str, idea: str, channel: str = "") -> str:
            """Add a content idea for Instagram, YouTube, or LinkedIn."""
            item_id = content_tool.add_idea(platform=platform, idea=idea, channel=channel)
            return f"Content idea added for {platform}: '{idea}'"

        @tool
        def list_content_ideas(platform: str) -> str:
            """List pending content ideas for a platform (instagram/youtube/linkedin)."""
            ideas = content_tool.list_ideas(platform=platform)
            if not ideas:
                return f"No pending ideas for {platform}."
            return "\n".join(f"- [{i['id'][:8]}] {i['idea']}" for i in ideas)

        @tool
        def add_video(filename: str, status: str = "wip") -> str:
            """Track a video file. Status: wip | needs_rendering | rendering | done."""
            vid_id = video_tracker.add_video(filename, status=status)
            return f"Video tracked: {filename} [{status}]"

        @tool
        def list_videos(status: str = "wip") -> str:
            """List video files by status: wip | needs_rendering | rendering | done."""
            videos = video_tracker.list_videos(status=status)
            if not videos:
                return f"No videos with status '{status}'."
            return "\n".join(f"- [{v['id'][:8]}] {v['filename']}" for v in videos)

        @tool
        def read_emails(max_results: int = 5) -> str:
            """Read recent unread emails from Gmail."""
            emails = email_tool.list_inbox(max_results=max_results)
            if not emails:
                return "No emails or Gmail not connected."
            return "\n".join(
                f"From: {e['from']} | {e['subject']}\n  {e['snippet'][:100]}"
                for e in emails
            )

        @tool
        def send_email(to: str, subject: str, body: str) -> str:
            """Send an email via Gmail."""
            success = email_tool.send_email(to, subject, body)
            return f"Email {'sent' if success else 'failed'} to {to}"

        @tool
        def system_power(action: str) -> str:
            """Control system power: shutdown, restart, sleep, lock, or cancel (cancels pending shutdown/restart)."""
            return power_tool.execute(action)

        @tool
        def get_time() -> str:
            """Get the current local date and time."""
            return time_tool.now()

        @tool
        def get_weather(location: str = "") -> str:
            """Get current weather. Pass a city name, or leave empty to use Amit's current location."""
            return weather_tool.get_weather(location)

        @tool
        def get_news(topic: str = "") -> str:
            """Get recent news headlines. Pass a topic, or leave empty for today's top headlines."""
            return news_tool.get_news(topic)

        @tool
        def check_presence() -> str:
            """Check the webcam to see whether Amit is alone or with someone, instead of asking him."""
            return presence_tool.check_presence()

        @tool
        def describe_camera_view(question: str = "What am I doing?") -> str:
            """Look through the webcam and describe Amit's visible activity or objects in the scene."""
            return presence_tool.describe_scene(question)

        @tool
        def search_web(query: str, max_results: int = 5) -> str:
            """Search the current public internet for up-to-date information, links, or sources."""
            return web_search_tool.search(query, max_results=max_results)

        @tool
        def search_huggingface_models(query: str, max_results: int = 5) -> str:
            """Search Hugging Face for public AI models, with popularity and download counts."""
            return huggingface_tool.search_models(query, max_results=max_results)

        @tool
        def search_huggingface_datasets(query: str, max_results: int = 5) -> str:
            """Search Hugging Face for public datasets and data resources."""
            return huggingface_tool.search_datasets(query, max_results=max_results)

        @tool
        def search_my_files(question: str, max_results: int = 5) -> str:
            """Search Amit's own local files (notes, documents, code, PDFs) by meaning and keywords. Returns matching passages with file paths and line numbers."""
            return file_search_tool.search(question, max_results=max_results)

        @tool
        def reindex_my_files() -> str:
            """Rebuild the local file search index in the background. Use when Amit asks to reindex or refresh his files, or search says nothing is indexed."""
            return file_search_tool.reindex()

        @tool
        def read_current_file() -> str:
            """Read the file Amit currently has open in the foreground window (VS Code, Notepad++, Explorer selection, PDF viewer) so you can answer questions about it."""
            return file_search_tool.read_current_file()

        return [
            add_task, list_tasks, complete_task,
            search_memory, memory_by_tag, remember, recall_person,
            launch_app, open_url,
            add_content_idea, list_content_ideas,
            add_video, list_videos,
            read_emails, send_email,
            system_power,
            get_time, get_weather, get_news, check_presence,
            describe_camera_view,
            search_web, search_huggingface_models, search_huggingface_datasets,
            search_my_files, reindex_my_files, read_current_file,
        ]

    def _extract_text(self, response) -> str:
        raw = response.content if hasattr(response, "content") else str(response)
        if isinstance(raw, list):
            return " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in raw
                if not (isinstance(block, dict) and block.get("type") == "thinking")
            ).strip()
        return str(raw)

    def chat(self, user_text: str, mood: str = "neutral", cancel_event=None) -> str:
        model_id = get_model_for_query(user_text)
        base_model = self._smart_model if "sonnet" in model_id else self._fast_model
        model = base_model.bind_tools(self._tools)
        system_prompt = get_system_prompt(mood)
        messages = (
            [SystemMessage(content=system_prompt)]
            + self._history
            + [HumanMessage(content=user_text)]
        )
        try:
            response = None
            for _ in range(5):
                if cancel_event and cancel_event.is_set():
                    return _FALLBACK
                response = model.invoke(messages)
                if cancel_event and cancel_event.is_set():
                    return _FALLBACK
                if not response.tool_calls:
                    break
                messages.append(response)
                for tc in response.tool_calls:
                    if cancel_event and cancel_event.is_set():
                        return _FALLBACK
                    tool_fn = self._tool_map.get(tc["name"])
                    result = tool_fn.invoke(tc["args"]) if tool_fn else f"Unknown tool: {tc['name']}"
                    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
                    logger.info("Tool %s → %s", tc["name"], str(result)[:80])

            reply = self._extract_text(response) if response else _FALLBACK
            self._history.append(HumanMessage(content=user_text))
            self._history.append(AIMessage(content=reply))
            if len(self._history) > _HISTORY_LIMIT:
                self._history = self._history[-_HISTORY_LIMIT:]
            return reply
        except Exception as exc:
            logger.error("BrainV2.chat error: %s", exc)
            return _FALLBACK
