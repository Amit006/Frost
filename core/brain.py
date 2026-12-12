from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from core.llm_router import get_chat_model
from core.prompts import get_system_prompt
from core.logging_setup import get_logger
from tools.task_tool import TaskTool
from tools.memory_tool import MemoryTool

logger = get_logger(__name__)

_FALLBACK_REPLY = "I'm having a moment. Could you say that again?"


class Brain:
    def __init__(self):
        self._model = get_chat_model(settings.fast_model)
        self._task_tool = TaskTool()
        self._memory_tool = MemoryTool()
        self._history: list = []

    def chat(self, user_text: str, mood: str = "neutral") -> str:
        system_prompt = get_system_prompt(mood)
        messages = [SystemMessage(content=system_prompt)] + self._history + [HumanMessage(content=user_text)]
        try:
            response = self._model.invoke(messages)
            reply = response.content if hasattr(response, "content") else str(response)
            self._history.append(HumanMessage(content=user_text))
            self._history.append(response)
            # Keep rolling window of last 20 messages
            if len(self._history) > 20:
                self._history = self._history[-20:]
            return reply
        except Exception as exc:
            logger.error("Brain.chat error: %s", exc)
            return _FALLBACK_REPLY
