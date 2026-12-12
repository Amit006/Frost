import re
import time
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, AIMessage
from core.logging_setup import get_logger

logger = get_logger(__name__)

_SMART_PATTERNS = re.compile(
    r"(send\s+(an?\s+)?email|compose|draft|write\s+(a\s+)?(mail|email|message|letter)"
    r"|summarize|analyze|explain\s+in\s+detail|compare|pros\s+and\s+cons"
    r"|plan\s+(my|a|the)|content\s+idea|linkedin|strategy"
    r"|tell\s+me\s+(everything|all)\s+about|what\s+do\s+you\s+know\s+about)",
    re.IGNORECASE,
)


def needs_smart_model(text: str) -> bool:
    return bool(_SMART_PATTERNS.search(text))


def get_chat_model(model: str) -> ChatAnthropic:
    from config.settings import settings
    return ChatAnthropic(
        model=model,
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
    )


def get_model_for_query(text: str) -> str:
    from config.settings import settings
    if needs_smart_model(text):
        logger.info("Routing to smart model (Sonnet) for: %s", text[:40])
        return settings.smart_model
    return settings.fast_model


def invoke_with_fallback(messages: list[BaseMessage]) -> AIMessage:
    from config.settings import settings
    chain = [("fast", settings.fast_model), ("smart", settings.smart_model)]
    last_err = None
    for label, model_name in chain:
        t0 = time.monotonic()
        try:
            response = get_chat_model(model_name).invoke(messages)
            logger.info({"event": "llm_ok", "model": model_name, "ms": round((time.monotonic() - t0) * 1000)})
            return response
        except Exception as e:
            last_err = e
            logger.warning({"event": "llm_fail", "model": model_name, "error": str(e)})
    raise RuntimeError(f"All LLM models failed. Last: {last_err}")
