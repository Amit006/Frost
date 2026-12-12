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
    subprocess.run(
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp],
        check=True,
    )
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
