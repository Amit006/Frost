import os
import subprocess
from pathlib import Path
from typing import Optional

from core.logging_setup import get_logger

logger = get_logger(__name__)

_USER = os.environ.get("USERNAME", "nayek")

# Known app paths — relative-or-absolute; None = look up by name in PATH / common locations
_APP_REGISTRY: dict[str, list[str]] = {
    "vscode": [
        rf"C:\Users\{_USER}\AppData\Local\Programs\Microsoft VS Code\Code.exe",
        r"C:\Program Files\Microsoft VS Code\Code.exe",
    ],
    "code": [
        rf"C:\Users\{_USER}\AppData\Local\Programs\Microsoft VS Code\Code.exe",
    ],
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
    "notion": [
        rf"C:\Users\{_USER}\AppData\Local\Programs\Notion\Notion.exe",
    ],
    "teams": [
        rf"C:\Users\{_USER}\AppData\Local\Microsoft\Teams\current\Teams.exe",
        rf"C:\Users\{_USER}\AppData\Local\Microsoft\Teams\Update.exe",
    ],
    "notepad++": [
        r"C:\Program Files\Notepad++\notepad++.exe",
        r"C:\Program Files (x86)\Notepad++\notepad++.exe",
    ],
    "notepad": ["notepad.exe"],
    "explorer": ["explorer.exe"],
    "kimi": ["https://kimi.moonshot.cn/"],
    "claude": ["https://claude.ai/"],
    "anthropic": ["https://claude.ai/"],
}


class AppLauncher:
    def launch(self, app_name: str) -> bool:
        name = app_name.lower().strip()
        candidates = _APP_REGISTRY.get(name, [name])

        for candidate in candidates:
            if candidate.startswith("http"):
                return self.open_url(candidate)
            try:
                path = candidate if Path(candidate).exists() else candidate
                subprocess.Popen([path], shell=False)
                logger.info("Launched: %s (%s)", app_name, candidate)
                return True
            except (FileNotFoundError, OSError):
                continue

        logger.warning("Could not launch app: %s", app_name)
        return False

    def open_url(self, url: str) -> bool:
        try:
            os.startfile(url)
            logger.info("Opened URL: %s", url)
            return True
        except Exception as exc:
            logger.error("open_url failed for %s: %s", url, exc)
            return False
