"""Work out which file Amit is looking at in the foreground window.

Strategies, in order:
1. A full Windows path in the window title (Notepad++, Sublime, many editors).
2. VS Code / Cursor: "file - folder - Visual Studio Code" titles, resolved
   against the workspace folders VS Code records in its storage.json.
3. File Explorer: the item selected in that Explorer window (Shell COM).
4. A file name in the title (PDF viewers, Word, browsers showing a local
   file), looked up among files the search index already knows.

Every Windows call goes through a provider so tests can swap them out.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

from core.logging_setup import get_logger
from memory.file_readers import SKIP_DIR_NAMES

logger = get_logger(__name__)

_PATH_IN_TITLE = re.compile(r"[A-Za-z]:\\[^<>:\"|?*\r\n]*?\.[A-Za-z0-9]{1,8}(?=$|[\s\]\)\"'-])")
_FILENAME_IN_TITLE = re.compile(r"[\w ()\[\]&,.'-]+?\.[A-Za-z0-9]{1,8}")
_EDITOR_PROCESSES = {"code.exe", "cursor.exe", "code - insiders.exe", "windsurf.exe"}
_EDITOR_APP_NAMES = ("Visual Studio Code", "Cursor", "Windsurf")
_DIRTY_MARKERS = ("● ", "● ", "* ")


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    process_name: str


def get_foreground_window() -> WindowInfo | None:
    try:
        import psutil
        import win32gui
        import win32process
    except ImportError:
        return None
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return None
    title = win32gui.GetWindowText(hwnd)
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        process_name = psutil.Process(pid).name()
    except Exception:
        process_name = ""
    return WindowInfo(hwnd=hwnd, title=title, process_name=process_name)


def vscode_workspace_folders() -> list[Path]:
    """Workspace folders VS Code-family editors remember, most recent first."""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return []
    folders: list[Path] = []
    for app in ("Code", "Cursor", "Code - Insiders", "Windsurf"):
        storage = Path(appdata) / app / "User" / "globalStorage" / "storage.json"
        try:
            data = json.loads(storage.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        uris = []
        windows = data.get("windowsState", {})
        for window in [windows.get("lastActiveWindow", {}), *windows.get("openedWindows", [])]:
            if window.get("folder"):
                uris.append(window["folder"])
        uris.extend(data.get("profileAssociations", {}).get("workspaces", {}).keys())
        for uri in uris:
            path = _file_uri_to_path(uri)
            if path and path not in folders:
                folders.append(path)
    return folders


def explorer_selection(hwnd: int) -> Path | None:
    """The first selected item in the Explorer window with this handle."""
    try:
        import win32com.client
    except ImportError:
        return None
    try:
        shell = win32com.client.Dispatch("Shell.Application")
        for window in shell.Windows():
            try:
                if int(window.HWND) != int(hwnd):
                    continue
                items = window.Document.SelectedItems()
                if items.Count:
                    return Path(items.Item(0).Path)
            except Exception:
                continue
    except Exception as exc:
        logger.warning("Explorer selection lookup failed: %s", exc)
    return None


def _file_uri_to_path(uri: str) -> Path | None:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    raw = unquote(parsed.path)
    if re.match(r"^/[A-Za-z]:", raw):
        raw = raw[1:]
    return Path(raw)


def strip_dirty_marker(text: str) -> str:
    for marker in _DIRTY_MARKERS:
        if text.startswith(marker):
            return text[len(marker):]
    return text


def find_in_folder(folder: Path, filename: str, max_files: int = 50_000) -> Path | None:
    """Find a file by name under ``folder``; the most recently changed wins."""
    matches: list[Path] = []
    seen = 0
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        seen += len(filenames)
        if filename in filenames:
            matches.append(Path(dirpath) / filename)
        if seen > max_files:
            break
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime)


class ActiveFileResolver:
    def __init__(
        self,
        window_provider: Callable[[], WindowInfo | None] = get_foreground_window,
        workspace_provider: Callable[[], list[Path]] = vscode_workspace_folders,
        explorer_provider: Callable[[int], Path | None] = explorer_selection,
        name_lookup: Callable[[str], list[str]] | None = None,
    ):
        self._window_provider = window_provider
        self._workspace_provider = workspace_provider
        self._explorer_provider = explorer_provider
        self._name_lookup = name_lookup

    def resolve(self) -> tuple[Path | None, WindowInfo | None]:
        window = self._window_provider()
        if window is None:
            return None, None
        return self.resolve_window(window), window

    def resolve_window(self, window: WindowInfo) -> Path | None:
        title = strip_dirty_marker(window.title.strip())
        process = window.process_name.lower()

        for match in _PATH_IN_TITLE.findall(title):
            candidate = Path(match.strip())
            if candidate.is_file():
                return candidate

        if process in _EDITOR_PROCESSES or title.endswith(_EDITOR_APP_NAMES):
            found = self._resolve_editor_title(title)
            if found:
                return found

        if process == "explorer.exe":
            selected = self._explorer_provider(window.hwnd)
            if selected and selected.is_file():
                return selected
            return None

        return self._resolve_by_name(title)

    def _resolve_editor_title(self, title: str) -> Path | None:
        parts = [p.strip() for p in title.split(" - ")]
        if len(parts) < 2:
            return None
        filename = strip_dirty_marker(parts[0])
        folder_name = parts[1] if len(parts) >= 3 else None
        for folder in self._workspace_provider():
            if folder_name and folder.name.lower() != folder_name.lower():
                continue
            if folder.is_dir():
                found = find_in_folder(folder, filename)
                if found:
                    return found
        return None

    def _resolve_by_name(self, title: str) -> Path | None:
        if self._name_lookup is None:
            return None
        head = title.split(" - ")[0]
        for name in _FILENAME_IN_TITLE.findall(head):
            for path in self._name_lookup(name.strip()):
                if Path(path).is_file():
                    return Path(path)
        return None
