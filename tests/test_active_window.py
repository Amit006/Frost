from pathlib import Path

from tools.active_window import (
    ActiveFileResolver,
    WindowInfo,
    _file_uri_to_path,
    find_in_folder,
)


def resolver(window, workspaces=(), explorer=None, lookup=None):
    return ActiveFileResolver(
        window_provider=lambda: window,
        workspace_provider=lambda: list(workspaces),
        explorer_provider=lambda hwnd: explorer,
        name_lookup=lookup,
    )


def test_full_path_in_title(tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("hi", encoding="utf-8")
    window = WindowInfo(1, f"*{target} - Notepad++", "notepad++.exe")
    path, _ = resolver(window).resolve()
    assert path == target


def test_vscode_title_resolved_through_workspace(tmp_path):
    workspace = tmp_path / "Frost"
    (workspace / "core").mkdir(parents=True)
    target = workspace / "core" / "brain_v2.py"
    target.write_text("x = 1", encoding="utf-8")
    other = tmp_path / "Other"
    other.mkdir()
    (other / "brain_v2.py").write_text("decoy", encoding="utf-8")

    window = WindowInfo(1, "● brain_v2.py - Frost - Visual Studio Code", "Code.exe")
    path, _ = resolver(window, workspaces=[other, workspace]).resolve()
    assert path == target


def test_vscode_ignores_dependency_folders(tmp_path):
    workspace = tmp_path / "App"
    (workspace / "node_modules" / "pkg").mkdir(parents=True)
    (workspace / "node_modules" / "pkg" / "index.js").write_text("dep", encoding="utf-8")
    assert find_in_folder(workspace, "index.js") is None


def test_explorer_uses_selected_item(tmp_path):
    target = tmp_path / "plan.md"
    target.write_text("plan", encoding="utf-8")
    window = WindowInfo(7, "Documents", "explorer.exe")
    path, _ = resolver(window, explorer=target).resolve()
    assert path == target


def test_explorer_folder_selection_is_not_a_file(tmp_path):
    window = WindowInfo(7, "Documents", "explorer.exe")
    path, _ = resolver(window, explorer=tmp_path).resolve()
    assert path is None


def test_pdf_viewer_title_uses_index_lookup(tmp_path):
    target = tmp_path / "System Design Notes.pdf"
    target.write_bytes(b"%PDF-1.4")
    window = WindowInfo(1, "System Design Notes.pdf - Adobe Acrobat Reader (64-bit)", "Acrobat.exe")
    lookup = lambda name: [str(target)] if name == "System Design Notes.pdf" else []
    path, _ = resolver(window, lookup=lookup).resolve()
    assert path == target


def test_unknown_window_returns_none():
    window = WindowInfo(1, "Spotify Premium", "Spotify.exe")
    path, info = resolver(window, lookup=lambda name: []).resolve()
    assert path is None
    assert info.title == "Spotify Premium"


def test_file_uri_to_windows_path():
    assert _file_uri_to_path("file:///c%3A/Users/me/My%20Code") == Path("c:/Users/me/My Code")
    assert _file_uri_to_path("vscode-remote://wsl/home") is None
