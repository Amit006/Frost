from unittest.mock import patch, MagicMock


def test_launch_known_app_calls_popen():
    with patch("tools.app_launcher.subprocess.Popen") as mock_popen:
        from tools.app_launcher import AppLauncher
        al = AppLauncher()
        result = al.launch("notepad")
    mock_popen.assert_called_once()
    assert result is True


def test_launch_url_uses_start():
    with patch("tools.app_launcher.os.startfile") as mock_sf:
        from tools.app_launcher import AppLauncher
        al = AppLauncher()
        result = al.open_url("https://claude.ai")
    mock_sf.assert_called_once_with("https://claude.ai")
    assert result is True


def test_launch_unknown_app_returns_false():
    with patch("tools.app_launcher.subprocess.Popen", side_effect=FileNotFoundError):
        from tools.app_launcher import AppLauncher
        al = AppLauncher()
        result = al.launch("nonexistent_app_xyz")
    assert result is False
