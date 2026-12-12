"""Tests for tools.power_tool — system power controls."""
from unittest.mock import patch, MagicMock
from tools.power_tool import PowerTool


def test_shutdown_calls_correct_command():
    pt = PowerTool()
    with patch("tools.power_tool.subprocess.Popen") as mock_popen:
        result = pt.execute("shutdown")
        mock_popen.assert_called_once_with(["shutdown", "/s", "/t", "5"], shell=False)
        assert "Shutting down" in result
        assert "5 seconds" in result


def test_restart_calls_correct_command():
    pt = PowerTool()
    with patch("tools.power_tool.subprocess.Popen") as mock_popen:
        result = pt.execute("restart")
        mock_popen.assert_called_once_with(["shutdown", "/r", "/t", "5"], shell=False)
        assert "Restarting" in result


def test_cancel_aborts_shutdown():
    pt = PowerTool()
    with patch("tools.power_tool.subprocess.Popen") as mock_popen:
        result = pt.execute("cancel")
        mock_popen.assert_called_once_with(["shutdown", "/a"], shell=False)
        assert "cancelled" in result


def test_lock_workstation():
    pt = PowerTool()
    with patch("tools.power_tool.subprocess.Popen") as mock_popen:
        result = pt.execute("lock")
        assert "locked" in result


def test_sleep_command():
    pt = PowerTool()
    with patch("tools.power_tool.subprocess.Popen") as mock_popen:
        result = pt.execute("sleep")
        assert "sleep" in result.lower()


def test_unknown_action_returns_error():
    pt = PowerTool()
    result = pt.execute("explode")
    assert "Unknown action" in result
    assert "shutdown" in result


def test_popen_failure_returns_error():
    pt = PowerTool()
    with patch("tools.power_tool.subprocess.Popen", side_effect=OSError("access denied")):
        result = pt.execute("shutdown")
        assert "Failed" in result
        assert "access denied" in result
