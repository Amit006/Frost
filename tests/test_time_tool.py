"""Tests for tools.time_tool — current date/time."""
from datetime import datetime
from tools.time_tool import TimeTool


def test_now_formats_fixed_clock():
    fixed = datetime(2026, 12, 14, 21, 5)
    tt = TimeTool(clock=lambda: fixed)
    result = tt.now()
    assert "December 14, 2026" in result
    assert "09:05 PM" in result
    assert "Monday" in result


def test_now_uses_default_clock_without_error():
    tt = TimeTool()
    result = tt.now()
    assert isinstance(result, str)
    assert len(result) > 0
