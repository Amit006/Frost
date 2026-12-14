"""Thread-safe holder for Frost's current activity state.

voice/listener.py and frost.py write to this from their own threads;
ui/overlay.py polls it from the Qt main thread. No Qt dependency here,
so it stays testable without a display.
"""
import threading

VALID_STATES = {"idle", "listening", "thinking", "speaking"}

_lock = threading.Lock()
_state = "idle"


def set_state(state: str) -> None:
    if state not in VALID_STATES:
        raise ValueError(f"Unknown state '{state}'. Use one of: {VALID_STATES}")
    global _state
    with _lock:
        _state = state


def get_state() -> str:
    with _lock:
        return _state
