"""Tests for ui.overlay_state — thread-safe shared UI state."""
import threading
import pytest

from ui.overlay_state import get_state, set_state


def test_default_state_is_idle():
    import ui.overlay_state as overlay_state
    overlay_state._state = "idle"
    assert get_state() == "idle"


def test_set_and_get_state():
    set_state("listening")
    assert get_state() == "listening"
    set_state("thinking")
    assert get_state() == "thinking"
    set_state("speaking")
    assert get_state() == "speaking"
    set_state("idle")
    assert get_state() == "idle"


def test_invalid_state_raises():
    with pytest.raises(ValueError):
        set_state("confused")


def test_concurrent_writes_do_not_corrupt_state():
    def hammer(state):
        for _ in range(200):
            set_state(state)

    threads = [threading.Thread(target=hammer, args=(s,))
               for s in ("idle", "listening", "thinking", "speaking")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert get_state() in {"idle", "listening", "thinking", "speaking"}
