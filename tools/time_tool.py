"""Current date and time."""
from datetime import datetime
from typing import Callable


class TimeTool:
    def __init__(self, clock: Callable[[], datetime] = datetime.now):
        self._clock = clock

    def now(self) -> str:
        return self._clock().strftime("%A, %B %d, %Y at %I:%M %p")
