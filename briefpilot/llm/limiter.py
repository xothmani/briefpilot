"""In-process limiter: at most N calls in any 60 second window. Extra calls wait their turn."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(self, max_per_minute: int, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.max_per_minute = max_per_minute
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._calls: deque[float] = deque()

    def acquire(self) -> float:
        """Block until a call is allowed. Returns the time waited, in seconds.

        The lock is held while waiting, so waiting callers are served one after the other.
        """
        if self.max_per_minute <= 0:
            return 0.0
        waited = 0.0
        with self._lock:
            while True:
                now = self._clock()
                while self._calls and now - self._calls[0] >= WINDOW_SECONDS:
                    self._calls.popleft()
                if len(self._calls) < self.max_per_minute:
                    self._calls.append(now)
                    return waited
                delay = WINDOW_SECONDS - (now - self._calls[0])
                self._sleep(delay)
                waited += delay
