"""Backoff and a per-upstream circuit breaker."""

from __future__ import annotations

import random
import time
from typing import Callable


def backoff_delay(attempt: int, base_s: float, max_s: float, rng: random.Random | None = None) -> float:
    """Full jitter: uniform in [0, min(max, base * 2^attempt)]. Spreads retries out."""
    cap = min(max_s, base_s * (2 ** attempt))
    return (rng or random).uniform(0, cap) if cap > 0 else 0.0


class CircuitBreaker:
    """closed -> (N consecutive failures) -> open -> (cooldown) -> half_open -> one probe.

    A successful probe closes the circuit; a failed probe opens it for another cooldown.
    While open, the router skips this upstream instead of waiting on it.
    """

    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self, failure_threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._state = self.CLOSED
        self.failures = 0
        self.opened_at = 0.0
        self._probe_in_flight = False
        self.times_opened = 0

    @property
    def state(self) -> str:
        if self._state == self.OPEN and self.clock() - self.opened_at >= self.cooldown_s:
            self._state = self.HALF_OPEN
            self._probe_in_flight = False
        return self._state

    def allow(self) -> bool:
        st = self.state
        if st == self.CLOSED:
            return True
        if st == self.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def retry_in(self) -> float:
        """Seconds until an open circuit lets a probe through (0 if it would now)."""
        if self.state != self.OPEN:
            return 0.0
        return max(0.0, self.cooldown_s - (self.clock() - self.opened_at))

    def record_success(self) -> None:
        self._state = self.CLOSED
        self.failures = 0
        self._probe_in_flight = False

    def record_failure(self) -> None:
        if self.state == self.HALF_OPEN:
            self._open()
            return
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self._open()

    def release_probe(self) -> None:
        """The probe ended without telling us anything (the request's own fault): let another try."""
        self._probe_in_flight = False

    def _open(self) -> None:
        self._state = self.OPEN
        self.opened_at = self.clock()
        self._probe_in_flight = False
        self.times_opened += 1
