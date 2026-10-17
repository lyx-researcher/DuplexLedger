from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any


_UNSET = object()


@dataclass(frozen=True)
class EndpointClaim:
    accepted: bool
    epoch: int
    reason: str
    payload: Any = None


class EndpointState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._epoch = 0
            self._committed_epoch = 0
            self._pending_payload: Any = None

    def begin_turn(self) -> int:
        with self._lock:
            self._epoch += 1
            self._pending_payload = None
            return self._epoch

    def remember(self, payload: Any) -> bool:
        with self._lock:
            if self._epoch == 0 or self._epoch <= self._committed_epoch:
                return False
            self._pending_payload = payload
            return True

    def claim(self, payload: Any = _UNSET) -> EndpointClaim:
        with self._lock:
            if self._epoch == 0:
                return EndpointClaim(False, self._epoch, "no_listen_turn")
            if self._epoch <= self._committed_epoch:
                return EndpointClaim(False, self._epoch, "already_committed")
            if payload is not _UNSET:
                self._pending_payload = payload
            if self._pending_payload is None:
                return EndpointClaim(False, self._epoch, "no_listen_outputs")
            claimed_payload = self._pending_payload
            self._pending_payload = None
            self._committed_epoch = self._epoch
            return EndpointClaim(True, self._epoch, "accepted", claimed_payload)
