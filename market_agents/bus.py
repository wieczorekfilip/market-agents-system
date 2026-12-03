from __future__ import annotations

import contextvars
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

Handler = Callable[["Message"], None]

current_cid = contextvars.ContextVar("current_cid", default="")


@dataclass
class Message:
    sender: str
    receiver: str
    topic: str
    payload: Any = None
    correlation_id: str = ""
    ts: float = field(default_factory=time.time)


class MessageBus:
    def __init__(self, keep=5000):
        self._subs: dict[str, list[Handler]] = defaultdict(list)
        self._trace: list[Message] = []
        self._keep = keep
        self._lock = threading.Lock()

    def subscribe(self, topic, handler):
        self._subs[topic].append(handler)

    def publish(self, msg):
        with self._lock:
            self._trace.append(msg)
            if len(self._trace) > self._keep:
                self._trace = self._trace[-self._keep :]
        for handler in list(self._subs.get(msg.topic, [])) + list(self._subs.get("*", [])):
            try:
                handler(msg)
            except Exception:
                pass

    def trace(self, correlation_id=None):
        with self._lock:
            if correlation_id is None:
                return list(self._trace)
            return [m for m in self._trace if m.correlation_id == correlation_id]
