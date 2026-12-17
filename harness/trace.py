"""Structured run trace: one JSON event per line (also kept in memory)."""
import json
import threading
import time

from .redact import redact


def _clean(v, depth=0):
    if isinstance(v, str):
        return redact(v)[0][:1000]
    if isinstance(v, dict) and depth < 5:
        return {k: _clean(x, depth + 1) for k, x in list(v.items())[:30]}
    if isinstance(v, list) and depth < 5:
        return [_clean(x, depth + 1) for x in v[:30]]
    return v


class Trace:
    def __init__(self, path=None, clock=time.time):
        self.path, self.clock, self.events, self.lock = path, clock, [], threading.Lock()

    def event(self, kind, **data):
        e = {"ts": round(self.clock(), 3), "event": kind, **_clean(data)}
        with self.lock:
            self.events.append(e)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(e, default=str) + "\n")
        return e

    def kinds(self):
        return [e["event"] for e in self.events]
