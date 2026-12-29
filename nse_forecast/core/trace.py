"""Notes what is done while one question is answered: each step with its time, and facts such as token counts. It does nothing unless a question is being recorded."""
from __future__ import annotations
import time
from contextlib import contextmanager
from contextvars import ContextVar

_now: ContextVar = ContextVar("trace", default=None)


class Trace:
    def __init__(self):
        self.began = time.perf_counter(); self.seconds = 0.0; self.steps: list[dict] = []; self.facts: list[tuple] = []; self.open: list[str] = []


@contextmanager
def recording():
    T = Trace(); token = _now.set(T)
    try: yield T
    finally: T.seconds = time.perf_counter() - T.began; _now.reset(token)


@contextmanager
def step(name: str):
    """Times one step. The block can put what it found in ["note"]. A step inside another names it in ["within"], so that times are not added up twice."""
    s = {"step": name, "note": "", "within": "", "start": 0.0, "seconds": 0.0}; T = _now.get()
    if T is None: yield s; return
    began = time.perf_counter(); s["start"] = began - T.began; s["within"] = T.open[-1] if T.open else ""; T.steps.append(s); T.open.append(name)
    try: yield s
    except Exception as e: s["note"] = f"Stopped: {type(e).__name__}: {e}"[:300]; raise
    finally: s["seconds"] = time.perf_counter() - began; T.open.pop()


def fact(section: str, item: str, value, unit: str = "") -> None:
    if (T := _now.get()) is not None: T.facts.append((section, item, value, unit))
